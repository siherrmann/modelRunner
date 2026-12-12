package diffusion

import (
	"fmt"
	"sync"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/graph/ops"
	"github.com/siherrmann/modelrunner/core/graph/prog"
)

// timestepEmbedder computes the sinusoidal timestep embedding [cos(t f_i) | sin(t f_i)], f_i = 10000^(-i/half), on the device
// with the SinCosTable op. One compiled program per (batch, dim) is built on first use and replayed for every step; the timesteps
// are the only host input.
type timestepEmbedder struct {
	mu    sync.Mutex
	progs *prog.Cache[[2]int]
}

type tsAux struct{ pos, out backend.DevicePtr }

// embed returns the [len(timesteps), dim] embedding in a buffer the caller frees with ctx.FreeBuf.
func (e *timestepEmbedder) embed(ctx core.GPUContext, timesteps []float64, dim int) (backend.DevicePtr, error) {
	if ctx.Driver == nil || len(timesteps) == 0 || dim < 2 || dim%2 != 0 {
		return nil, fmt.Errorf("GetTimestepEmbeddingFloat invalid args")
	}
	eng := ops.MathEngine(ctx)
	if eng == nil {
		return nil, fmt.Errorf("GetTimestepEmbeddingFloat: MathEngine unavailable")
	}
	batch, half := len(timesteps), dim/2
	pos := make([]float32, batch)
	for i, t := range timesteps {
		pos[i] = float32(t)
	}

	e.mu.Lock()
	defer e.mu.Unlock()
	if e.progs == nil {
		e.progs = prog.NewCache[[2]int](16)
	}
	c, err := e.progs.GetOr([2]int{batch, dim}, func() (*prog.Compiled, error) {
		p := prog.NewPlan(eng, ctx.DriverContext())
		aux := &tsAux{pos: p.Input(int64(batch) * 4), out: p.Input(int64(batch*dim) * 4)}
		// [cos(t f_i) | sin(t f_i)], f_i = exp(-ln(10000) i / half): computed on the device, the host only passes the timesteps.
		p.SinCosTable(aux.out, aux.pos, aux.pos, batch, half, backend.SINCOS_COS_SIN, 10000, float32(half))
		c, err := p.Build()
		if err != nil {
			return nil, err
		}
		c.Aux = aux
		return c, nil
	})
	if err != nil {
		return nil, err
	}
	aux := c.Aux.(*tsAux)
	if err := ctx.Driver.MemcpyH2D(c.Ptr(aux.pos), core.Float32ToBytes(pos)); err != nil {
		return nil, err
	}
	if err := c.Run(); err != nil {
		return nil, err
	}
	dOut, err := ctx.AllocBuf(int64(batch * dim * 4))
	if err != nil {
		return nil, err
	}
	if err := ctx.Driver.MemcpyD2D(dOut, 0, c.Ptr(aux.out), 0, int64(batch*dim)*4); err != nil {
		ctx.FreeBuf(dOut)
		return nil, err
	}
	return dOut, nil
}

func (e *timestepEmbedder) release() {
	e.mu.Lock()
	e.progs.Release()
	e.progs = nil
	e.mu.Unlock()
}
