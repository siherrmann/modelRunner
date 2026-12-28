package diffusion

import (
	"fmt"
	"math"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/graph/prog"
)

// Constant tables of the FLUX pipeline. They are computed once on the host from
// the configuration (positions, frequencies, schedule), exactly like weights:
// they hold no activation data, and the device only ever reads them.

// FluxRopeTablesDevice builds the rotary tables of a FLUX forward pass on the device, as float32 [heads, tokens, headDim/2]
// buffers (cos and sin) the caller frees, for txtN text tokens followed by gridH x gridW image tokens. The tables are the same
// for every head (they are expanded per head so the graph can multiply them elementwise).
//
// FLUX rotates three groups of feature pairs by the three components of a per-token position id: axesDims = [16 56 56] pairs up
// the 128 features of a head as 8 + 28 + 28 pairs, rotated by id0, id1 and id2 with the frequencies theta^(-2j/axisDim). Text
// tokens have the id (0, 0, 0); the image token of grid cell (row, col) has the id (0, row, col). Pair p of a head is feature
// pair (2p, 2p+1).
//
// The angles come from the platform SinCosTable op (one call per axis, the position ids are the only host data), the per-axis
// cos / sin halves are cut out with Slice, joined with Concat and replicated per head with copies: one compiled program, run once
// per positional grid.
func FluxRopeTablesDevice(ctx backend.DriverContext, eng backend.MathEngine, heads int, axesDims []int, theta float64, txtN, gridH, gridW int) (dCos, dSin backend.DevicePtr, err error) {
	if heads <= 0 || txtN < 0 || gridH <= 0 || gridW <= 0 || theta <= 1 {
		return nil, nil, fmt.Errorf("flux rope: %d heads, %d text tokens, %dx%d grid, theta %g", heads, txtN, gridH, gridW, theta)
	}
	if len(axesDims) != 3 {
		return nil, nil, fmt.Errorf("flux rope: %d rotary axes, want 3 (frame, row, column)", len(axesDims))
	}
	half := 0
	for i, d := range axesDims {
		if d <= 0 || d%2 != 0 {
			return nil, nil, fmt.Errorf("flux rope: axis %d has the odd or empty width %d", i, d)
		}
		half += d / 2
	}
	n := txtN + gridH*gridW
	drv := ctx.Driver

	// position ids per axis: text tokens (0,0,0), image cell (row, col) -> (0, row, col)
	ids := [3][]float32{make([]float32, n), make([]float32, n), make([]float32, n)}
	for tok := txtN; tok < n; tok++ {
		cell := tok - txtN
		ids[1][tok] = float32(cell / gridW)
		ids[2][tok] = float32(cell % gridW)
	}

	tableBytes := int64(heads*n*half) * 4
	if dCos, err = drv.Alloc(tableBytes); err != nil {
		return nil, nil, err
	}
	if dSin, err = drv.Alloc(tableBytes); err != nil {
		_ = drv.Free(dCos)
		return nil, nil, err
	}
	fail := func(e error) (backend.DevicePtr, backend.DevicePtr, error) {
		_ = drv.Free(dCos)
		_ = drv.Free(dSin)
		return nil, nil, e
	}

	p := prog.NewPlan(eng, ctx)
	var cosAxis, sinAxis, posSlots [3]backend.DevicePtr
	for a, d := range axesDims {
		ha := d / 2
		pos := p.Input(int64(n) * 4)
		tmp := p.Scratch(int64(n*2*ha) * 4)
		p.SinCosTable(tmp, pos, pos, n, ha, backend.SINCOS_COS_SIN, float32(theta), float32(ha))
		cosAxis[a], sinAxis[a] = p.Scratch(int64(n*ha)*4), p.Scratch(int64(n*ha)*4)
		p.Slice(tmp, cosAxis[a], n, 2*ha, 0, ha)
		p.Slice(tmp, sinAxis[a], n, 2*ha, ha, ha)
		posSlots[a] = pos
	}
	join := func(parts [3]backend.DevicePtr) backend.DevicePtr {
		h0, h1, h2 := axesDims[0]/2, axesDims[1]/2, axesDims[2]/2
		c01 := p.Scratch(int64(n*(h0+h1)) * 4)
		p.Concat(parts[0], parts[1], c01, n, h0, h1)
		all := p.Scratch(int64(n*half) * 4)
		p.Concat(c01, parts[2], all, n, h0+h1, h2)
		return all
	}
	cosAll, sinAll := join(cosAxis), join(sinAxis)
	stride := int64(n*half) * 4
	for h := 0; h < heads; h++ {
		p.Copy(cosAll, dCos.Offset(int64(h)*stride, stride), stride)
		p.Copy(sinAll, dSin.Offset(int64(h)*stride, stride), stride)
	}
	c, berr := p.Build()
	if berr != nil {
		return fail(berr)
	}
	defer c.Release()
	for a := range axesDims {
		if err := drv.MemcpyH2D(c.Ptr(posSlots[a]), core.Float32ToBytes(ids[a])); err != nil {
			return fail(err)
		}
	}
	if err := c.Run(); err != nil {
		return fail(err)
	}
	if err := drv.SynchronizeDevice(); err != nil {
		return fail(err)
	}
	return dCos, dSin, nil
}

// FluxTimestepEmbeddingInto writes the sinusoidal embedding of the (already scaled) timestep t into dOut ([dim] float32) on the
// device: [cos(t*f_i) for i < dim/2, sin(t*f_i) for i < dim/2] with f_i = 10000^(-i/(dim/2)) (SinCosTable). FLUX passes
// t = sigma * 1000. dPos is a device buffer holding t as one float32 (the only host input).
func FluxTimestepEmbeddingInto(ctx backend.DriverContext, eng backend.MathEngine, dOut, dPos backend.DevicePtr, dim int) error {
	if dim < 2 || dim%2 != 0 {
		return fmt.Errorf("flux timestep embedding: dimension %d", dim)
	}
	p := prog.NewPlan(eng, ctx)
	p.SinCosTable(dOut, dPos, dPos, 1, dim/2, backend.SINCOS_COS_SIN, 10000, float32(dim/2))
	return p.RunOnce()
}

// FluxSchedulerConfig is the part of scheduler_config.json FLUX uses.
type FluxSchedulerConfig struct {
	NumTrainTimesteps int
	// Shift is the static shift (1 = none); with UseDynamicShifting the shift is
	// derived from the image sequence length instead.
	Shift                 float64
	UseDynamicShifting    bool
	BaseSeqLen, MaxSeqLen int
	BaseShift, MaxShift   float64
}

// FluxShiftMu returns the dynamic-shift exponent mu of an image sequence length
// (diffusers calculate_shift): a line through (BaseSeqLen, BaseShift) and
// (MaxSeqLen, MaxShift).
func FluxShiftMu(c FluxSchedulerConfig, imageSeqLen int) float64 {
	m := (c.MaxShift - c.BaseShift) / float64(c.MaxSeqLen-c.BaseSeqLen)
	b := c.BaseShift - m*float64(c.BaseSeqLen)
	return float64(imageSeqLen)*m + b
}

// FluxSigmas returns the steps+1 sigmas of the flow-matching schedule: the
// linspace(1, 1/steps) of the pipeline passed through the scheduler's shift
// (static: s' = shift*s / (1 + (shift-1)*s); dynamic: exp(mu) / (exp(mu) +
// (1/s - 1)) ), followed by the terminal 0. For FLUX.1-schnell the scheduler
// config has no dynamic shifting and shift 1, so the sigmas are simply
// 1, 1-1/steps, ... , 1/steps, 0.
func FluxSigmas(c FluxSchedulerConfig, steps, imageSeqLen int) ([]float64, error) {
	if steps < 1 {
		return nil, fmt.Errorf("flux schedule: %d steps", steps)
	}
	sigmas := make([]float64, steps+1)
	for i := 0; i < steps; i++ {
		s := 1.0
		if steps > 1 {
			s = 1.0 + (1.0/float64(steps)-1.0)*float64(i)/float64(steps-1)
		}
		switch {
		case c.UseDynamicShifting:
			if c.MaxSeqLen <= c.BaseSeqLen {
				return nil, fmt.Errorf("flux schedule: max_image_seq_len %d <= base_image_seq_len %d", c.MaxSeqLen, c.BaseSeqLen)
			}
			e := math.Exp(FluxShiftMu(c, imageSeqLen))
			s = e / (e + (1.0/s - 1.0))
		case c.Shift != 1 && c.Shift > 0:
			s = c.Shift * s / (1 + (c.Shift-1)*s)
		}
		sigmas[i] = s
	}
	return sigmas, nil
}
