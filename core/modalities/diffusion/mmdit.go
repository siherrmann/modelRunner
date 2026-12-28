package diffusion

import (
	"fmt"
	"sync"

	"github.com/siherrmann/gpuer/backend"
	gcompile "github.com/siherrmann/gpuer/core/engine/compile"
	ggraph "github.com/siherrmann/gpuer/core/engine/graph"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/graph/prog"
	"github.com/siherrmann/modelrunner/core/modalities/diffusion/graphs"
)

// MMDiTDenoiser runs the FLUX.1 multimodal diffusion transformer (MM-DiT, 19
// double-stream and 38 single-stream blocks) from a BFL-layout GGUF checkpoint.
//
// One denoising step is a single compiled graph (graphs.BuildFluxTransformer):
// the packed latents, the text conditioning, the timestep embedding and the Euler
// step size are staged into it, one replay computes the velocity and applies
// latents += dt * v on the device. The weights stay block-quantised on the device
// (Q4_0 here) and are uploaded straight from the memory-mapped checkpoint into the
// graph's weight pool.
type MMDiTDenoiser struct {
	Base   *core.BaseModelRunner
	Reader *gguf.Reader
	Config FluxConfig
	Driver backend.GPUDriver
	Engine backend.MathEngine
	Stream backend.Stream

	mu    sync.Mutex
	graph *compiledFlux
	dTime backend.DevicePtr // the scaled timestep as one float32 (input of the SinCosTable)
}

// fluxMaxRegionOps bounds the ops of one compiled replay. A 1024x1024 step is about
// 25000 commands, and instantiating a HIP graph of that size overflows the native
// stack of the driver on Windows, so the step runs as a few smaller replays.
const fluxMaxRegionOps = 6000

type fluxGraphKey struct{ gridH, gridW, txtN int }

type compiledFlux struct {
	key fluxGraphKey
	g   *ggraph.Graph
	// regions are the consecutive parts of the step program, see fluxMaxRegionOps.
	regions []*gprogram.KernelProgram
	h       *graphs.FluxHandles
	imgN    int
	weights *ggufWeights

	// ts is the compiled timestep-embedding program (SinCosTable into the graph tensor TSin); built on the first step.
	ts *prog.Compiled
}

// NewMMDiTDenoiser returns a denoiser for the FLUX checkpoint reader with the
// given architecture.
func NewMMDiTDenoiser(base *core.BaseModelRunner, reader *gguf.Reader, cfg FluxConfig) *MMDiTDenoiser {
	m := &MMDiTDenoiser{Base: base, Reader: reader, Config: cfg}
	if base != nil && base.Gpuer != nil {
		m.Driver = base.Gpuer.Driver
		m.Engine = base.Gpuer.Engine
	}
	return m
}

// fillTensor stages floats copies of v into the tensor id of g, in bounded chunks.
func fillTensor(drv backend.GPUDriver, g *ggraph.Graph, id ggraph.TensorID, floats int, v float32) error {
	const chunk = 1 << 20
	buf := make([]float32, min(chunk, floats))
	for i := range buf {
		buf[i] = v
	}
	view := g.View(id, floats)
	if view == nil {
		return fmt.Errorf("tensor is not materialized")
	}
	for off := 0; off < floats; off += chunk {
		n := min(chunk, floats-off)
		if err := drv.MemcpyH2D(view.Offset(int64(off)*4, int64(n)*4), core.Float32ToBytes(buf[:n])); err != nil {
			return err
		}
	}
	return nil
}

// Prepare builds the compiled step for a gridH x gridW grid of image tokens and
// txtN text tokens (a no-op when it is already built for that shape). The
// previous graph, if any, is released first so only one weight pool is resident.
func (m *MMDiTDenoiser) Prepare(gridH, gridW, txtN int) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	key := fluxGraphKey{gridH, gridW, txtN}
	if m.graph != nil && m.graph.key == key {
		return nil
	}
	m.releaseLocked()
	if m.Driver == nil || m.Engine == nil {
		return fmt.Errorf("MMDiT denoiser needs a GPU driver and math engine")
	}
	mp, ok := m.Engine.(moduleProvider)
	if !ok {
		return fmt.Errorf("MMDiT denoiser: math engine does not expose Module()")
	}
	if gridH <= 0 || gridW <= 0 || txtN <= 0 {
		return fmt.Errorf("MMDiT denoiser: %dx%d image tokens and %d text tokens", gridH, gridW, txtN)
	}
	cfg := m.Config
	weights, gw, err := fluxWeightsFromGGUF(m.Base, m.Reader, cfg)
	if err != nil {
		return err
	}
	imgN := gridH * gridW
	dCos, dSin, err := FluxRopeTablesDevice(backend.DriverContext{Driver: m.Driver, Stream: m.Stream}, m.Engine, cfg.Spec.Heads, cfg.AxesDims, cfg.RopeTheta, txtN, gridH, gridW)
	if err != nil {
		return err
	}
	defer func() { _ = m.Driver.Free(dCos) }()
	defer func() { _ = m.Driver.Free(dSin) }()

	g := ggraph.NewGraph(&ggraph.PlannedExecutor{Driver: m.Driver, Module: mp.Module()}, m.Stream)
	var h *graphs.FluxHandles
	prog, err := graphs.BuildProgram(g, func(bg *graphs.Builder) error {
		var berr error
		h, berr = bg.BuildFluxTransformer(weights, cfg.Spec, gridH, gridW, txtN)
		return berr
	})
	if err != nil {
		return err
	}
	if err := g.Materialize(m.Driver, gcompile.PlannedBuffers{}); err != nil {
		return err
	}
	fail := func(e error) error {
		g.ReleasePools(m.Driver)
		return e
	}
	if err := g.StageDevice(m.Driver, h.Cos, dCos, int(dCos.Size()/4)); err != nil {
		return fail(fmt.Errorf("MMDiT denoiser: stage rotary cos table: %w", err))
	}
	if err := g.StageDevice(m.Driver, h.Sin, dSin, int(dSin.Size()/4)); err != nil {
		return fail(fmt.Errorf("MMDiT denoiser: stage rotary sin table: %w", err))
	}
	if err := fillTensor(m.Driver, g, h.Ones, graphs.FluxOnesFloats(cfg.Spec, imgN, txtN), 1); err != nil {
		return fail(fmt.Errorf("MMDiT denoiser: stage ones: %w", err))
	}
	regions, err := graphs.SplitProgram(prog, fluxMaxRegionOps)
	if err != nil {
		return fail(err)
	}
	g.CacheLimit = len(regions) + 2
	m.graph = &compiledFlux{key: key, g: g, regions: regions, h: h, imgN: imgN, weights: gw}
	return nil
}

func (m *MMDiTDenoiser) current() (*compiledFlux, error) {
	if m.graph == nil {
		return nil, fmt.Errorf("MMDiT denoiser: Prepare has not been called")
	}
	return m.graph, nil
}

// SetConditioning stages the T5 text embedding (txtN x JointDim floats) and the
// pooled CLIP vector (PooledDim floats), both device buffers, for the following steps.
func (m *MMDiTDenoiser) SetConditioning(dTxt, dPooled backend.DevicePtr) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	c, err := m.current()
	if err != nil {
		return err
	}
	s := m.Config.Spec
	txtFloats := c.key.txtN * s.JointDim
	if dTxt == nil || int(dTxt.Size()/4) < txtFloats {
		return fmt.Errorf("MMDiT denoiser: text embedding must hold %d x %d floats", c.key.txtN, s.JointDim)
	}
	if dPooled == nil || int(dPooled.Size()/4) < s.PooledDim {
		return fmt.Errorf("MMDiT denoiser: pooled vector must hold %d floats", s.PooledDim)
	}
	if err := m.Driver.SynchronizeDevice(); err != nil {
		return err
	}
	if err := c.g.StageDevice(m.Driver, c.h.Txt, dTxt, txtFloats); err != nil {
		return fmt.Errorf("MMDiT denoiser: stage text embedding: %w", err)
	}
	if err := c.g.StageDevice(m.Driver, c.h.Pooled, dPooled, s.PooledDim); err != nil {
		return fmt.Errorf("MMDiT denoiser: stage pooled vector: %w", err)
	}
	return nil
}

// SetLatents stages the packed latents ([imgN, InChannels] floats on the device).
func (m *MMDiTDenoiser) SetLatents(dLatents backend.DevicePtr) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	c, err := m.current()
	if err != nil {
		return err
	}
	n := c.imgN * m.Config.Spec.InChannels
	if dLatents == nil || int(dLatents.Size()/4) < n {
		return fmt.Errorf("MMDiT denoiser: latents must hold %d floats", n)
	}
	if err := m.Driver.SynchronizeDevice(); err != nil {
		return err
	}
	return c.g.StageDevice(m.Driver, c.h.Latents, dLatents, n)
}

// Step runs one denoising step at the given sigma: the model predicts the
// velocity at the timestep sigma * numTrainTimesteps and the latents advance by
// dt * velocity (dt = sigma_next - sigma, negative on the way from noise to image).
func (m *MMDiTDenoiser) Step(sigma, dt float64) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	c, err := m.current()
	if err != nil {
		return err
	}
	s := m.Config.Spec
	if m.dTime == nil {
		p, err := m.Driver.Alloc(4)
		if err != nil {
			return fmt.Errorf("MMDiT denoiser: timestep buffer: %w", err)
		}
		m.dTime = p
	}
	t32 := []float32{float32(sigma * float64(m.Config.Scheduler.NumTrainTimesteps))}
	if err := m.Driver.MemcpyH2D(m.dTime, core.Float32ToBytes(t32)); err != nil {
		return fmt.Errorf("MMDiT denoiser: stage timestep: %w", err)
	}
	if c.ts == nil {
		drvCtx := backend.DriverContext{Driver: m.Driver, Stream: m.Stream}
		p := prog.NewPlan(m.Engine, drvCtx)
		p.SinCosTable(c.g.View(c.h.TSin, s.TimeDim), m.dTime, m.dTime, 1, s.TimeDim/2, backend.SINCOS_COS_SIN, 10000, float32(s.TimeDim/2))
		ts, err := p.Build()
		if err != nil {
			return fmt.Errorf("MMDiT denoiser: timestep embedding program: %w", err)
		}
		c.ts = ts
	}
	if err := c.ts.Run(); err != nil {
		return fmt.Errorf("MMDiT denoiser: timestep embedding: %w", err)
	}
	if err := m.Driver.CommitDeferred(m.Stream); err != nil {
		return fmt.Errorf("MMDiT denoiser: stage timestep embedding: %w", err)
	}
	if err := fillTensor(m.Driver, c.g, c.h.DTile, c.imgN*s.InChannels, float32(dt)); err != nil {
		return fmt.Errorf("MMDiT denoiser: stage step size: %w", err)
	}
	for i, part := range c.regions {
		if err := c.g.StartPlanned().AddProgram(fmt.Sprintf("flux.%d", i), part).ExecutePlanned(); err != nil {
			return fmt.Errorf("region %d of %d: %w", i+1, len(c.regions), err)
		}
	}
	return nil
}

// Latents copies the current packed latents into a new device buffer the caller frees.
func (m *MMDiTDenoiser) Latents() (backend.DevicePtr, error) {
	return m.readTensor(func(c *compiledFlux) (ggraph.TensorID, int) {
		return c.h.Latents, c.imgN * m.Config.Spec.InChannels
	})
}

// Image copies the current latents, unpacked to the VAE layout [LatentChannels, 2 gridH, 2 gridW],
// into a new device buffer the caller frees.
func (m *MMDiTDenoiser) Image() (backend.DevicePtr, error) {
	return m.readTensor(func(c *compiledFlux) (ggraph.TensorID, int) {
		return c.h.Image, c.imgN * m.Config.Spec.InChannels
	})
}

// Velocity copies the velocity predicted by the last step into a new device buffer the caller frees.
func (m *MMDiTDenoiser) Velocity() (backend.DevicePtr, error) {
	return m.readTensor(func(c *compiledFlux) (ggraph.TensorID, int) {
		return c.h.Velocity, c.imgN * m.Config.Spec.InChannels
	})
}

func (m *MMDiTDenoiser) readTensor(pick func(*compiledFlux) (ggraph.TensorID, int)) (backend.DevicePtr, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	c, err := m.current()
	if err != nil {
		return nil, err
	}
	id, n := pick(c)
	out, err := m.Driver.Alloc(int64(n) * 4)
	if err != nil {
		return nil, fmt.Errorf("MMDiT denoiser: alloc output: %w", err)
	}
	if err := m.Driver.MemcpyD2D(out, 0, c.g.View(id, n), 0, int64(n)*4); err != nil {
		_ = m.Driver.Free(out)
		return nil, fmt.Errorf("MMDiT denoiser: read output: %w", err)
	}
	return out, nil
}

func (m *MMDiTDenoiser) releaseLocked() {
	if m.dTime != nil && m.Driver != nil {
		_ = m.Driver.Free(m.dTime)
		m.dTime = nil
	}
	if m.graph != nil && m.Driver != nil {
		m.graph.ts.Release()
		m.graph.g.ReleasePools(m.Driver)
		if m.graph.weights != nil {
			m.graph.weights.loader.Free()
		}
	}
	m.graph = nil
}

// Release frees the compiled step and its weight pool.
func (m *MMDiTDenoiser) Release() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.releaseLocked()
}

// Close releases the denoiser.
func (m *MMDiTDenoiser) Close() error {
	m.Release()
	return nil
}
