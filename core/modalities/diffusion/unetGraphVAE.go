package diffusion

import (
	"context"
	"fmt"
	"sync"

	"github.com/siherrmann/gpuer/backend"
	gcompile "github.com/siherrmann/gpuer/core/engine/compile"
	ggraph "github.com/siherrmann/gpuer/core/engine/graph"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/modalities/diffusion/graphs"
)

// ICB execution of the VAE decoder, on the shared graph runtime.
//
// Everything that used to be written out per modality — plan, allocate, zero,
// pack weights, compile, cache, stage, execute, read back — now lives in
// ggraph.Graph. What remains here is the part that is actually specific to the
// VAE: which ops, in which order, and what its inputs are.

type vaeGraphKey struct{ latentChannels, latentH, latentW int }

type compiledVAEGraph struct {
	g         *ggraph.Graph
	in, out   ggraph.TensorID
	inFloats  int
	outFloats int
}

type vaeGraphCache struct {
	mu      sync.Mutex
	entries map[vaeGraphKey]*compiledVAEGraph
}

func (c *vaeGraphCache) release(drv backend.GPUDriver) {
	c.mu.Lock()
	defer c.mu.Unlock()
	for k, e := range c.entries {
		e.g.ReleasePools(drv)
		delete(c.entries, k)
	}
}

// vaeDecoderStages mirrors the stage table DecodeLatentsDev walks.
var vaeDecoderStages = []graphs.VAEUpStage{
	{InC: 512, OutC: 512, HasUp: true}, {InC: 512, OutC: 512, HasUp: true},
	{InC: 512, OutC: 256, HasUp: true}, {InC: 256, OutC: 128, HasUp: false},
}

func (v *VAEDecoder2D) buildCompiledVAE(key vaeGraphKey) (*compiledVAEGraph, error) {
	r := v.initPreResolved()
	if r == nil {
		return nil, fmt.Errorf("vae graph: weights not resolved")
	}
	mp, ok := v.Engine.(moduleProvider)
	if !ok {
		return nil, fmt.Errorf("vae graph: math engine does not expose Module()")
	}

	sf := v.ScaleFactor
	if sf == 0 {
		sf = 0.18215
	}
	v.ensureBias05()
	if err := v.ensureShift(r, key.latentChannels); err != nil {
		return nil, err
	}

	exec := &ggraph.PlannedExecutor{Driver: v.Driver, Module: mp.Module()}
	g := ggraph.NewGraph(exec, v.gpuCtx().DriverContext().Stream)

	var in, out ggraph.TensorID
	prog, err := graphs.BuildProgram(g, func(bg *graphs.Builder) error {
		in = bg.P.Pinned("latents", key.latentChannels*key.latentH*key.latentW)
		o, berr := bg.BuildVAEDecoder(r, in, key.latentChannels, key.latentH, key.latentW,
			float32(1.0/sf), vaeDecoderStages, v.dBias05)
		out = o
		return berr
	})
	if err != nil {
		return nil, err
	}
	if err := g.Materialize(v.Driver, gcompile.PlannedBuffers{FullPrecisionConv: v.FullPrecisionConv}); err != nil {
		return nil, err
	}
	g.StartPlanned().AddProgram("vae", prog)

	return &compiledVAEGraph{
		g: g, in: in, out: out,
		inFloats:  key.latentChannels * key.latentH * key.latentW,
		outFloats: 3 * (key.latentH * 8) * (key.latentW * 8),
	}, nil
}

// TODO: add comment
func (v *VAEDecoder2D) DecodeLatentsDevICB(ctx context.Context, dLatents backend.DevicePtr,
	latentH, latentW int) (backend.DevicePtr, error) {
	if v.Driver == nil || v.Engine == nil || dLatents == nil {
		return nil, fmt.Errorf("DecodeLatentsDevICB: decoder not initialised")
	}
	key := vaeGraphKey{v.latentChannels(), latentH, latentW}

	v.graphCache.mu.Lock()
	if v.graphCache.entries == nil {
		v.graphCache.entries = map[vaeGraphKey]*compiledVAEGraph{}
	}
	entry, ok := v.graphCache.entries[key]
	if !ok {
		built, err := v.buildCompiledVAE(key)
		if err != nil {
			v.graphCache.mu.Unlock()
			return nil, err
		}
		v.graphCache.entries[key] = built
		entry = built
	}
	v.graphCache.mu.Unlock()

	stream := v.gpuCtx().DriverContext().Stream
	if err := v.Driver.CommitDeferred(stream); err != nil {
		return nil, fmt.Errorf("DecodeLatentsDevICB: flush producers: %w", err)
	}
	if err := v.Driver.SynchronizeDevice(); err != nil {
		return nil, fmt.Errorf("DecodeLatentsDevICB: sync producers: %w", err)
	}
	if err := entry.g.StageDevice(v.Driver, entry.in, dLatents, entry.inFloats); err != nil {
		return nil, fmt.Errorf("DecodeLatentsDevICB: stage latents: %w", err)
	}
	if err := entry.g.Rewind().ExecutePlanned(); err != nil {
		return nil, err
	}

	outBytes := int64(entry.outFloats) * 4
	dOut, err := v.allocBuf(outBytes)
	if err != nil || dOut == nil {
		return nil, fmt.Errorf("DecodeLatentsDevICB: alloc output: %v", err)
	}
	if err := v.Driver.MemcpyD2D(dOut, 0, entry.g.View(entry.out, entry.outFloats), 0, outBytes); err != nil {
		v.freeBuf(dOut)
		return nil, fmt.Errorf("DecodeLatentsDevICB: read output: %w", err)
	}
	return dOut, nil
}

// latentChannels returns the latent width the decoder was configured for (4 unless set).
func (v *VAEDecoder2D) latentChannels() int {
	if v.LatentChannels > 0 {
		return v.LatentChannels
	}
	return 4
}

// ensureShift uploads the per-channel shift_factor vector the decoder adds after
// the rescale, and hands it to the resolved weights; a decoder without a
// ShiftFactor (SD, SDXL) has none.
func (v *VAEDecoder2D) ensureShift(r *vaePreResolvedWeights, channels int) error {
	if v.ShiftFactor == 0 {
		r.LatentShift = nil
		return nil
	}
	if v.dShift == nil || v.dShift.Size() != int64(channels)*4 {
		if v.dShift != nil {
			_ = v.Driver.Free(v.dShift)
			v.dShift = nil
		}
		p, err := v.Driver.Alloc(int64(channels) * 4)
		if err != nil {
			return fmt.Errorf("vae graph: alloc shift vector: %w", err)
		}
		shift := make([]float32, channels)
		for i := range shift {
			shift[i] = v.ShiftFactor
		}
		if err := v.Driver.MemcpyH2D(p, core.Float32ToBytes(shift)); err != nil {
			_ = v.Driver.Free(p)
			return fmt.Errorf("vae graph: upload shift vector: %w", err)
		}
		v.dShift = p
	}
	r.LatentShift = v.dShift
	return nil
}
