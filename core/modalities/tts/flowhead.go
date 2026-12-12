package tts

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/graph/prog"
)

// flowHead is SimpleMLPAdaLN: the conditioned MLP that turns the flow
// LM's hidden state plus Gaussian noise into one codec latent.
//
// Structurally a tiny DiT -- an input projection, `FlowDepth` residual
// blocks each modulated by adaptive layer norm (shift/scale/gate
// predicted from the conditioning vector), and a final modulated
// projection back down to the latent dimension.
//
// Two things are precomputed rather than run per step, both exactly
// equivalent to the reference:
//
//  1. The timestep embeddings. The reference computes
//     cat(cos(t*freqs), sin(t*freqs)) and pushes it through a small MLP
//     for each of the two time conditions, every single step. But t is
//     fixed by the decode schedule (step i uses s = i/n and t = (i+1)/n),
//     and freqs is a constant buffer from the checkpoint -- so the whole
//     thing is a constant per step index. It is evaluated once at
//     construction and kept as timeSum[i], already averaged over the two
//     conditions.
//  2. SiLU(y) feeding every adaLN_modulation. Each block has its own
//     modulation weight, but they all consume the same SiLU of the same
//     conditioning vector, so the activation is computed once per flow
//     decode and shared.
type flowHead struct {
	ctx core.GPUContext
	cfg Config

	condEmbedW, condEmbedB backend.DevicePtr // [flowDim, dModel], [flowDim]
	inputProjW, inputProjB backend.DevicePtr // [flowDim, latentDim], [flowDim]

	blocks []flowResBlock
	final  flowFinalLayer

	// timeSum[i] is (timeEmbed0(s_i) + timeEmbed1(t_i)) / numTimeConds
	// for decode step i -- a [flowDim] constant.
	timeSum []backend.DevicePtr

	// ones/zeros stand in for the final layer's non-affine LayerNorm,
	// whose gamma/beta the checkpoint does not carry. the recorded LayerNorm
	// treats a nil gamma as "skip the dispatch entirely", so passing nil
	// would silently leave the tensor unnormalized rather than
	// normalizing without scaling.
	dOnes, dZeros backend.DevicePtr

	scratch flowHeadScratch
}

type flowResBlock struct {
	adaLNW, adaLNB backend.DevicePtr // [3*flowDim, flowDim], [3*flowDim]
	inLNW, inLNB   backend.DevicePtr // [flowDim]
	mlp0W, mlp0B   backend.DevicePtr // [flowDim, flowDim]
	mlp2W, mlp2B   backend.DevicePtr
}

type flowFinalLayer struct {
	adaLNW, adaLNB   backend.DevicePtr // [2*flowDim, flowDim], [2*flowDim]
	linearW, linearB backend.DevicePtr // [latentDim, flowDim], [latentDim]
}

type flowHeadScratch struct {
	dY    backend.DevicePtr // [flowDim] conditioning
	dSY   backend.DevicePtr // [flowDim] SiLU(y), shared by every modulation
	dMod  backend.DevicePtr // [3*flowDim]
	dX    backend.DevicePtr // [flowDim]
	dH    backend.DevicePtr // [flowDim]
	dTmp  backend.DevicePtr // [flowDim]
	dMid  backend.DevicePtr // [flowDim]
	dOut  backend.DevicePtr // [latentDim]
	dCur  backend.DevicePtr // [latentDim] the running flow sample
	dStep backend.DevicePtr // [latentDim] one step's flow direction
}

func newFlowHead(ctx core.GPUContext, cfg Config, w *Weights, decodeSteps int) (*flowHead, error) {
	if decodeSteps < 1 {
		return nil, fmt.Errorf("tts: flow decode needs at least one step, got %d", decodeSteps)
	}
	f := &flowHead{ctx: ctx, cfg: cfg}

	req := func(name string) backend.DevicePtr {
		p, err := w.Require(name)
		if err != nil {
			return nil
		}
		return p
	}
	f.condEmbedW = req("flow_lm.flow_net.cond_embed.weight")
	f.condEmbedB = req("flow_lm.flow_net.cond_embed.bias")
	f.inputProjW = req("flow_lm.flow_net.input_proj.weight")
	f.inputProjB = req("flow_lm.flow_net.input_proj.bias")
	if f.condEmbedW == nil || f.inputProjW == nil {
		return nil, fmt.Errorf("tts: checkpoint is missing flow head projections")
	}

	for i := 0; i < cfg.FlowDepth; i++ {
		p := fmt.Sprintf("flow_lm.flow_net.res_blocks.%d.", i)
		b := flowResBlock{
			adaLNW: req(p + "adaLN_modulation.1.weight"),
			adaLNB: req(p + "adaLN_modulation.1.bias"),
			inLNW:  req(p + "in_ln.weight"),
			inLNB:  req(p + "in_ln.bias"),
			mlp0W:  req(p + "mlp.0.weight"),
			mlp0B:  req(p + "mlp.0.bias"),
			mlp2W:  req(p + "mlp.2.weight"),
			mlp2B:  req(p + "mlp.2.bias"),
		}
		if b.adaLNW == nil || b.mlp0W == nil || b.mlp2W == nil || b.inLNW == nil {
			return nil, fmt.Errorf("tts: checkpoint is missing flow head block %d", i)
		}
		f.blocks = append(f.blocks, b)
	}

	f.final = flowFinalLayer{
		adaLNW:  req("flow_lm.flow_net.final_layer.adaLN_modulation.1.weight"),
		adaLNB:  req("flow_lm.flow_net.final_layer.adaLN_modulation.1.bias"),
		linearW: req("flow_lm.flow_net.final_layer.linear.weight"),
		linearB: req("flow_lm.flow_net.final_layer.linear.bias"),
	}
	if f.final.adaLNW == nil || f.final.linearW == nil {
		return nil, fmt.Errorf("tts: checkpoint is missing the flow head final layer")
	}

	if err := f.allocScratch(); err != nil {
		f.Close()
		return nil, err
	}
	if err := f.precomputeTimeSums(w, decodeSteps); err != nil {
		f.Close()
		return nil, err
	}
	return f, nil
}

func (f *flowHead) allocScratch() error {
	d := f.cfg.FlowDim
	alloc := func(n int) (backend.DevicePtr, error) { return f.ctx.AllocBuf(int64(n) * 4) }
	var err error
	for _, spec := range []struct {
		dst *backend.DevicePtr
		n   int
	}{
		{&f.scratch.dY, d}, {&f.scratch.dSY, d}, {&f.scratch.dMod, 3 * d},
		{&f.scratch.dX, d}, {&f.scratch.dH, d}, {&f.scratch.dTmp, d}, {&f.scratch.dMid, d},
		{&f.scratch.dOut, f.cfg.LatentDim}, {&f.scratch.dCur, f.cfg.LatentDim}, {&f.scratch.dStep, f.cfg.LatentDim},
		{&f.dOnes, d}, {&f.dZeros, d},
	} {
		if *spec.dst, err = alloc(spec.n); err != nil {
			return fmt.Errorf("tts: allocating flow head scratch: %w", err)
		}
	}

	ones := make([]float32, d)
	for i := range ones {
		ones[i] = 1
	}
	if err := f.ctx.Driver.MemcpyH2D(f.dOnes, f32Bytes(ones)); err != nil {
		return fmt.Errorf("tts: uploading flow head ones: %w", err)
	}
	if err := f.ctx.Driver.MemcpyH2D(f.dZeros, f32Bytes(make([]float32, d))); err != nil {
		return fmt.Errorf("tts: uploading flow head zeros: %w", err)
	}
	return nil
}

// precomputeTimeSums evaluates the constant timestep conditioning of every decode step ONCE, as a single recorded program.
func (f *flowHead) precomputeTimeSums(w *Weights, decodeSteps int) error {
	b := prog.New(f.ctx)
	if err := b.Err(); err != nil {
		return fmt.Errorf("tts: %w", err)
	}
	if f.cfg.TimeConds < 1 || f.cfg.TimeConds > 2 {
		return fmt.Errorf("tts: %d time conditions is not supported", f.cfg.TimeConds)
	}
	d := f.cfg.FlowDim
	half := f.cfg.FreqEmbDim / 2

	freqs := make([]backend.DevicePtr, f.cfg.TimeConds)
	for c := 0; c < f.cfg.TimeConds; c++ {
		name := fmt.Sprintf("flow_lm.flow_net.time_embed.%d.freqs", c)
		// the host copy only validates the length; the values are read on the device
		vals, err := w.HostTensor(name)
		if err != nil {
			return err
		}
		if len(vals) != half {
			return fmt.Errorf("tts: %s has %d values, want %d", name, len(vals), half)
		}
		p, err := w.Require(name)
		if err != nil {
			return err
		}
		freqs[c] = p
	}

	// The flow times of every (step, condition) are the only host input of the timestep features; the cos/sin of time*freq is
	// computed on the device (SinCosTable) from the checkpoint frequencies.
	times := make([]float32, decodeSteps*f.cfg.TimeConds)
	for step := 0; step < decodeSteps; step++ {
		for c := 0; c < f.cfg.TimeConds; c++ {
			times[step*f.cfg.TimeConds+c] = float32(step+c) / float32(decodeSteps)
		}
	}
	dTimes, err := backend.AllocSlice(f.ctx.Driver, times)
	if err != nil {
		return err
	}
	defer f.ctx.FreeBuf(dTimes)

	tmp := make([]backend.DevicePtr, 0, 3+f.cfg.TimeConds)
	defer func() {
		for _, p := range tmp {
			f.ctx.FreeBuf(p)
		}
	}()
	alloc := func(n int) (backend.DevicePtr, error) {
		p, err := f.ctx.AllocBuf(int64(n) * 4)
		if err == nil {
			tmp = append(tmp, p)
		}
		return p, err
	}
	dEmb, err := alloc(f.cfg.FreqEmbDim)
	if err != nil {
		return err
	}
	dHid, err := alloc(d)
	if err != nil {
		return err
	}
	dAct, err := alloc(d)
	if err != nil {
		return err
	}
	perCond := make([]backend.DevicePtr, f.cfg.TimeConds)
	for c := range perCond {
		if perCond[c], err = alloc(d); err != nil {
			return err
		}
	}

	for step := 0; step < decodeSteps; step++ {
		for c := 0; c < f.cfg.TimeConds; c++ {
			dT := dTimes.Offset(int64(step*f.cfg.TimeConds+c)*4, 4)
			b.SinCosTable(dEmb, dT, freqs[c], 1, half, backend.SINCOS_COS_SIN, 0, 0)

			p := fmt.Sprintf("flow_lm.flow_net.time_embed.%d.mlp.", c)
			if err := f.recLinear(b, dEmb, w.Get(p+"0.weight"), w.Get(p+"0.bias"), dHid, d, f.cfg.FreqEmbDim); err != nil {
				return err
			}
			b.SiLU(dHid, dAct, d)
			if err := f.recLinear(b, dAct, w.Get(p+"2.weight"), w.Get(p+"2.bias"), dHid, d, d); err != nil {
				return err
			}
			b.VarianceNorm(dHid, w.Get(p+"3.alpha"), perCond[c], 1, d, 1e-5)
		}

		dSum, err := f.ctx.AllocBuf(int64(d) * 4)
		if err != nil {
			return err
		}
		f.timeSum = append(f.timeSum, dSum)
		switch f.cfg.TimeConds {
		case 1:
			b.Copy(perCond[0], dSum, int64(d)*4)
		case 2:
			b.AddAndScale(perCond[0], perCond[1], dSum, 0.5, d)
		default:
			return fmt.Errorf("tts: %d time conditions is not supported", f.cfg.TimeConds)
		}
	}
	return b.RunOnce()
}

// recLinear records y = W x + b for one row.
func (f *flowHead) recLinear(b *prog.Builder, dIn, dW, dB, dOut backend.DevicePtr, outDim, inDim int) error {
	if dW == nil {
		return fmt.Errorf("tts: flow head linear has no weight")
	}
	recLinear(b, dIn, dW, dOut, inDim, outDim)
	b.BiasAdd(dOut, dB, dOut, 1, outDim)
	return nil
}

// recModulate records out = norm * scale + norm + shift.
func (f *flowHead) recModulate(b *prog.Builder, dNorm, dScale, dShift, dOut backend.DevicePtr, n int) {
	b.Mul(dNorm, dScale, dOut, n)
	b.Add(dOut, dNorm, dOut, n)
	b.Add(dOut, dShift, dOut, n)
}

// recordDecode records the flow integration from the noise dNoise under the conditioning dCond; the sample ends in
// scratch.dCur (returned).
func (f *flowHead) recordDecode(b *prog.Builder, dCond, dNoise backend.DevicePtr) (backend.DevicePtr, error) {
	s := f.scratch
	d := f.cfg.FlowDim
	ld := f.cfg.LatentDim
	n := len(f.timeSum)

	b.Copy(dNoise, s.dCur, int64(ld)*4)

	for step := 0; step < n; step++ {
		if err := f.recLinear(b, dCond, f.condEmbedW, f.condEmbedB, s.dY, d, f.cfg.DModel); err != nil {
			return nil, fmt.Errorf("tts: flow cond embed: %w", err)
		}
		b.Add(s.dY, f.timeSum[step], s.dY, d)
		b.SiLU(s.dY, s.dSY, d)

		if err := f.recLinear(b, s.dCur, f.inputProjW, f.inputProjB, s.dX, d, ld); err != nil {
			return nil, fmt.Errorf("tts: flow input proj: %w", err)
		}

		for i, blk := range f.blocks {
			if err := f.recLinear(b, s.dSY, blk.adaLNW, blk.adaLNB, s.dMod, 3*d, d); err != nil {
				return nil, fmt.Errorf("tts: flow block %d modulation: %w", i, err)
			}
			byteD := int64(d) * 4
			dShift := s.dMod.Offset(0, byteD)
			dScale := s.dMod.Offset(byteD, byteD)
			dGate := s.dMod.Offset(2*byteD, byteD)

			b.LayerNorm(blk.inLNW, blk.inLNB, s.dX, s.dH, 1, d, 1e-6)
			f.recModulate(b, s.dH, dScale, dShift, s.dTmp, d)
			if err := f.recLinear(b, s.dTmp, blk.mlp0W, blk.mlp0B, s.dMid, d, d); err != nil {
				return nil, fmt.Errorf("tts: flow block %d mlp0: %w", i, err)
			}
			b.SiLU(s.dMid, s.dH, d)
			if err := f.recLinear(b, s.dH, blk.mlp2W, blk.mlp2B, s.dMid, d, d); err != nil {
				return nil, fmt.Errorf("tts: flow block %d mlp2: %w", i, err)
			}
			b.Mul(s.dMid, dGate, s.dMid, d)
			b.ResidualAdd(s.dX, s.dMid, d)
		}

		if err := f.recLinear(b, s.dSY, f.final.adaLNW, f.final.adaLNB, s.dMod, 2*d, d); err != nil {
			return nil, fmt.Errorf("tts: flow final modulation: %w", err)
		}
		byteD := int64(d) * 4
		dShift := s.dMod.Offset(0, byteD)
		dScale := s.dMod.Offset(byteD, byteD)
		b.LayerNorm(f.dOnes, f.dZeros, s.dX, s.dH, 1, d, 1e-6)
		f.recModulate(b, s.dH, dScale, dShift, s.dTmp, d)
		if err := f.recLinear(b, s.dTmp, f.final.linearW, f.final.linearB, s.dStep, ld, d); err != nil {
			return nil, fmt.Errorf("tts: flow final proj: %w", err)
		}

		b.Scale(s.dStep, s.dStep, ld, 1/float32(n))
		b.ResidualAdd(s.dCur, s.dStep, ld)
	}
	return s.dCur, nil
}

func (f *flowHead) Close() {
	if f == nil {
		return
	}
	for _, p := range f.timeSum {
		f.ctx.FreeBuf(p)
	}
	f.timeSum = nil
	for _, p := range []backend.DevicePtr{
		f.scratch.dY, f.scratch.dSY, f.scratch.dMod, f.scratch.dX, f.scratch.dH,
		f.scratch.dTmp, f.scratch.dMid, f.scratch.dOut, f.scratch.dCur, f.scratch.dStep,
		f.dOnes, f.dZeros,
	} {
		f.ctx.FreeBuf(p)
	}
	f.scratch = flowHeadScratch{}
	f.dOnes, f.dZeros = nil, nil
}
