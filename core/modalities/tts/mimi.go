package tts

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/graph/ops"
	"github.com/siherrmann/modelrunner/core/graph/prog"
)

// mimiDecoder is the synthesis half of Mimi: it turns one 32-dimensional
// latent (12.5 Hz) into 1920 samples of 24 kHz audio, i.e. exactly 80 ms.
//
// The chain, with the tensor width at each stage for one latent frame:
//
//	latent            [32, 1]
//	  quantizer 1x1   [512, 1]
//	  upsample x16    [512, 16]     depthwise transposed conv, k=32 s=16
//	  transformer     [512, 16]     2 layers, 8 heads, 250-frame window
//	  SEANet k=7      [512, 16]
//	  ELU, convtr x6  [256, 96]     + one residual block
//	  ELU, convtr x5  [128, 480]    + one residual block
//	  ELU, convtr x4  [64, 1920]    + one residual block
//	  ELU, conv k=3   [1, 1920]
//
// EVERY convolution here is streaming. Each one carries the tail of its
// own previous input (or, for the transposed ones, the overlap its
// previous output left hanging past the frame boundary) and splices it in
// before convolving. That is what makes frame-at-a-time decoding produce
// the same samples as decoding the whole utterance at once -- and it is
// also why a decoder is not a pure function of one latent, so resetting
// state between utterances is mandatory, not hygiene.
//
// Buffers are all sized at construction. The shapes above are fixed by
// the architecture once "one latent per step" is chosen, so there is no
// reason to allocate per frame.
type mimiDecoder struct {
	ctx core.GPUContext
	cfg Config

	quantProj *streamConv   // 1x1, stateless
	upsample  *streamConvTr // depthwise, k=2*stride
	tr        *streamingTransformer

	// seanet is the decoder stack in order. Each entry is one of a
	// convolution, a transposed convolution, an ELU, or a residual block.
	seanet []seanetOp

	dLatentCM backend.DevicePtr // [latentDim, 1] channel-major latent
	dQuant    backend.DevicePtr // [codecDim, 1]
	dUps      backend.DevicePtr // [codecDim, framesPerLatent]
	dTokens   backend.DevicePtr // [framesPerLatent, dModel] for the transformer
	dTrOut    backend.DevicePtr // [dModel, framesPerLatent] back to channel-major

	// dStd/dMean, when set (SetDenorm), turn the LM latent into the decoder input inside the program.
	dStd, dMean backend.DevicePtr
	progs       *backend.ProgramCache[decodeKey]

	framesPerLatent int
	samplesPerFrame int
}

// seanetOp is one step of the SEANet decoder. Exactly one of conv,
// convTr or res is non-nil; all nil means ELU.
type seanetOp struct {
	conv   *streamConv
	convTr *streamConvTr
	res    *seanetResBlock
	dOut   backend.DevicePtr // preallocated output for this op
	outCh  int
	outT   int
}

// seanetResBlock is ELU -> conv(k) -> ELU -> conv(1) -> add input.
type seanetResBlock struct {
	conv1, conv2 *streamConv
	dAct1, dAct2 backend.DevicePtr
	dMid         backend.DevicePtr
	dMidAct      backend.DevicePtr
}

// streamConv is a StreamingConv1d: a "valid" convolution over this
// frame's input with the previous frame's tail spliced on in front.
//
// ctxLen is (kernel-1)*dilation + 1 - stride, the number of input frames
// the next call needs. A 1x1 convolution has ctxLen 0 and therefore no
// state at all, which is why the residual blocks' second convolution
// keeps nothing.
type streamConv struct {
	w, b                                        backend.DevicePtr
	inCh, outCh, kernel, stride, dilation, grps int
	ctxLen                                      int
	dPrev                                       backend.DevicePtr // [inCh, ctxLen], nil when ctxLen == 0
	dCat                                        backend.DevicePtr // [inCh, ctxLen+inT]
	inT, outT                                   int
}

// streamConvTr is a StreamingConvTranspose1d. A transposed convolution
// writes (inT-1)*stride + kernel frames, which is kernel-stride more than
// the inT*stride this frame owns. That overhang belongs to the NEXT
// frame, so it is saved (with the bias removed, since the next call's own
// output will add the bias again) and added back into the head of the
// next output.
type streamConvTr struct {
	w, b, negB                       backend.DevicePtr
	inCh, outCh, kernel, stride, grp int
	tailLen                          int
	dPartial                         backend.DevicePtr // [outCh, tailLen]
	dPad                             backend.DevicePtr // [outCh, fullT] partial, zero-extended
	dFull                            backend.DevicePtr // [outCh, fullT]
	dZeros                           backend.DevicePtr // [outCh, fullT-tailLen]
	inT, fullT, outT                 int
}

func newMimiDecoder(ctx core.GPUContext, cfg Config, w *Weights, maxLatents int) (*mimiDecoder, error) {
	m := &mimiDecoder{
		ctx:             ctx,
		progs:           backend.NewProgramCache[decodeKey](nil),
		cfg:             cfg,
		framesPerLatent: cfg.UpsampleStride,
		samplesPerFrame: cfg.SamplesPerFrame(),
	}

	var err error
	if m.dLatentCM, err = ctx.AllocBuf(int64(cfg.LatentDim) * 4); err != nil {
		return nil, err
	}
	if m.dQuant, err = ctx.AllocBuf(int64(cfg.CodecDim) * 4); err != nil {
		return nil, err
	}
	if m.dUps, err = ctx.AllocBuf(int64(cfg.CodecDim*cfg.UpsampleStride) * 4); err != nil {
		return nil, err
	}

	m.quantProj, err = newStreamConv(ctx, w.Get("mimi.quantizer.output_proj.weight"), nil,
		cfg.LatentDim, cfg.CodecDim, 1, 1, 1, 1, 1)
	if err != nil {
		m.Close()
		return nil, fmt.Errorf("tts: mimi quantizer projection: %w", err)
	}

	m.upsample, err = newStreamConvTr(ctx, w.Get("mimi.upsample.convtr.convtr.weight"), nil,
		cfg.CodecDim, cfg.CodecDim, 2*cfg.UpsampleStride, cfg.UpsampleStride, cfg.CodecDim, 1)
	if err != nil {
		m.Close()
		return nil, fmt.Errorf("tts: mimi upsample: %w", err)
	}
	if m.upsample.outT != m.framesPerLatent {
		m.Close()
		return nil, fmt.Errorf("tts: upsample produces %d frames per latent, expected %d", m.upsample.outT, m.framesPerLatent)
	}

	layers := make([]transformerLayer, cfg.MimiLayers)
	for l := 0; l < cfg.MimiLayers; l++ {
		p := fmt.Sprintf("mimi.decoder_transformer.transformer.layers.%d.", l)
		layers[l] = transformerLayer{
			norm1W:      w.Get(p + "norm1.weight"),
			norm1B:      w.Get(p + "norm1.bias"),
			norm2W:      w.Get(p + "norm2.weight"),
			norm2B:      w.Get(p + "norm2.bias"),
			inProjW:     w.Get(p + "self_attn.in_proj.weight"),
			outProjW:    w.Get(p + "self_attn.out_proj.weight"),
			linear1W:    w.Get(p + "linear1.weight"),
			linear2W:    w.Get(p + "linear2.weight"),
			layerScale1: w.Get(p + "layer_scale_1.scale"),
			layerScale2: w.Get(p + "layer_scale_2.scale"),
		}
		if layers[l].inProjW == nil || layers[l].layerScale1 == nil {
			m.Close()
			return nil, fmt.Errorf("tts: checkpoint is missing mimi decoder transformer layer %d", l)
		}
	}
	capacity := maxLatents*m.framesPerLatent + m.framesPerLatent
	m.tr, err = newStreamingTransformer(ctx, cfg, layers, cfg.MimiDModel, cfg.MimiHeads, cfg.MimiFF,
		cfg.MimiContext, capacity,
		m.framesPerLatent,
		10000, 1e-5)
	if err != nil {
		m.Close()
		return nil, err
	}
	if m.dTokens, err = ctx.AllocBuf(int64(m.framesPerLatent*cfg.MimiDModel) * 4); err != nil {
		m.Close()
		return nil, err
	}
	if m.dTrOut, err = ctx.AllocBuf(int64(cfg.MimiDModel*m.framesPerLatent) * 4); err != nil {
		m.Close()
		return nil, err
	}

	if err := m.buildSEANet(w); err != nil {
		m.Close()
		return nil, err
	}
	if got := m.seanet[len(m.seanet)-1].outT; got != m.samplesPerFrame {
		m.Close()
		return nil, fmt.Errorf("tts: decoder emits %d samples per latent, config implies %d", got, m.samplesPerFrame)
	}
	return m, nil
}

// TODO: add comment
func (m *mimiDecoder) buildSEANet(w *Weights) error {
	cfg := m.cfg
	mult := 1
	for range cfg.CodecRatios {
		mult *= 2
	}

	ch := cfg.CodecDim
	t := m.framesPerLatent
	idx := 0

	add := func(op seanetOp) error {
		buf, err := m.ctx.AllocBuf(int64(op.outCh*op.outT) * 4)
		if err != nil {
			return err
		}
		op.dOut = buf
		m.seanet = append(m.seanet, op)
		ch, t = op.outCh, op.outT
		return nil
	}

	c0, err := newStreamConv(m.ctx, w.Get("mimi.decoder.model.0.conv.weight"), w.Get("mimi.decoder.model.0.conv.bias"),
		ch, mult*cfg.CodecFilters, cfg.CodecKernel, 1, 1, 1, t)
	if err != nil {
		return fmt.Errorf("tts: seanet conv 0: %w", err)
	}
	if err := add(seanetOp{conv: c0, outCh: c0.outCh, outT: c0.outT}); err != nil {
		return err
	}
	idx = 1

	for _, ratio := range cfg.CodecRatios {
		if err := add(seanetOp{outCh: ch, outT: t}); err != nil {
			return err
		}
		idx++

		name := fmt.Sprintf("mimi.decoder.model.%d.convtr.", idx)
		ct, err := newStreamConvTr(m.ctx, w.Get(name+"weight"), w.Get(name+"bias"),
			ch, ch/2, 2*ratio, ratio, 1, t)
		if err != nil {
			return fmt.Errorf("tts: seanet convtr %d: %w", idx, err)
		}
		if err := add(seanetOp{convTr: ct, outCh: ct.outCh, outT: ct.outT}); err != nil {
			return err
		}
		idx++

		for j := 0; j < cfg.CodecResLayers; j++ {
			dilation := 1
			for d := 0; d < j; d++ {
				dilation *= cfg.CodecDilBase
			}
			rb, err := m.newResBlock(w, idx, ch, t, dilation)
			if err != nil {
				return err
			}
			if err := add(seanetOp{res: rb, outCh: ch, outT: t}); err != nil {
				return err
			}
			idx++
		}
		mult /= 2
	}

	if err := add(seanetOp{outCh: ch, outT: t}); err != nil {
		return err
	}
	idx++
	name := fmt.Sprintf("mimi.decoder.model.%d.conv.", idx)
	cl, err := newStreamConv(m.ctx, w.Get(name+"weight"), w.Get(name+"bias"),
		ch, cfg.CodecChannels, cfg.CodecLastKern, 1, 1, 1, t)
	if err != nil {
		return fmt.Errorf("tts: seanet final conv %d: %w", idx, err)
	}
	return add(seanetOp{conv: cl, outCh: cl.outCh, outT: cl.outT})
}

func (m *mimiDecoder) newResBlock(w *Weights, idx, ch, t, dilation int) (*seanetResBlock, error) {
	hidden := ch / m.cfg.CodecCompress
	p1 := fmt.Sprintf("mimi.decoder.model.%d.block.1.conv.", idx)
	p3 := fmt.Sprintf("mimi.decoder.model.%d.block.3.conv.", idx)

	c1, err := newStreamConv(m.ctx, w.Get(p1+"weight"), w.Get(p1+"bias"),
		ch, hidden, m.cfg.CodecResKernel, 1, dilation, 1, t)
	if err != nil {
		return nil, fmt.Errorf("tts: seanet res block %d conv1: %w", idx, err)
	}
	c2, err := newStreamConv(m.ctx, w.Get(p3+"weight"), w.Get(p3+"bias"),
		hidden, ch, 1, 1, 1, 1, c1.outT)
	if err != nil {
		return nil, fmt.Errorf("tts: seanet res block %d conv2: %w", idx, err)
	}

	rb := &seanetResBlock{conv1: c1, conv2: c2}
	if rb.dAct1, err = m.ctx.AllocBuf(int64(ch*t) * 4); err != nil {
		return nil, err
	}
	if rb.dMid, err = m.ctx.AllocBuf(int64(hidden*c1.outT) * 4); err != nil {
		return nil, err
	}
	if rb.dMidAct, err = m.ctx.AllocBuf(int64(hidden*c1.outT) * 4); err != nil {
		return nil, err
	}
	if rb.dAct2, err = m.ctx.AllocBuf(int64(ch*c2.outT) * 4); err != nil {
		return nil, err
	}
	return rb, nil
}

// Decode runs one latent frame (in the LM's normalised space when SetDenorm was called, otherwise already denormalised)
// through the decoder and returns the buffer holding the audio and its sample count. The work is launched on the stream
// and not waited for: reading the buffer (MemcpyD2H) synchronises.
func (m *mimiDecoder) Decode(dLatent backend.DevicePtr) (backend.DevicePtr, int, error) {
	if ops.MathEngine(m.ctx) == nil {
		return nil, 0, fmt.Errorf("tts: no MathEngine available")
	}
	if err := m.tr.prepare(m.framesPerLatent); err != nil {
		return nil, 0, fmt.Errorf("tts: mimi transformer: %w", err)
	}
	key := decodeKey{in: backend.KeyOf(dLatent), observe: m.tr.observeLayer != nil}
	p, err := m.progs.GetOr(key, func() (*backend.Program, error) { return m.buildDecode(dLatent, key.observe) })
	if err != nil {
		return nil, 0, fmt.Errorf("tts: mimi program: %w", err)
	}
	if err := m.tr.advance(p, m.framesPerLatent); err != nil {
		return nil, 0, fmt.Errorf("tts: mimi transformer: %w", err)
	}
	return m.seanet[len(m.seanet)-1].dOut, m.samplesPerFrame, nil
}

type decodeKey struct {
	in      backend.PtrKey
	observe bool
}

// SetDenorm makes Decode take the language model's normalised latent: latent * std + mean is the decoder's input.
func (m *mimiDecoder) SetDenorm(std, mean backend.DevicePtr) {
	m.dStd, m.dMean = std, mean
	if m.progs != nil {
		m.progs.Release()
	}
}

func (m *mimiDecoder) buildDecode(dLatent backend.DevicePtr, observe bool) (*backend.Program, error) {
	b := prog.New(m.ctx)
	if err := m.recordDecode(b, dLatent, observe); err != nil {
		return nil, err
	}
	return b.Build()
}

// recordDecode records the whole latent-to-audio chain (transformer positions come from the transformer's state block).
func (m *mimiDecoder) recordDecode(b *prog.Builder, dLatent backend.DevicePtr, observe bool) error {
	if m.dStd != nil {
		b.Mul(dLatent, m.dStd, m.dLatentCM, m.cfg.LatentDim)
		b.Add(m.dLatentCM, m.dMean, m.dLatentCM, m.cfg.LatentDim)
	} else {
		b.Copy(dLatent, m.dLatentCM, int64(m.cfg.LatentDim)*4)
	}

	dCur := m.quantProj.record(b, m.dLatentCM, m.dQuant)
	dCur = m.upsample.record(b, dCur, m.dUps)

	b.Transpose(dCur, m.dTokens, []int{m.cfg.MimiDModel, m.framesPerLatent}, []int{1, 0})
	b.Copy(m.dTokens, m.tr.scratch.dX, int64(m.framesPerLatent*m.cfg.MimiDModel)*4)
	m.tr.recordStep(b, m.framesPerLatent, observe)
	b.Transpose(m.tr.scratch.dX, m.dTrOut, []int{m.framesPerLatent, m.cfg.MimiDModel}, []int{1, 0})
	dCur = m.dTrOut

	for i := range m.seanet {
		op := &m.seanet[i]
		switch {
		case op.conv != nil:
			dCur = op.conv.record(b, dCur, op.dOut)
		case op.convTr != nil:
			dCur = op.convTr.record(b, dCur, op.dOut)
		case op.res != nil:
			op.res.record(b, dCur, op.dOut, op.outCh*op.outT)
			dCur = op.dOut
		default:
			b.ELU(dCur, op.dOut, op.outCh*op.outT, 1.0)
			dCur = op.dOut
		}
	}
	return nil
}

// TODO: add comment
func (m *mimiDecoder) Reset() error {
	if err := m.upsample.reset(m.ctx); err != nil {
		return err
	}
	for i := range m.seanet {
		op := &m.seanet[i]
		if op.conv != nil {
			if err := op.conv.reset(m.ctx); err != nil {
				return err
			}
		}
		if op.convTr != nil {
			if err := op.convTr.reset(m.ctx); err != nil {
				return err
			}
		}
		if op.res != nil {
			if err := op.res.conv1.reset(m.ctx); err != nil {
				return err
			}
			if err := op.res.conv2.reset(m.ctx); err != nil {
				return err
			}
		}
	}
	m.tr.pos = 0
	return m.ctx.Driver.SynchronizeDevice()
}

func (m *mimiDecoder) Close() {
	if m == nil {
		return
	}
	if m.progs != nil {
		m.progs.Release()
	}
	m.ctx.FreeBuf(m.dLatentCM)
	m.ctx.FreeBuf(m.dQuant)
	m.ctx.FreeBuf(m.dUps)
	m.ctx.FreeBuf(m.dTokens)
	m.ctx.FreeBuf(m.dTrOut)
	if m.quantProj != nil {
		m.quantProj.close(m.ctx)
	}
	if m.upsample != nil {
		m.upsample.close(m.ctx)
	}
	if m.tr != nil {
		m.tr.Close()
	}
	for i := range m.seanet {
		op := &m.seanet[i]
		m.ctx.FreeBuf(op.dOut)
		if op.conv != nil {
			op.conv.close(m.ctx)
		}
		if op.convTr != nil {
			op.convTr.close(m.ctx)
		}
		if op.res != nil {
			op.res.close(m.ctx)
		}
	}
	m.seanet = nil
}

// --- streaming convolution -------------------------------------------

func newStreamConv(ctx core.GPUContext, w, b backend.DevicePtr, inCh, outCh, kernel, stride, dilation, groups, inT int) (*streamConv, error) {
	if w == nil {
		return nil, fmt.Errorf("missing weight")
	}
	c := &streamConv{
		w: w, b: b,
		inCh: inCh, outCh: outCh, kernel: kernel, stride: stride, dilation: dilation, grps: groups,
		inT: inT,
	}
	c.ctxLen = (kernel-1)*dilation + 1 - stride
	if c.ctxLen < 0 {
		c.ctxLen = 0
	}
	total := c.ctxLen + inT
	c.outT = (total-(kernel-1)*dilation-1)/stride + 1
	if c.outT <= 0 {
		return nil, fmt.Errorf("input of %d frames is shorter than a kernel of %d (dilation %d)", inT, kernel, dilation)
	}
	if c.ctxLen > 0 {
		var err error
		if c.dPrev, err = ctx.AllocBuf(int64(inCh*c.ctxLen) * 4); err != nil {
			return nil, err
		}
		if c.dCat, err = ctx.AllocBuf(int64(inCh*total) * 4); err != nil {
			return nil, err
		}
		if err := zeroBuffer(ctx, c.dPrev, inCh*c.ctxLen); err != nil {
			return nil, err
		}
	}
	return c, nil
}

// record records the convolution over this frame's input with the previous frame's tail spliced on in front, and the
// save of the new tail; the output lands in dOut.
func (c *streamConv) record(b *prog.Builder, dIn, dOut backend.DevicePtr) backend.DevicePtr {
	src, srcT := dIn, c.inT
	if c.ctxLen > 0 {
		b.Concat(c.dPrev, dIn, c.dCat, c.inCh, c.ctxLen, c.inT)
		src, srcT = c.dCat, c.ctxLen+c.inT
	}
	b.Conv1D(c.w, c.b, src, dOut, c.inCh, c.outCh, srcT, c.kernel, c.stride, c.dilation, c.grps, c.outT)
	if c.ctxLen > 0 {
		b.Slice(c.dCat, c.dPrev, c.inCh, srcT, srcT-c.ctxLen, c.ctxLen)
	}
	return dOut
}

func (c *streamConv) reset(ctx core.GPUContext) error {
	if c.ctxLen == 0 {
		return nil
	}
	return zeroBuffer(ctx, c.dPrev, c.inCh*c.ctxLen)
}

func (c *streamConv) close(ctx core.GPUContext) {
	ctx.FreeBuf(c.dPrev)
	ctx.FreeBuf(c.dCat)
	c.dPrev, c.dCat = nil, nil
}

// --- streaming transposed convolution ---------------------------------

func newStreamConvTr(ctx core.GPUContext, w, b backend.DevicePtr, inCh, outCh, kernel, stride, groups, inT int) (*streamConvTr, error) {
	if w == nil {
		return nil, fmt.Errorf("missing weight")
	}
	c := &streamConvTr{
		w: w, b: b,
		inCh: inCh, outCh: outCh, kernel: kernel, stride: stride, grp: groups,
		inT: inT,
	}
	c.fullT = (inT-1)*stride + kernel
	c.tailLen = kernel - stride
	if c.tailLen < 0 {
		c.tailLen = 0
	}
	c.outT = c.fullT - c.tailLen

	var err error
	if c.dFull, err = ctx.AllocBuf(int64(outCh*c.fullT) * 4); err != nil {
		return nil, err
	}
	if c.tailLen > 0 {
		if c.dPartial, err = ctx.AllocBuf(int64(outCh*c.tailLen) * 4); err != nil {
			return nil, err
		}
		if c.dPad, err = ctx.AllocBuf(int64(outCh*c.fullT) * 4); err != nil {
			return nil, err
		}
		if c.dZeros, err = ctx.AllocBuf(int64(outCh*(c.fullT-c.tailLen)) * 4); err != nil {
			return nil, err
		}
		if err := zeroBuffer(ctx, c.dPartial, outCh*c.tailLen); err != nil {
			return nil, err
		}
		if err := zeroBuffer(ctx, c.dZeros, outCh*(c.fullT-c.tailLen)); err != nil {
			return nil, err
		}
	}
	if b != nil && c.tailLen > 0 {
		// the bias the next frame's output adds again: -bias, computed on the device
		if c.negB, err = ctx.AllocBuf(int64(outCh) * 4); err != nil {
			return nil, err
		}
		if err := runOnce(ctx, func(pb *prog.Builder) { pb.Scale(b, c.negB, outCh, -1) }); err != nil {
			return nil, err
		}
	}
	return c, nil
}

// record records the transposed convolution with the overlap bookkeeping across frames; the output lands in dOut.
func (c *streamConvTr) record(b *prog.Builder, dIn, dOut backend.DevicePtr) backend.DevicePtr {
	b.ConvTranspose1D(c.w, c.b, dIn, c.dFull, c.inCh, c.outCh, c.inT, c.kernel, c.stride, c.grp, c.fullT)
	if c.tailLen == 0 {
		b.Copy(c.dFull, dOut, int64(c.outCh*c.outT)*4)
		return dOut
	}
	b.Concat(c.dPartial, c.dZeros, c.dPad, c.outCh, c.tailLen, c.fullT-c.tailLen)
	b.Add(c.dFull, c.dPad, c.dFull, c.outCh*c.fullT)
	b.Slice(c.dFull, c.dPartial, c.outCh, c.fullT, c.fullT-c.tailLen, c.tailLen)
	b.BiasAddNCHW(c.dPartial, c.negB, c.dPartial, 1, c.outCh, c.tailLen)
	b.Slice(c.dFull, dOut, c.outCh, c.fullT, 0, c.outT)
	return dOut
}

func (c *streamConvTr) reset(ctx core.GPUContext) error {
	if c.tailLen == 0 {
		return nil
	}
	return zeroBuffer(ctx, c.dPartial, c.outCh*c.tailLen)
}

func (c *streamConvTr) close(ctx core.GPUContext) {
	for _, p := range []backend.DevicePtr{c.dFull, c.dPartial, c.dPad, c.dZeros, c.negB} {
		ctx.FreeBuf(p)
	}
	c.dFull, c.dPartial, c.dPad, c.dZeros, c.negB = nil, nil, nil, nil, nil
}

// --- residual block ---------------------------------------------------

func (r *seanetResBlock) record(b *prog.Builder, dIn, dOut backend.DevicePtr, n int) {
	b.ELU(dIn, r.dAct1, r.conv1.inCh*r.conv1.inT, 1.0)
	r.conv1.record(b, r.dAct1, r.dMid)
	b.ELU(r.dMid, r.dMidAct, r.conv1.outCh*r.conv1.outT, 1.0)
	r.conv2.record(b, r.dMidAct, r.dAct2)
	b.Add(dIn, r.dAct2, dOut, n)
}

func (r *seanetResBlock) close(ctx core.GPUContext) {
	r.conv1.close(ctx)
	r.conv2.close(ctx)
	for _, p := range []backend.DevicePtr{r.dAct1, r.dMid, r.dMidAct, r.dAct2} {
		ctx.FreeBuf(p)
	}
}

// --- helpers ----------------------------------------------------------

// TODO: add comment
func zeroBuffer(ctx core.GPUContext, p backend.DevicePtr, n int) error {
	if p == nil || n <= 0 {
		return nil
	}
	if err := ctx.Driver.SynchronizeDevice(); err != nil {
		return err
	}
	return ctx.Driver.MemcpyH2D(p, f32Bytes(make([]float32, n)))
}
