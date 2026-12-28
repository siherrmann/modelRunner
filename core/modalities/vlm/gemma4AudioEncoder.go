package vlm

import (
	"fmt"
	"math"
	"sync"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/graph/prog"
)

// Gemma4AudioEncoder is Gemma 4's audio path: Gemma4AudioModel (convolutional
// subsampling + a conformer stack with chunked local relative-position
// attention) followed by embed_audio (RMSNorm without scale + a projection
// into the text model's width). It is shared by the Gemma 4 chat models
// (gemma4Ears) and EmbeddingGemma 2, which carries the same
// tower. All tensor math runs on the GPU in one compiled program per clip length, including the mel front end
// (gemma4AudioMel.go); the host only builds constant tables (DFT basis, mel
// filterbank, positional encoding, per-dim query scale, attention band mask)
// and layout.
//
// Chunked local attention (chunk 12, left context 13, right context 0 in every
// shipped checkpoint) is computed as dense per-head attention restricted to the
// causal band 0 <= i-j < ContextLeft-1:
//
//	score(i,j) = softcap( q_i . (k_scale k_j) + q_i . R[i-j] )
//
// with q_i pre-scaled by q_scale*softplus(per_dim_scale) and R[d] =
// relative_k_proj(posenc(d)). The relative term is produced with the same
// pad/shift trick as HF _rel_shift, expressed as a GEMM with ldc = S+1 into a
// zeroed buffer that is read back at an element offset of nPos-1.
//
// Because the right context is 0 and padding is on the right, valid outputs
// never depend on padded frames, so a clip is processed at exactly its valid
// length (equivalent to HF padded + masked run).
type Gemma4AudioEncoder struct {
	drv    backend.GPUDriver
	eng    backend.MathEngine
	stream backend.Stream
	spec   Gemma4AudioSpec

	conv0W, norm0W, norm0B  backend.DevicePtr
	conv1W, norm1W, norm1B  backend.DevicePtr
	inProjW                 backend.DevicePtr
	layers                  []gemma4AudioLayer
	outProjW, outProjB      backend.DevicePtr
	embedProjW, onesOut     backend.DevicePtr
	posenc                  backend.DevicePtr // [nPos, hidden]
	melCos, melSin, melBank backend.DevicePtr // constant front-end tables (gemma4AudioMel.go)
	owned                   []backend.DevicePtr

	// compiled programs by clip length (valid mel frames) / token count; mu serialises the runs.
	mu        sync.Mutex
	progs     *prog.Cache[g4aKey]
	projProgs *prog.Cache[g4apKey]
	melProgs  *prog.Cache[g4melKey]
}

type gemma4AudioClip struct {
	inMin, inMax, outMin, outMax float32
	inOn, outOn                  bool
}

type gemma4ALinear struct {
	w    backend.DevicePtr
	clip gemma4AudioClip
}

type gemma4AFFN struct {
	pre, post backend.DevicePtr
	l1, l2    gemma4ALinear
}

type gemma4AudioLayer struct {
	ff1, ff2                           gemma4AFFN
	normPreAttn, normPostAttn, normOut backend.DevicePtr
	q, k, v, post                      gemma4ALinear
	relK                               backend.DevicePtr
	perDim                             []float32 // q_scale*softplus(per_dim_scale)
	lcPre, lcNorm                      backend.DevicePtr
	lcStart, lcEnd                     gemma4ALinear
	lcConvW                            backend.DevicePtr
}

// NewGemma4AudioEncoder uploads the audio tower from provider (canonical HF
// names, "model.audio_tower.*" / "model.embed_audio.*": a safetensors reader,
// an mmproj Provider built from Gemma4AudioMMProjMapping, or a prefix adapter)
// and returns an encoder sized entirely by spec.
func NewGemma4AudioEncoder(drv backend.GPUDriver, eng backend.MathEngine, stream backend.Stream, provider core.TensorFloat32Provider, spec *Gemma4AudioSpec) (*Gemma4AudioEncoder, error) {
	if drv == nil || eng == nil || provider == nil || spec == nil {
		return nil, fmt.Errorf("gemma4 audio: driver, engine, provider and spec are all required")
	}
	if spec.NumHeads <= 0 || spec.HiddenDim <= 0 || spec.HiddenDim%spec.NumHeads != 0 {
		return nil, fmt.Errorf("gemma4 audio: hidden width %d must be a positive multiple of the %d attention heads", spec.HiddenDim, spec.NumHeads)
	}
	if spec.ConvChannels[0] <= 0 || spec.ConvChannels[1] <= 0 {
		return nil, fmt.Errorf("gemma4 audio: expected 2 positive subsampling channel counts, got %v", spec.ConvChannels)
	}
	if spec.ContextRight != 0 {
		return nil, fmt.Errorf("gemma4 audio: attention_context_right=%d unsupported (dense-band attention assumes 0)", spec.ContextRight)
	}
	if spec.NumMelBins != Gemma4AudioMelBins {
		return nil, fmt.Errorf("gemma4 audio: tower expects %d mel bins but the feature extractor produces %d", spec.NumMelBins, Gemma4AudioMelBins)
	}
	if spec.NumLayers <= 0 || spec.ChunkSize <= 0 || spec.ContextLeft <= 1 || spec.LogitCap <= 0 ||
		spec.LLMHiddenDim <= 0 || spec.OutputDim <= 0 || spec.ConvKernelSize <= 0 {
		return nil, fmt.Errorf("gemma4 audio: incomplete spec %+v", *spec)
	}
	if nPos := (spec.ChunkSize+spec.ContextLeft-1)/2 + 1; spec.ContextLeft-1 > nPos {
		return nil, fmt.Errorf("gemma4 audio: attention window (%d) wider than the %d relative positions the tower provides", spec.ContextLeft-1, nPos)
	}

	a := &Gemma4AudioEncoder{drv: drv, eng: eng, stream: stream, spec: *spec}
	if a.spec.RMSNormEps == 0 {
		a.spec.RMSNormEps = 1e-6
	}
	hidden := spec.HiddenDim
	headDim := hidden / spec.NumHeads

	var firstErr error
	fail := func(err error) {
		if firstErr == nil {
			firstErr = err
		}
	}
	upHost := func(data []float32) backend.DevicePtr {
		p, err := backend.AllocSlice(drv, data)
		if err != nil {
			fail(err)
			return nil
		}
		a.owned = append(a.owned, p)
		return p
	}
	up := func(name string) backend.DevicePtr {
		f, err := provider.GetTensorFloat32(name)
		if err != nil || len(f) == 0 {
			fail(fmt.Errorf("gemma4 audio: tensor %s: %v", name, err))
			return nil
		}
		return upHost(f)
	}
	scalar := func(name string) (float32, bool) {
		if !provider.HasTensor(name) {
			return 0, false
		}
		f, err := provider.GetTensorFloat32(name)
		if err != nil || len(f) != 1 {
			return 0, false
		}
		return f[0], true
	}
	finite := func(v float32) bool { return !math.IsInf(float64(v), 0) && !math.IsNaN(float64(v)) }
	// The layer projections are ClassMatMul tensors of the weight-format rule (core/weightFormat.go): the BF16 of the mmproj goes to the device as fp16
	// and prog.Builder.MatMul multiplies it in that format. lconv1d.linear_start is sliced by byte offset (Offset) and stays float32; so do the
	// subsampling convolutions, norms, the input projection and the clip bounds.
	g := &gpuer.Gpuer{Driver: drv, Engine: eng}
	upMM := func(name string) backend.DevicePtr {
		w, err := core.UploadMatMulWeight(g, provider, name)
		if err != nil {
			fail(fmt.Errorf("gemma4 audio: tensor %s: %v", name, err))
			return nil
		}
		if w == nil {
			return up(name) // a provider without raw access (synthetic test provider): float32
		}
		inner, _ := core.UnwrapWeight(w)
		a.owned = append(a.owned, inner)
		return w
	}
	lin := func(prefix string, matmul bool) gemma4ALinear {
		l := gemma4ALinear{}
		if matmul {
			l.w = upMM(prefix + ".linear.weight")
		} else {
			l.w = up(prefix + ".linear.weight")
		}
		if !spec.UseClippedLinears {
			return l
		}
		var ok1, ok2, ok3, ok4 bool
		l.clip.inMin, ok1 = scalar(prefix + ".input_min")
		l.clip.inMax, ok2 = scalar(prefix + ".input_max")
		l.clip.outMin, ok3 = scalar(prefix + ".output_min")
		l.clip.outMax, ok4 = scalar(prefix + ".output_max")
		l.clip.inOn = ok1 && ok2 && finite(l.clip.inMin) && finite(l.clip.inMax)
		l.clip.outOn = ok3 && ok4 && finite(l.clip.outMin) && finite(l.clip.outMax)
		return l
	}

	const sub = "model.audio_tower.subsample_conv_projection."
	a.conv0W = up(sub + "layer0.conv.weight")
	a.norm0W = up(sub + "layer0.norm.weight")
	a.norm0B = upHost(make([]float32, spec.ConvChannels[0]))
	a.conv1W = up(sub + "layer1.conv.weight")
	a.norm1W = up(sub + "layer1.norm.weight")
	a.norm1B = upHost(make([]float32, spec.ConvChannels[1]))
	a.inProjW = up(sub + "input_proj_linear.weight")

	qScale := math.Pow(float64(headDim), -0.5) / math.Log(2)
	for i := 0; i < spec.NumLayers && firstErr == nil; i++ {
		lp := fmt.Sprintf("model.audio_tower.layers.%d.", i)
		var L gemma4AudioLayer
		for j, ffn := range []*gemma4AFFN{&L.ff1, &L.ff2} {
			fp := lp + fmt.Sprintf("feed_forward%d.", j+1)
			ffn.pre = up(fp + "pre_layer_norm.weight")
			ffn.post = up(fp + "post_layer_norm.weight")
			ffn.l1 = lin(fp+"ffw_layer_1", true)
			ffn.l2 = lin(fp+"ffw_layer_2", true)
		}
		L.normPreAttn = up(lp + "norm_pre_attn.weight")
		L.normPostAttn = up(lp + "norm_post_attn.weight")
		L.normOut = up(lp + "norm_out.weight")
		L.q = lin(lp+"self_attn.q_proj", true)
		L.k = lin(lp+"self_attn.k_proj", true)
		L.v = lin(lp+"self_attn.v_proj", true)
		L.post = lin(lp+"self_attn.post", true)
		L.relK = up(lp + "self_attn.relative_k_proj.weight")
		pd, err := provider.GetTensorFloat32(lp + "self_attn.per_dim_scale")
		if err != nil || len(pd) != headDim {
			fail(fmt.Errorf("gemma4 audio: per_dim_scale layer %d: %v (len %d, want %d)", i, err, len(pd), headDim))
		} else {
			// Weight-derived constant (softplus of a parameter vector) folded
			// once at load time into the query scale table.
			L.perDim = make([]float32, len(pd))
			for d, v := range pd {
				L.perDim[d] = float32(qScale * math.Log1p(math.Exp(float64(v))))
			}
		}
		L.lcPre = up(lp + "lconv1d.pre_layer_norm.weight")
		L.lcNorm = up(lp + "lconv1d.conv_norm.weight")
		L.lcStart = lin(lp+"lconv1d.linear_start", false)
		L.lcEnd = lin(lp+"lconv1d.linear_end", true)
		L.lcConvW = up(lp + "lconv1d.depthwise_conv1d.weight")
		a.layers = append(a.layers, L)
	}
	a.outProjW = up("model.audio_tower.output_proj.weight")
	a.outProjB = up("model.audio_tower.output_proj.bias")
	a.embedProjW = up("model.embed_audio.embedding_projection.weight")
	ones := make([]float32, spec.OutputDim)
	for i := range ones {
		ones[i] = 1
	}
	a.onesOut = upHost(ones)

	// Constant front-end tables, built on the device by the platform table ops (no host float64 math): the sinusoidal relative
	// positional encoding (rows = position values context_size//2 ... 0, [sin... | cos...]), the periodic Hann window folded into the real-DFT
	// basis, and the HTK mel filter bank [mels x bins].
	if firstErr == nil {
		if err := a.buildTables(hidden); err != nil {
			fail(err)
		}
	}
	if firstErr != nil {
		a.Close()
		return nil, firstErr
	}
	return a, nil
}

// Close frees all device buffers.
func (a *Gemma4AudioEncoder) Close() {
	if a == nil {
		return
	}
	a.progs.Release()
	a.projProgs.Release()
	a.melProgs.Release()
	for _, p := range a.owned {
		if p != nil {
			_ = a.drv.Free(p)
		}
	}
	a.owned = nil
}

// LLMHiddenDim is the width of one projected soft token (the text model's
// hidden size).
func (a *Gemma4AudioEncoder) LLMHiddenDim() int { return a.spec.LLMHiddenDim }

// numRelPositions is the number of distinct relative positions the sinusoidal
// table covers.
func (a *Gemma4AudioEncoder) numRelPositions() int {
	return (a.spec.ChunkSize+a.spec.ContextLeft-1)/2 + 1
}

// NumSoftTokens returns how many <|audio|> placeholders a clip of numSamples
// samples at sampleRate needs (mirrors the HF processor's replace_audio_token:
// the sum of the twice stride-2 subsampled valid-frame mask; the feature
// extractor truncates at 30 s).
func (a *Gemma4AudioEncoder) NumSoftTokens(numSamples, sampleRate int) int {
	return gemma4AudioRows(numSamples, sampleRate)
}

// gemma4AudioRows is NumSoftTokens, which does not depend on the weights.
func gemma4AudioRows(numSamples, sampleRate int) int {
	if sampleRate > 0 && sampleRate != gemma4AudioSampleRate {
		numSamples = int(float64(numSamples) / (float64(sampleRate) / float64(gemma4AudioSampleRate)))
	}
	return gemma4AudioSoftTokens(gemma4AudioNumFrames(numSamples))
}

// gemma4AudioRun records the ops of the audio tower into a program (prog.Plan): the same readable helper methods as before, but
// they append to the op list instead of dispatching. The whole tower of one clip length is ONE compiled program.
type gemma4AudioRun struct {
	a *Gemma4AudioEncoder
	p *prog.Plan
}

func (r *gemma4AudioRun) matmul(in, w, out backend.DevicePtr, m, n, k int) {
	r.p.MatMul(in, w, out, m, n, k, false, true)
}

func (r *gemma4AudioRun) clamp(in, out backend.DevicePtr, n int, lo, hi float32) {
	r.p.Clamp(in, out, n, lo, hi)
}

func (r *gemma4AudioRun) rms(in, w, out backend.DevicePtr, rows, dim int) {
	r.p.RMSNorm(in, w, out, rows, dim, r.a.spec.RMSNormEps)
}

// linear applies a Gemma4ClippableLinear: clamp(in) -> W -> clamp(out). cs is a
// scratch buffer of at least m*k floats for the clamped input.
func (r *gemma4AudioRun) linear(in backend.DevicePtr, l gemma4ALinear, out, cs backend.DevicePtr, m, n, k int) {
	src := in
	if l.clip.inOn {
		r.clamp(in, cs, m*k, l.clip.inMin, l.clip.inMax)
		src = cs
	}
	r.matmul(src, l.w, out, m, n, k)
	if l.clip.outOn {
		r.clamp(out, out, m*n, l.clip.outMin, l.clip.outMax)
	}
}

func (r *gemma4AudioRun) copy(dst, src backend.DevicePtr, n int) {
	r.p.Copy(src, dst, int64(n)*4)
}

func (r *gemma4AudioRun) add(x, y, out backend.DevicePtr, n int) {
	r.p.Add(x, y, out, n)
}

func (r *gemma4AudioRun) scale(buf backend.DevicePtr, n int, f float32) {
	r.p.Scale(buf, buf, n, f)
}

func (r *gemma4AudioRun) gemm(transB bool, m, n, k int, a backend.DevicePtr, lda int, b backend.DevicePtr, ldb int, c backend.DevicePtr, ldc int) {
	r.p.Call("Gemm", false, transB, m, n, k, float32(1), a, lda, b, ldb, float32(0), c, ldc, r.p.Stream())
}

type g4aKey struct{ nf int }

type g4aAux struct{ frames, out backend.DevicePtr }

// EncodeRaw runs the conformer on pcm (mono float32) and returns the tower
// output before the projection into the text space: a device buffer
// [numTokens, OutputDim] f32. The caller hands it to Project (which frees it).
// The mel front end, the subsampling convolutions and the conformer stack are one compiled program per clip length (valid mel
// frames); the framed PCM is its only per-call input.
func (a *Gemma4AudioEncoder) EncodeRaw(pcm []float32, sampleRate int) (backend.DevicePtr, int, error) {
	pcm, err := a.prepare(pcm, sampleRate)
	if err != nil {
		return nil, 0, err
	}
	nf := gemma4AudioNumFrames(len(pcm))
	if nf == 0 {
		return nil, 0, fmt.Errorf("gemma4 audio: clip too short (%d samples)", len(pcm))
	}
	S := gemma4AudioSoftTokens(nf)
	if h2 := (((nf+2-3)/2 + 1) + 2 - 3) / 2; h2+1 != S {
		return nil, 0, fmt.Errorf("gemma4 audio: internal token count mismatch %d != %d", h2+1, S)
	}

	a.mu.Lock()
	defer a.mu.Unlock()
	if a.progs == nil {
		a.progs = prog.NewCache[g4aKey](4)
	}
	c, err := a.progs.GetOr(g4aKey{nf}, func() (*prog.Compiled, error) { return a.buildEncode(nf) })
	if err != nil {
		return nil, 0, fmt.Errorf("gemma4 audio: tower program: %w", err)
	}
	aux := c.Aux.(*g4aAux)
	if err := a.drv.MemcpyH2D(c.Ptr(aux.frames), core.Float32ToBytes(gemma4AudioFrames(pcm, nf))); err != nil {
		return nil, 0, fmt.Errorf("gemma4 audio: upload frames: %w", err)
	}
	if err := c.Run(); err != nil {
		return nil, 0, fmt.Errorf("gemma4 audio: tower: %w", err)
	}
	outBytes := int64(S*a.spec.OutputDim) * 4
	dOut, err := a.drv.Alloc(outBytes)
	if err != nil {
		return nil, 0, err
	}
	if err := a.drv.MemcpyD2D(dOut, 0, c.Ptr(aux.out), 0, outBytes); err != nil {
		_ = a.drv.Free(dOut)
		return nil, 0, err
	}
	return dOut, S, nil
}

func (a *Gemma4AudioEncoder) buildEncode(nf int) (*prog.Compiled, error) {
	c := a.spec
	H := c.HiddenDim
	headDim := c.HeadDim
	if headDim == 0 {
		headDim = H / c.NumHeads
	}
	S := gemma4AudioSoftTokens(nf)
	nPos := a.numRelPositions()
	// Internal row count: the shift-GEMM needs ldc = Sp+1 >= nPos columns.
	Sp := max(S, 16, nPos)
	band := c.ContextLeft - 1 // allowed distances 0..band-1
	ch0, ch1 := c.ConvChannels[0], c.ConvChannels[1]

	p := prog.NewPlan(a.eng, backend.DriverContext{Driver: a.drv, Stream: a.stream})
	r := &gemma4AudioRun{a: a, p: p}
	aux := &g4aAux{frames: p.Input(int64(nf*gemma4AudioFrameLen) * 4), out: p.Input(int64(S*c.OutputDim) * 4)}
	scratch := func(n int) backend.DevicePtr { return p.Scratch(int64(n) * 4) }
	hostConst := func(vals []float32) (backend.DevicePtr, error) {
		d, err := backend.AllocSlice(a.drv, vals)
		if err != nil {
			return nil, err
		}
		p.Own(d)
		return d, nil
	}

	// Constant per-clip tables (host layout only). Mask holds -1e9/softcap
	// because the softcap multiplier is folded into the softmax scale.
	mask := make([]float32, Sp*Sp)
	for i := 0; i < Sp; i++ {
		for j := 0; j < Sp; j++ {
			if d := i - j; d < 0 || d >= band {
				mask[i*Sp+j] = -1e9 / c.LogitCap
			}
		}
	}
	dMask, err := hostConst(mask)
	if err != nil {
		return nil, err
	}
	dFeat := a.recMel(p, aux.frames, nf)

	// ---- subsampling conv stack (NCHW: H = time, W = mel)
	T := nf
	w1 := (Gemma4AudioMelBins+2-3)/2 + 1
	h1 := (T+2-3)/2 + 1
	h2 := (h1+2-3)/2 + 1
	w2 := (w1+2-3)/2 + 1
	dC0, dC0T := scratch(ch0*h1*w1), scratch(ch0*h1*w1)
	dC1, dC1T := scratch(ch1*h2*w2), scratch(ch1*h2*w2)
	eps := a.spec.RMSNormEps
	p.Conv2D(a.conv0W, nil, dFeat, dC0, 1, ch0, T, Gemma4AudioMelBins, 3, 3, 2, 2, 1, 1)
	p.Transpose(dC0, dC0T, []int{ch0, h1 * w1}, []int{1, 0})
	p.LayerNorm(a.norm0W, a.norm0B, dC0T, dC0T, h1*w1, ch0, eps)
	p.ReLU(dC0T, dC0T, h1*w1*ch0)
	p.Transpose(dC0T, dC0, []int{h1 * w1, ch0}, []int{1, 0})
	p.Conv2D(a.conv1W, nil, dC0, dC1, ch0, ch1, h1, w1, 3, 3, 2, 2, 1, 1)
	p.Transpose(dC1, dC1T, []int{ch1, h2 * w2}, []int{1, 0})
	p.LayerNorm(a.norm1W, a.norm1B, dC1T, dC1T, h2*w2, ch1, eps)
	p.ReLU(dC1T, dC1T, h2*w2*ch1)

	// ---- conformer scratch
	h := scratch(Sp * H)
	tA := scratch(Sp * H)
	tB := scratch(Sp * H)
	tR := scratch(Sp * H)
	mid := scratch(Sp * c.IntermediateSize)
	cs := scratch(Sp * max(c.IntermediateSize, H))
	qb := scratch(Sp * H)
	kb := scratch(Sp * H)
	vb := scratch(Sp * H)
	ctxb := scratch(Sp * H)
	g2 := scratch(Sp * H)
	tT := scratch(Sp * H)
	tT2 := scratch(Sp * H)
	rel := scratch(nPos * H)
	zStride := Sp*(Sp+1) + 16
	zAll := scratch(c.NumHeads * zStride)
	scores := scratch(Sp * Sp)
	probs := scratch(Sp * Sp)

	// h starts at zero (the padded rows stay zero) and so do the shift-GEMM buffers (only their strided cells are ever written)
	zeroH, err := hostConst(make([]float32, Sp*H))
	if err != nil {
		return nil, err
	}
	zeroZ, err := hostConst(make([]float32, c.NumHeads*zStride))
	if err != nil {
		return nil, err
	}
	p.Copy(zeroH, h, int64(Sp*H)*4)
	p.Copy(zeroZ, zAll, int64(c.NumHeads*zStride)*4)
	r.matmul(dC1T, a.inProjW, h, S, H, w2*ch1)

	gc := c.GradClip
	kScale := float32(math.Log(1+math.E) / math.Log(2))
	for li := range a.layers {
		L := &a.layers[li]
		tile := make([]float32, Sp*H)
		for row := 0; row < Sp; row++ {
			for hh := 0; hh < c.NumHeads; hh++ {
				copy(tile[row*H+hh*headDim:row*H+(hh+1)*headDim], L.perDim)
			}
		}
		dTile, err := hostConst(tile)
		if err != nil {
			return nil, err
		}

		ffn := func(f *gemma4AFFN) {
			r.copy(tR, h, Sp*H)
			r.clamp(h, tA, Sp*H, -gc, gc)
			r.rms(tA, f.pre, tA, Sp, H)
			r.linear(tA, f.l1, mid, cs, Sp, c.IntermediateSize, H)
			p.SiLU(mid, mid, Sp*c.IntermediateSize)
			r.linear(mid, f.l2, tB, cs, Sp, H, c.IntermediateSize)
			r.clamp(tB, tB, Sp*H, -gc, gc)
			r.rms(tB, f.post, tB, Sp, H)
			r.scale(tB, Sp*H, c.ResidualWeight)
			r.add(tB, tR, h, Sp*H)
		}

		ffn(&L.ff1)

		// ---- chunked local relative attention (dense causal band form)
		r.copy(tR, h, Sp*H)
		r.clamp(h, tA, Sp*H, -gc, gc)
		r.rms(tA, L.normPreAttn, tA, Sp, H)
		r.linear(tA, L.q, qb, cs, Sp, H, H)
		r.linear(tA, L.k, kb, cs, Sp, H, H)
		r.linear(tA, L.v, vb, cs, Sp, H, H)
		p.Mul(qb, dTile, qb, Sp*H)
		r.scale(kb, Sp*H, kScale)
		// R = posenc @ relative_k_proj^T : [nPos, H], row p holds position value nPos-1-p
		r.matmul(a.posenc, L.relK, rel, nPos, H, H)
		for hh := 0; hh < c.NumHeads; hh++ {
			off := int64(hh*headDim) * 4
			z := zAll.Offset(int64(hh*zStride)*4, int64(zStride)*4)
			qh := qb.Offset(off, int64(Sp*H)*4-off)
			kh := kb.Offset(off, int64(Sp*H)*4-off)
			vh := vb.Offset(off, int64(Sp*H)*4-off)
			rh := rel.Offset(off, int64(nPos*H)*4-off)
			co := ctxb.Offset(off, int64(Sp*H)*4-off)
			// Z[i,p] = q_i . R[p], row stride Sp+1, all other cells stay zero
			r.gemm(true, Sp, nPos, headDim, qh, H, rh, H, z, Sp+1)
			// scores = Q K^T
			r.gemm(true, Sp, Sp, headDim, qh, H, kh, H, scores, Sp)
			// + bd, where bd[i,j] = Zflat[i*Sp + j + nPos-1] (HF _rel_shift as a flat shift)
			bd := z.Offset(int64(nPos-1)*4, int64(Sp*Sp)*4)
			p.Add(scores, bd, scores, Sp*Sp)
			// softcap*tanh(x/softcap); the *softcap factor is the softmax scale
			r.scale(scores, Sp*Sp, 1/c.LogitCap)
			p.Call("SoftCap", scores, scores, float32(1.0), Sp*Sp) // tanh
			p.Add(scores, dMask, scores, Sp*Sp)
			p.Softmax(scores, probs, Sp, Sp, c.LogitCap)
			r.gemm(false, Sp, headDim, Sp, probs, Sp, vh, H, co, H)
		}
		r.linear(ctxb, L.post, tB, cs, Sp, H, H)
		r.clamp(tB, tB, Sp*H, -gc, gc)
		r.rms(tB, L.normPostAttn, tB, Sp, H)
		r.add(tB, tR, h, Sp*H)

		// ---- light conv module
		r.copy(tR, h, Sp*H)
		r.rms(h, L.lcPre, tA, Sp, H)
		src := tA
		if L.lcStart.clip.inOn {
			r.clamp(tA, cs, Sp*H, L.lcStart.clip.inMin, L.lcStart.clip.inMax)
			src = cs
		}
		// linear_start is [2H,H]; first half = value, second half = gate (GLU)
		wB := L.lcStart.w.Offset(int64(H*H)*4, int64(H*H)*4)
		r.matmul(src, L.lcStart.w, tB, Sp, H, H)
		r.matmul(src, wB, g2, Sp, H, H)
		if L.lcStart.clip.outOn {
			r.clamp(tB, tB, Sp*H, L.lcStart.clip.outMin, L.lcStart.clip.outMax)
			r.clamp(g2, g2, Sp*H, L.lcStart.clip.outMin, L.lcStart.clip.outMax)
		}
		p.Sigmoid(g2, g2, Sp*H)
		p.Mul(tB, g2, tB, Sp*H)
		// causal depthwise conv over time via [H,Sp] layout, left pad k-1
		p.Transpose(tB, tT, []int{Sp, H}, []int{1, 0})
		p.DepthwiseConv2D(L.lcConvW, nil, tT, tT2, H, 1, Sp, 1, c.ConvKernelSize, 1, 1, 0, c.ConvKernelSize-1, 1, Sp)
		p.Transpose(tT2, tA, []int{H, Sp}, []int{1, 0})
		r.clamp(tA, tA, Sp*H, -gc, gc)
		r.rms(tA, L.lcNorm, tA, Sp, H)
		p.SiLU(tA, tA, Sp*H)
		r.linear(tA, L.lcEnd, tB, cs, Sp, H, H)
		r.add(tB, tR, h, Sp*H)

		ffn(&L.ff2)
		r.clamp(h, h, Sp*H, -gc, gc)
		r.rms(h, L.normOut, h, Sp, H)
	}

	// ---- output_proj (+bias)
	O := c.OutputDim
	r.matmul(h, a.outProjW, aux.out, S, O, H)
	p.BiasAdd(aux.out, a.outProjB, aux.out, S, O)

	compiled, err := p.Build()
	if err != nil {
		return nil, err
	}
	compiled.Aux = aux
	return compiled, nil
}

type g4apKey struct{ n int }

type g4apAux struct{ in, out backend.DevicePtr }

// Project applies embed_audio to the tower output (RMSNorm without scale, then
// the projection into the text model's width) and returns a device buffer
// [numTokens, LLMHiddenDim]. It takes ownership of dRaw and frees it.
func (a *Gemma4AudioEncoder) Project(dRaw backend.DevicePtr, numTokens int) (backend.DevicePtr, error) {
	defer func() { _ = a.drv.Free(dRaw) }()
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.projProgs == nil {
		a.projProgs = prog.NewCache[g4apKey](8)
	}
	c, err := a.projProgs.GetOr(g4apKey{numTokens}, func() (*prog.Compiled, error) {
		p := prog.NewPlan(a.eng, backend.DriverContext{Driver: a.drv, Stream: a.stream})
		aux := &g4apAux{in: p.Input(int64(numTokens*a.spec.OutputDim) * 4), out: p.Input(int64(numTokens*a.spec.LLMHiddenDim) * 4)}
		normed := p.Scratch(int64(numTokens*a.spec.OutputDim) * 4)
		p.RMSNorm(aux.in, a.onesOut, normed, numTokens, a.spec.OutputDim, a.spec.RMSNormEps)
		p.MatMul(normed, a.embedProjW, aux.out, numTokens, a.spec.LLMHiddenDim, a.spec.OutputDim, false, true)
		c, err := p.Build()
		if err != nil {
			return nil, err
		}
		c.Aux = aux
		return c, nil
	})
	if err != nil {
		return nil, fmt.Errorf("gemma4 audio: projection program: %w", err)
	}
	aux := c.Aux.(*g4apAux)
	if err := a.drv.MemcpyD2D(c.Ptr(aux.in), 0, dRaw, 0, int64(numTokens*a.spec.OutputDim)*4); err != nil {
		return nil, err
	}
	if err := c.Run(); err != nil {
		return nil, fmt.Errorf("gemma4 audio: projection: %w", err)
	}
	outBytes := int64(numTokens*a.spec.LLMHiddenDim) * 4
	result, err := a.drv.Alloc(outBytes)
	if err != nil {
		return nil, err
	}
	if err := a.drv.MemcpyD2D(result, 0, c.Ptr(aux.out), 0, outBytes); err != nil {
		_ = a.drv.Free(result)
		return nil, err
	}
	return result, nil
}

// Encode runs the whole audio path on pcm (mono float32 at sampleRate) and
// returns a device buffer [numTokens, LLMHiddenDim] f32 of soft tokens. The
// caller frees it with the driver.
func (a *Gemma4AudioEncoder) Encode(pcm []float32, sampleRate int) (backend.DevicePtr, int, error) {
	dRaw, n, err := a.EncodeRaw(pcm, sampleRate)
	if err != nil {
		return nil, 0, err
	}
	d, err := a.Project(dRaw, n)
	if err != nil {
		return nil, 0, err
	}
	return d, n, nil
}
