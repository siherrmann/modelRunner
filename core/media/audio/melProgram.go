package audio

import (
	"math"
	"runtime"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// The audio front end on the compiled path (plan platform-unification T6d, migration B1): the log-mel pipeline and the resampler
// are recorded once per input shape through backend.Rec, compiled by the platform (HIP graph, CPU replay, Metal indirect command
// buffer) and replayed with one host call. The constant tables (DFT basis, filterbank, ones vectors) are uploaded when a program
// is built, like model weights; per call only the PCM (and the RMS gain scalar) goes in and the mel matrix comes out.

// progBuilder records one program over device buffers it owns.
type progBuilder struct {
	rec *backend.Rec
	drv backend.GPUDriver
	ctx backend.DriverContext
	own []backend.DevicePtr
	ext map[backend.PtrKey]backend.Slot
}

func newProgBuilder(eng backend.MathEngine, ctx backend.DriverContext) *progBuilder {
	return &progBuilder{rec: backend.NewRec(eng, ctx), drv: ctx.Driver, ctx: ctx, ext: map[backend.PtrKey]backend.Slot{}}
}

// buf allocates an uninitialised device buffer of n float32 that lives as long as the program.
func (b *progBuilder) buf(n int) (backend.DevicePtr, error) {
	p, err := b.drv.Alloc(max(int64(n)*4, 4))
	if err != nil {
		return nil, err
	}
	b.own = append(b.own, p)
	return p, nil
}

// up uploads a constant table (program lifetime).
func (b *progBuilder) up(data []float32) (backend.DevicePtr, error) {
	p, err := backend.AllocSlice(b.drv, data)
	if err != nil {
		return nil, err
	}
	b.own = append(b.own, p)
	return p, nil
}

func (b *progBuilder) slot(p backend.DevicePtr) backend.Slot {
	k := backend.KeyOf(p)
	if s, ok := b.ext[k]; ok {
		return s
	}
	s := b.rec.Ext(p)
	b.ext[k] = s
	return s
}

// call records eng.<method>(ctx, args...) with device pointers as slots.
func (b *progBuilder) call(method string, args ...any) {
	conv := make([]any, len(args))
	for i, a := range args {
		if p, ok := a.(backend.DevicePtr); ok && p != nil {
			conv[i] = b.slot(p)
		} else {
			conv[i] = a
		}
	}
	b.rec.Call(method, conv...)
}

// copyD2D records a copy of bytes of float32 data to dstOff bytes into dst. It is a kernel launch (out = in * 1, exact
// for every float), not a driver memcpy: a compiled program replays only kernel dispatches, and Metal's indirect
// command buffers cannot hold a blit.
func (b *progBuilder) copyD2D(dst backend.DevicePtr, dstOff int64, src backend.DevicePtr, bytes int64) {
	b.call("Scale", src, dst.Offset(dstOff, bytes), int(bytes/4), float32(1))
}

// devProg is a compiled program with the buffers it owns.
type devProg struct {
	prog *backend.Program
	drv  backend.GPUDriver
	own  []backend.DevicePtr
}

func (b *progBuilder) build() (*devProg, error) {
	p, err := b.rec.Build(nil)
	if err != nil {
		b.release()
		return nil, err
	}
	return &devProg{prog: p, drv: b.drv, own: b.own}, nil
}

func (b *progBuilder) release() {
	for _, p := range b.own {
		_ = b.drv.Free(p)
	}
	b.own = nil
}

func (d *devProg) close() {
	if d == nil {
		return
	}
	d.prog.Release()
	for _, p := range d.own {
		_ = d.drv.Free(p)
	}
	d.own = nil
}

// melKey identifies a compiled log-mel program: the signal length, its padded
// device length, the first frame's offset and the frame count, whether the RMS
// gain step runs, and the processor settings the program bakes in.
type melKey struct {
	n, total, start, frames  int
	gain                     bool
	preemph                  float32
	normalize                bool
	nMels, nfft, hop, winLen int
}

// melProg is the compiled log-mel pipeline of one melKey.
type melProg struct {
	*devProg
	inPCM, inGain, outMel backend.DevicePtr
}

const melCacheCap = 8

// melProgram returns the compiled pipeline for key, building it on first use (a small LRU: clip lengths vary).
func (ap *AudioProcessor) melProgram(k melKey, numBins, parts int) (*melProg, error) {
	for i, e := range ap.melOrder {
		if e == k {
			ap.melOrder = append(append(ap.melOrder[:i:i], ap.melOrder[i+1:]...), k)
			return ap.melProgs[k], nil
		}
	}
	if len(ap.melOrder) >= melCacheCap {
		old := ap.melOrder[0]
		ap.melProgs[old].close()
		delete(ap.melProgs, old)
		ap.melOrder = ap.melOrder[1:]
	}
	mp, err := ap.buildMelProgram(k, numBins, parts)
	if err != nil {
		return nil, err
	}
	if ap.melProgs == nil {
		ap.melProgs = map[melKey]*melProg{}
	}
	ap.melProgs[k] = mp
	ap.melOrder = append(ap.melOrder, k)
	return mp, nil
}

// buildMelProgram records
//
//	[RMS gain * gainScalar + clamp] -> pre-emphasis -> windowed DFT -> |X|^2 -> mel projection -> log(x + 2^-24) -> [per-feature normalisation]
//
// The windowed DFT needs no STFT kernel: with hop-sized blocks of the signal, frame f spans blocks f..f+parts-1 (from k.start),
// so re/im(f) = sum_j block(f+j) . basis_j^T, one matmul per part against a constant basis (window folded in; the first rows are
// the cosine part, the next rows the sine part) accumulated with adds. The power and the mel projection fuse into one matmul
// with the filterbank duplicated over both halves.
func (ap *AudioProcessor) buildMelProgram(k melKey, numBins, parts int) (*melProg, error) {
	hop := ap.HopLength
	n, total, numFrames := k.n, k.total, k.frames
	bank, err := ap.foldedMelBank(numBins)
	if err != nil {
		return nil, err
	}
	b := newProgBuilder(ap.gpu, ap.gpuCtx)
	fail := func(err error) (*melProg, error) { b.release(); return nil, err }
	dPCM, err := b.buf(total)
	if err != nil {
		return fail(err)
	}
	dGain, err := b.buf(1)
	if err != nil {
		return fail(err)
	}
	cur := dPCM
	if k.gain {
		// pcm * gain: a [total,1] x [1,1] product (the scalar comes from a device buffer, so one program serves every gain)
		dScaled, err := b.buf(total)
		if err != nil {
			return fail(err)
		}
		b.call("MatMulCustom", cur, dGain, dScaled, total, 1, 1, false, false)
		b.call("Clamp", dScaled, dScaled, total, float32(-1), float32(1))
		cur = dScaled
	}
	if ap.Preemphasis != 0 {
		dShift, err := b.up(make([]float32, total))
		if err != nil {
			return fail(err)
		}
		dOut, err := b.buf(total)
		if err != nil {
			return fail(err)
		}
		// shift[i+1] = x[i] for the n signal samples; the zeros past the signal stay zero, as NeMo masks them after
		// pre-emphasis
		if n > 1 {
			b.copyD2D(dShift, 4, cur, int64(n-1)*4)
		}
		b.call("Scale", dShift, dShift, total, -ap.Preemphasis)
		b.call("ElementwiseAdd", cur, dShift, dOut, total)
		cur = dOut
	}

	span := 2 * numBins
	dBasis, err := ap.recordBasis(b, numBins, parts)
	if err != nil {
		return fail(err)
	}
	dRaw, err := b.buf(numFrames * span)
	if err != nil {
		return fail(err)
	}
	dPart, err := b.buf(numFrames * span)
	if err != nil {
		return fail(err)
	}
	for j := 0; j < parts; j++ {
		blocks := cur.Offset(int64(k.start+j*hop)*4, int64(numFrames*hop)*4)
		w := dBasis.Offset(int64(j*span*hop)*4, int64(span*hop)*4)
		if j == 0 {
			b.call("MatMulCustom", blocks, w, dRaw, numFrames, span, hop, false, true)
			continue
		}
		b.call("MatMulCustom", blocks, w, dPart, numFrames, span, hop, false, true)
		b.call("ElementwiseAdd", dRaw, dPart, dRaw, numFrames*span)
	}
	b.call("ElementwiseMul", dRaw, dRaw, dRaw, numFrames*span)

	dBank, err := b.up(bank)
	if err != nil {
		return fail(err)
	}
	dMel, err := b.buf(ap.NMels * numFrames)
	if err != nil {
		return fail(err)
	}
	b.call("MatMulCustom", dBank, dRaw, dMel, ap.NMels, numFrames, span, false, true)
	b.call("LogEpsilon", dMel, dMel, ap.NMels*numFrames, float32(nemoLogZeroGuard))
	out := dMel
	if k.normalize {
		if out, err = ap.recordPerFeatureNorm(b, dMel, numFrames); err != nil {
			return fail(err)
		}
	}
	if err := b.rec.Err(); err != nil {
		return fail(err)
	}
	dp, err := b.build()
	if err != nil {
		return nil, err
	}
	return &melProg{devProg: dp, inPCM: dPCM, inGain: dGain, outMel: out}, nil
}

// recordPerFeatureNorm records NeMo's normalize_batch("per_feature") over the [NMels][frames] matrix dMel:
//
//	y = (x - mean) / (sqrt(sum((x - mean)^2) / (frames - 1)) + 1e-5)
//
// per mel channel. The engine has no per-row broadcast or division, so the means are a matmul with a ones vector, the
// centring adds the outer product -mean x ones, and the per-channel factor 1/(std+1e-5) is exp(-log(std+1e-5)) applied
// with RowScale. With one frame the deviation is zero (NeMo maps the NaN std to 0), so the output is zero as in NeMo.
func (ap *AudioProcessor) recordPerFeatureNorm(b *progBuilder, dMel backend.DevicePtr, numFrames int) (backend.DevicePtr, error) {
	nMels := ap.NMels
	ones := make([]float32, numFrames)
	for i := range ones {
		ones[i] = 1
	}
	guard := make([]float32, nMels)
	for i := range guard {
		guard[i] = nemoStdGuard
	}
	dOnes, err := b.up(ones)
	if err != nil {
		return nil, err
	}
	dGuard, err := b.up(guard)
	if err != nil {
		return nil, err
	}
	dRow, err := b.buf(nMels)
	if err != nil {
		return nil, err
	}
	dOuter, err := b.buf(nMels * numFrames)
	if err != nil {
		return nil, err
	}
	dCentered, err := b.buf(nMels * numFrames)
	if err != nil {
		return nil, err
	}
	dOut, err := b.buf(nMels * numFrames)
	if err != nil {
		return nil, err
	}
	b.call("MatMulCustom", dMel, dOnes, dRow, nMels, 1, numFrames, false, true)
	b.call("Scale", dRow, dRow, nMels, float32(-1/float64(numFrames)))
	b.call("MatMulCustom", dRow, dOnes, dOuter, nMels, numFrames, 1, false, true)
	b.call("ElementwiseAdd", dMel, dOuter, dCentered, nMels*numFrames)
	b.call("ElementwiseMul", dCentered, dCentered, dOuter, nMels*numFrames)
	b.call("MatMulCustom", dOuter, dOnes, dRow, nMels, 1, numFrames, false, true)
	b.call("Scale", dRow, dRow, nMels, float32(1/float64(max(numFrames-1, 1))))
	b.call("Sqrt", dRow, dRow, nMels)
	b.call("ElementwiseAdd", dRow, dGuard, dRow, nMels)
	b.call("LogEpsilon", dRow, dRow, nMels, float32(0))
	b.call("Scale", dRow, dRow, nMels, float32(-1))
	b.call("Exp", dRow, dRow, nMels)
	b.call("RowScale", dCentered, dRow, dOut, nMels, numFrames)
	return dOut, nil
}

// ReleasePrograms frees the compiled front-end programs (call before the device goes away).
func (ap *AudioProcessor) ReleasePrograms() {
	for k, mp := range ap.melProgs {
		mp.close()
		delete(ap.melProgs, k)
	}
	ap.melOrder = nil
	for k, sp := range ap.sumProgs {
		sp.close()
		delete(ap.sumProgs, k)
	}
}

// sumProg is the compiled sum-of-squares reduction of one padded length.
type sumProg struct {
	*devProg
	in, out backend.DevicePtr
}

// sumSquares returns the sum of squares of host (total floats, a multiple of reduceCols), reduced on the device as a two-stage
// matmul with ones vectors; the single scalar is the only value that comes back.
func (ap *AudioProcessor) sumSquares(host []float32) (float32, error) {
	total := len(host)
	sp := ap.sumProgs[total]
	if sp == nil {
		rows := total / reduceCols
		b := newProgBuilder(ap.gpu, ap.gpuCtx)
		fail := func(err error) (float32, error) { b.release(); return 0, err }
		in, err := b.buf(total)
		if err != nil {
			return fail(err)
		}
		onesC := make([]float32, reduceCols)
		for i := range onesC {
			onesC[i] = 1
		}
		onesR := make([]float32, rows)
		for i := range onesR {
			onesR[i] = 1
		}
		dOnesC, err := b.up(onesC)
		if err != nil {
			return fail(err)
		}
		dOnesR, err := b.up(onesR)
		if err != nil {
			return fail(err)
		}
		dSq, err := b.buf(total)
		if err != nil {
			return fail(err)
		}
		dRows, err := b.buf(rows)
		if err != nil {
			return fail(err)
		}
		dSum, err := b.buf(1)
		if err != nil {
			return fail(err)
		}
		b.call("ElementwiseMul", in, in, dSq, total)
		b.call("MatMulCustom", dSq, dOnesC, dRows, rows, 1, reduceCols, false, true)
		b.call("MatMulCustom", dRows, dOnesR, dSum, 1, 1, rows, false, true)
		if err := b.rec.Err(); err != nil {
			return fail(err)
		}
		dp, err := b.build()
		if err != nil {
			return 0, err
		}
		sp = &sumProg{devProg: dp, in: in, out: dSum}
		if ap.sumProgs == nil {
			ap.sumProgs = map[int]*sumProg{}
		}
		ap.sumProgs[total] = sp
	}
	if err := ap.gpuCtx.Driver.MemcpyH2DAsync(sp.in, f32ToBytes(host), ap.gpuCtx.Stream); err != nil {
		return 0, err
	}
	if err := sp.prog.Launch(); err != nil {
		return 0, err
	}
	if err := ap.gpuCtx.Driver.CommitDeferred(ap.gpuCtx.Stream); err != nil {
		return 0, err
	}
	out := make([]float32, 1)
	if err := backend.ReadSlice(ap.gpuCtx.Driver, sp.out, out); err != nil {
		return 0, err
	}
	runtime.KeepAlive(host)
	return out[0], nil
}

func f32ToBytes(v []float32) []byte {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		u := math.Float32bits(x)
		b[4*i], b[4*i+1], b[4*i+2], b[4*i+3] = intconv.Wrap[byte](u), intconv.Wrap[byte](u>>8), intconv.Wrap[byte](u>>16), byte(u>>24)
	}
	return b
}

// recordBasis records the construction of the constant DFT basis on the device, part-major: for part j (samples j*hop ..
// (j+1)*hop-1 of a frame) a row-major [2*bins][hop] matrix whose first bins rows are window[t]*cos(2*pi*k*t/NFFT) and the next
// bins rows the same with sin (the sign of the sine part does not matter for |X|^2). Samples past the window length are zero.
// The window is the only host input; DftBasis (the T6c table op) evaluates the trigonometry.
func (ap *AudioProcessor) recordBasis(b *progBuilder, numBins, parts int) (backend.DevicePtr, error) {
	hop, nfft := ap.HopLength, ap.NFFT
	span := 2 * numBins
	frameLen := parts * hop
	win := make([]float32, frameLen)
	copy(win, ap.Window)
	dWin, err := b.up(win)
	if err != nil {
		return nil, err
	}
	dCos, err := b.buf(numBins * frameLen)
	if err != nil {
		return nil, err
	}
	dSin, err := b.buf(numBins * frameLen)
	if err != nil {
		return nil, err
	}
	b.call("DftBasis", dWin, dCos, dSin, numBins, frameLen, nfft)
	dBasis, err := b.buf(parts * span * hop)
	if err != nil {
		return nil, err
	}
	for j := 0; j < parts; j++ {
		dCosPart, err := b.buf(numBins * hop)
		if err != nil {
			return nil, err
		}
		dSinPart, err := b.buf(numBins * hop)
		if err != nil {
			return nil, err
		}
		b.call("Slice", dCos, dCosPart, numBins, frameLen, j*hop, hop)
		b.call("Slice", dSin, dSinPart, numBins, frameLen, j*hop, hop)
		b.call("Concat", dCosPart, dSinPart, dBasis.Offset(int64(j*span*hop)*4, int64(span*hop)*4), 1, numBins*hop, numBins*hop)
	}
	return dBasis, nil
}
