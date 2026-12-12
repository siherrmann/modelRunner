package embed

import (
	"fmt"
	"time"

	"github.com/siherrmann/gpuer/backend"
)

// The layer sequence of one batch SHAPE is recorded once through backend.Rec (MathEngine ops over buffer slots), compiled by the
// platform into a replayable program (HIP graph / CUDA graph / Metal ICB / CPU replay: backend.Program), cached by shape, and
// replayed for every batch of that shape. All per-batch data (token ids, positions, sequence/tile boundaries) lives in fixed
// device buffers refilled by ONE host->device copy before each replay; nothing but buffer addresses and shape-derived scalars
// is baked in. The embedder launches no kernel by itself.

// egTokGran is the token bucket granularity of the program cache (a multiple of the 16-token attention tile).
const egTokGran = 16

// egShape is the key of the program cache: padded token count, padded sequence count. (The tile count of the attention launch is
// derived from both.)
type egShape struct{ T, S int }

func (s egShape) tiles() int { return s.T/16 + s.S }

// egPad rounds a batch up to its bucket: tokens to a multiple of egTokGran (the padding tokens form one extra dummy sequence, so
// real sequences are unaffected), sequences (+1 for the dummy) to the next power of two >= 8 (empty sequences have length 0 and
// are skipped by the pooling/projection kernels; their attention tiles have count 0).
func egPad(T, S, capS int) egShape {
	tp := (T + egTokGran - 1) / egTokGran * egTokGran
	sp := 8
	for sp < S+1 {
		sp *= 2
	}
	return egShape{T: tp, S: min(sp, capS)}
}

// ---- recording ----------------------------------------------------------------------------------------------------

func (b *gemma2Batch) beginRec() {
	b.rec = backend.NewRec(b.eng, b.ctx)
	b.slots = map[backend.PtrKey]backend.Slot{}
}

// slot registers a device buffer (once per recording) and returns its slot; nil stays nil (optional operand).
func (b *gemma2Batch) slot(p backend.DevicePtr) any {
	if p == nil {
		return nil
	}
	key := backend.KeyOf(p)
	if s, ok := b.slots[key]; ok {
		return s
	}
	s := b.rec.Ext(p)
	b.slots[key] = s
	return s
}

// endRec compiles the recorded program (capture contract: nothing allocates or syncs while it is captured).
func (b *gemma2Batch) endRec() (*backend.Program, error) {
	t0 := time.Now()
	p, err := b.rec.Build(nil)
	b.compileTime += time.Since(t0)
	b.rec, b.slots = nil, nil
	return p, err
}

// runOnce compiles and runs the recording once and waits for it (weight setup).
func (b *gemma2Batch) runOnce() error {
	p, err := b.endRec()
	if err != nil {
		return err
	}
	defer p.Release()
	if err := p.Launch(); err != nil {
		return err
	}
	if err := b.drv.CommitDeferred(b.stream); err != nil {
		return err
	}
	return b.drv.SynchronizeDevice()
}

// cast records the conversion of n fp32 values (device) into the activation dtype (device), multiplied by scale.
func (b *gemma2Batch) cast(in, out backend.DevicePtr, n int64, scale float32) {
	b.rec.Call("CastToAct", b.slot(in), b.slot(out), int(n), scale)
}

// gemm records C = A . W^T (vendor library or the platform kernel, per platform).
func (b *gemma2Batch) gemm(a, w, out backend.DevicePtr, m, n, k int, out32 bool) {
	b.rec.Call("GemmAct", b.slot(a), b.slot(w), b.slot(out), m, n, k, out32)
}

// copyF32 records a device copy of n float32 values. It is a kernel launch (out = in * 1, exact for every float), not a
// driver memcpy: a compiled program replays only kernel dispatches, and Metal's indirect command buffers cannot hold a
// blit.
func (b *gemma2Batch) copyF32(dst, src backend.DevicePtr, n int64) {
	b.rec.Call("Scale", b.slot(src), b.slot(dst), int(n), float32(1))
}

// normH records RMSNorm of fp32 rows into activation-dtype rows.
func (b *gemma2Batch) normH(in, gamma, out backend.DevicePtr, rows, dim int, eps float32) {
	b.rec.Call("RMSNormToAct", b.slot(in), b.slot(gamma), b.slot(out), rows, dim, eps)
}

// normAdd records resid = (resid + RMSNorm(in)*gamma) * outScale (+ optional activation-dtype copy).
func (b *gemma2Batch) normAdd(in, gamma, resid, out backend.DevicePtr, rows, dim int, eps, outScale float32) {
	b.rec.Call("RMSNormAddToAct", b.slot(in), b.slot(gamma), b.slot(resid), b.slot(out), rows, dim, eps, outScale)
}

// compileTimeNote documents what Stats.Compile measures.
var _ = fmt.Sprintf
