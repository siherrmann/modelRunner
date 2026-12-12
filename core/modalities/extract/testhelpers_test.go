package extract

// Test scaffolding: the Torch / unit tests drive single ops of the batch runtime with host-sized buffers. Production code
// never does: it records whole stages (batch.go). These helpers run a recording once (batchRT.once) and copy the result into a real
// buffer so a test can read it.

import (
	"sync"

	"github.com/siherrmann/gpuer/backend"
)

var (
	testMu      sync.Mutex
	testPending = map[*batchRT][]backend.DevicePtr{}
	testLayouts = map[*batchRT][]*backend.PackedLayout{}
)

// upload32 copies an index array to a fresh buffer that release() frees.
func (rt *batchRT) upload32(v []int32) (backend.DevicePtr, error) {
	if len(v) == 0 {
		v = []int32{0}
	}
	p, err := backend.AllocSlice(rt.drv, v)
	if err != nil {
		return nil, err
	}
	testMu.Lock()
	testPending[rt] = append(testPending[rt], p)
	testMu.Unlock()
	return p, nil
}

func (rt *batchRT) temp(n int64) (backend.DevicePtr, error) {
	p, err := rt.drv.Alloc(n)
	if err != nil {
		return nil, err
	}
	testMu.Lock()
	testPending[rt] = append(testPending[rt], p)
	testMu.Unlock()
	return p, nil
}

// layout uploads the exact (unpadded) packed layout of the sequences.
func (rt *batchRT) layout(seqLens []int) (*backend.PackedLayout, error) {
	l, err := backend.NewPackedLayout(rt.drv, seqLens)
	if err != nil {
		return nil, err
	}
	testMu.Lock()
	testLayouts[rt] = append(testLayouts[rt], l)
	testMu.Unlock()
	return l, nil
}

func (rt *batchRT) release() {
	testMu.Lock()
	defer testMu.Unlock()
	for _, p := range testPending[rt] {
		rt.drv.Free(p)
	}
	delete(testPending, rt)
	for _, l := range testLayouts[rt] {
		l.Free(rt.drv)
	}
	delete(testLayouts, rt)
}

func (rt *batchRT) gemmAct(a, w, bias, c backend.DevicePtr, m, k, n int, act backend.ActKind) error {
	return rt.once(func(b *bp) error {
		b.gemmAct(a, w, bias, c, m, k, n, act)
		return nil
	})
}

func (rt *batchRT) gemm(a, w, c backend.DevicePtr, m, k, n int) error {
	return rt.gemmAct(a, w, nil, c, m, k, n, backend.ACT_NONE)
}

// mlp runs the block and returns its output in a fresh buffer.
func (rt *batchRT) mlp(p gpuMLP, x backend.DevicePtr, rows int) (backend.DevicePtr, error) {
	out, err := rt.temp(int64(rows*p.OutDim) * 4)
	if err != nil {
		return nil, err
	}
	return out, rt.once(func(b *bp) error {
		b.Copy(b.mlp(p, x, rows), out, int64(rows*p.OutDim)*4)
		return nil
	})
}

// lstm runs the bidirectional LSTM over words [W, In] and returns [W, 2H] in a fresh buffer.
func (rt *batchRT) lstm(f *batchLSTM, words backend.DevicePtr, W, nSeq int, dWordStart, dWordLen backend.DevicePtr) (backend.DevicePtr, error) {
	out, err := rt.temp(int64(W*2*f.H) * 4)
	if err != nil {
		return nil, err
	}
	return out, rt.once(func(b *bp) error {
		b.Copy(b.lstm(f, words, W, nSeq, dWordStart, dWordLen), out, int64(W*2*f.H)*4)
		return nil
	})
}

// spanNMS decodes sigmoid span scores [totalWords, MW, L] (sequence k covers the words wordOff[k]..wordOff[k+1]-1) with SpanNMS.
func (rt *batchRT) spanNMS(scores, dWS, dWL backend.DevicePtr, wordOff []int, MW, L int, labels []string, threshold float32) ([][]EntitySpan, error) {
	B, W := len(wordOff)-1, wordOff[len(wordOff)-1]
	dSel, err := rt.temp(int64(W) * 2 * 4)
	if err != nil {
		return nil, err
	}
	dScore, err := rt.temp(int64(W) * 4)
	if err != nil {
		return nil, err
	}
	if err := rt.once(func(b *bp) error {
		work := b.Scratch(int64(W*MW) * 2 * 4)
		b.Call("SpanNMS", scores, dWS, dWL, work, dSel, dScore, B, W, MW, L, threshold)
		return nil
	}); err != nil {
		return nil, err
	}
	sel := make([]int32, 2*W)
	if err := backend.ReadSlice(rt.drv, dSel, sel); err != nil {
		return nil, err
	}
	sc, err := downloadFloat32(rt.drv, dScore, W)
	if err != nil {
		return nil, err
	}
	out := make([][]EntitySpan, B)
	for k := 0; k < B; k++ {
		for w := 0; w < wordOff[k+1]-wordOff[k]; w++ {
			if c := sel[2*(wordOff[k]+w)]; c >= 0 {
				out[k] = append(out[k], EntitySpan{Start: w, End: w + int(sel[2*(wordOff[k]+w)+1]), Label: labels[c], Score: sc[wordOff[k]+w]})
			}
		}
	}
	return out, nil
}

// encoderHiddenForTest runs the encoder over ONE unpadded batch (exact layout) and returns the hidden states [T, hidden].
func encoderHiddenForTest(rt *batchRT, enc packedEncoder, ids []int32, seqLens []int) ([]float32, error) {
	T := len(ids)
	dIds, err := rt.upload32(ids)
	if err != nil {
		return nil, err
	}
	lay, err := rt.layout(seqLens)
	if err != nil {
		return nil, err
	}
	out, err := rt.temp(int64(T*enc.hidden()) * 4)
	if err != nil {
		return nil, err
	}
	if err := rt.once(func(b *bp) error {
		b.Copy(enc.record(b, dIds, T, lay), out, int64(T*enc.hidden())*4)
		return nil
	}); err != nil {
		return nil, err
	}
	return downloadFloat32(rt.drv, out, T*enc.hidden())
}
