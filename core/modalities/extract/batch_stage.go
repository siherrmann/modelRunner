package extract

// Recording helpers (MLP, gather, LSTM, DeBERTa encoder), shape buckets and the stage runners of the batch path; see batch.go for
// the design.

import (
	"fmt"
	"math"
	"math/bits"
	"runtime"
	"sync"
	"time"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/graph/prog"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/modalities/encoder"
)

// linear records c = a w^T + bias.
func (b *bp) linear(a, w, bias, c backend.DevicePtr, m, k, n int) {
	b.gemmAct(a, w, bias, c, m, k, n, backend.ACT_NONE)
}

// gemm records c[m,n] = a[m,k] . w[n,k]^T.
func (b *bp) gemm(a, w, c backend.DevicePtr, m, k, n int) {
	b.gemmAct(a, w, nil, c, m, k, n, backend.ACT_NONE)
}

// mlp records a Linear-ReLU-Linear block over the rows of x; the result is a scratch buffer.
func (b *bp) mlp(p gpuMLP, x backend.DevicePtr, rows int) backend.DevicePtr {
	h := b.f32(rows * p.MidDim)
	b.gemmAct(x, p.dW1, p.dB1, h, rows, p.InDim, p.MidDim, backend.ACT_RELU)
	out := b.f32(rows * p.OutDim)
	b.gemmAct(h, p.dW2, p.dB2, out, rows, p.MidDim, p.OutDim, backend.ACT_NONE)
	return out
}

// gather records out[i,:] = table[idx[i],:] for the n int32 indices idx (a device array).
func (b *bp) gather(table, idx backend.DevicePtr, n, dim int) backend.DevicePtr {
	out := b.f32(n * dim)
	b.Call("BatchEmbeddingLookup", table, out, idx, n, dim, backend.QUANT_FP_32, float32(1.0))
	return out
}

// batchLSTM holds one bidirectional LSTM in the layout of BiLSTMPacked.
type batchLSTM struct {
	hhT  backend.DevicePtr    // [2][H, 4H]: W_hh^T of the forward and the backward direction
	bias [2]backend.DevicePtr // b_ih + b_hh
	wih  [2]backend.DevicePtr // borrowed from gpuLSTMWeights
	H    int
	In   int
}

func (rt *batchRT) newBatchLSTM(fwd, bwd gpuLSTMWeights) (*batchLSTM, error) {
	f := &batchLSTM{H: fwd.HiddenDim, In: fwd.InputDim}
	H := fwd.HiddenDim
	H4 := 4 * H
	hhT, err := rt.alloc(int64(2*H4*H) * 4)
	if err != nil {
		return nil, err
	}
	f.hhT = hhT
	for d := 0; d < 2; d++ {
		if f.bias[d], err = rt.alloc(int64(H4) * 4); err != nil {
			return nil, err
		}
	}
	err = rt.once(func(b *bp) error {
		for d, w := range []gpuLSTMWeights{fwd, bwd} {
			b.Transpose(w.dWeightHH, hhT.Offset(int64(d*H4*H)*4, int64(H4*H)*4), []int{1, H4, w.HiddenDim, 1}, []int{0, 2, 1, 3})
			b.Add(w.dBiasIH, w.dBiasHH, f.bias[d], H4)
			f.wih[d] = w.dWeightIH
		}
		return nil
	})
	return f, err
}

func (f *batchLSTM) close(drv backend.GPUDriver) {
	_ = drv.Free(f.hhT)
	for d := 0; d < 2; d++ {
		_ = drv.Free(f.bias[d])
	}
}

// lstm records words [W, In] -> [W, 2H] (forward | backward) for the sequences given by the device arrays wordStart / wordLen.
func (b *bp) lstm(f *batchLSTM, words backend.DevicePtr, W, nSeq int, wordStart, wordLen backend.DevicePtr) backend.DevicePtr {
	H := f.H
	out := b.f32(W * 2 * H)
	gx := b.f32(2 * W * 4 * H)
	for d := 0; d < 2; d++ {
		b.linear(words, f.wih[d], f.bias[d], gx.Offset(int64(d*W*4*H)*4, int64(W*4*H)*4), W, f.In, 4*H)
	}
	b.Call("BiLSTMPacked", gx, f.hhT, out, wordStart, wordLen, nSeq, W, H, 2)
	return out
}

// packedEncoder records the encoder over a packed batch of T tokens: ids is the device int32 array of the T token ids, lay the
// padded layout (T tokens). The result [T, hidden] is a scratch buffer valid until the end of the program.
type packedEncoder interface {
	record(b *bp, ids backend.DevicePtr, T int, lay *backend.PackedLayout) backend.DevicePtr
	hidden() int
	close()
}

// batchEnc: packed padding-free DeBERTa forward over a read-only view of the loaded encoder.
type batchEnc struct {
	rt         *batchRT
	v          encoder.FastView
	posK, posQ []backend.DevicePtr // per layer [2R, hidden]
}

func (rt *batchRT) newBatchEnc(m *encoder.LoadedModel) (*batchEnc, error) {
	v := m.FastView()
	if !v.Relative || v.PositionBiased || v.HasTokenType {
		return nil, fmt.Errorf("extract: the packed encoder supports DeBERTa-v2/v3 style encoders only")
	}
	e := &batchEnc{rt: rt, v: v}
	rows := 2 * v.RelSize
	for range v.Layers {
		pk, err := rt.alloc(int64(rows*v.Hidden) * 4)
		if err != nil {
			return nil, err
		}
		pq, err := rt.alloc(int64(rows*v.Hidden) * 4)
		if err != nil {
			return nil, err
		}
		e.posK, e.posQ = append(e.posK, pk), append(e.posQ, pq)
	}
	err := rt.once(func(b *bp) error {
		for l, lw := range v.Layers {
			b.linear(v.RelEmb, lw.Wk, lw.Bk, e.posK[l], rows, v.Hidden, v.Hidden)
			b.linear(v.RelEmb, lw.Wq, lw.Bq, e.posQ[l], rows, v.Hidden, v.Hidden)
		}
		return nil
	})
	return e, err
}

func (e *batchEnc) hidden() int { return e.v.Hidden }

func (e *batchEnc) close() {
	for i := range e.posK {
		_ = e.rt.drv.Free(e.posK[i])
		_ = e.rt.drv.Free(e.posQ[i])
	}
	e.posK, e.posQ = nil, nil
}

// record: embedding lookup + LayerNorm, then per layer q/k/v, disentangled attention, output projection, residual, LayerNorm, FFN.
func (e *batchEnc) record(b *bp, ids backend.DevicePtr, T int, lay *backend.PackedLayout) backend.DevicePtr {
	v := e.v
	H := v.Hidden
	x, xn, q, k, vv, ao, tmp := b.f32(T*H), b.f32(T*H), b.f32(T*H), b.f32(T*H), b.f32(T*H), b.f32(T*H), b.f32(T*H)
	inter := b.f32(T * v.Inter)
	b.Call("BatchEmbeddingLookup", v.WordTable, tmp, ids, T, H, backend.QUANT_FP_32, float32(1.0))
	b.LayerNorm(v.EmbNormW, v.EmbNormB, tmp, x, T, H, v.EmbEPS)
	sf := 1
	if v.C2P {
		sf++
	}
	if v.P2C {
		sf++
	}
	scale := float32(math.Sqrt(float64(v.HeadDim) * float64(sf)))
	for l, lw := range v.Layers {
		b.linear(x, lw.Wq, lw.Bq, q, T, H, H)
		b.linear(x, lw.Wk, lw.Bk, k, T, H, H)
		b.linear(x, lw.Wv, lw.Bv, vv, T, H, H)
		b.Call("DisentangledAttentionPacked", q, k, vv, e.posK[l], e.posQ[l], ao, lay, v.Heads, v.HeadDim, v.RelSize, v.PositionBuckets, v.MaxRelPositions, scale, v.C2P, v.P2C)
		b.linear(ao, lw.Wo, lw.Bo, tmp, T, H, H)
		b.ResidualAdd(tmp, x, T*H)
		b.LayerNorm(lw.AttnNormW, lw.AttnNormB, tmp, xn, T, H, v.LayerEPS)
		b.gemmAct(xn, lw.FFN1W, lw.FFN1B, inter, T, H, v.Inter, backend.ACT_GELU)
		b.linear(inter, lw.FFN2W, lw.FFN2B, tmp, T, v.Inter, H)
		b.ResidualAdd(tmp, xn, T*H)
		b.LayerNorm(lw.FFNNormW, lw.FFNNormB, tmp, x, T, H, v.LayerEPS)
	}
	return x
}

// ---- shape buckets ----

// bucketUp rounds n up to a multiple of a power of two so that an octave holds `steps` (a power of two) buckets: relative
// padding <= 1/steps, small n (<= steps) stay exact.
func bucketUp(n, steps int) int {
	if n <= steps {
		return max(n, 1)
	}
	shift := bits.Len(uint(n-1)) - bits.Len(uint(steps-1))
	if shift <= 0 {
		return n
	}
	return ((n + (1 << shift) - 1) >> shift) << shift
}

// mlBuckets are the longest-sequence values the encoder programs are keyed on. MaxLen only sizes the attention kernels' shared
// memory, except that DisentangledAttentionPacked picks the tiled kernel only while its shared memory fits: at head dim 64 up to
// 247 tokens on a 48 KB device (CUDA) and 332 tokens on a 64 KB one (ROCm). 247 and 332 are therefore bucket values themselves, so
// rounding a length up never moves it across a kernel switch.
var mlBuckets = []int{32, 64, 96, 128, 160, 192, 224, 247, 288, 332, 384, 448, 512, 640, 768, 1024, 1536, 2048}

func bucketML(ml int) int {
	for _, b := range mlBuckets {
		if ml <= b {
			return b
		}
	}
	return ml
}

const packedTile = backend.PackedTileQueries

// padPacked is the padded packed layout of a batch: lens are the sequences (the real ones, then 16-token dummies up to Tb).
type padPacked struct {
	T, Tb, NT, NTb, ML, MLb int
	lens                    []int
}

func padLayout(seqLens []int) padPacked {
	pp := padPacked{}
	for _, n := range seqLens {
		pp.T += n
		pp.ML = max(pp.ML, n)
	}
	pp.Tb = bucketUp(pp.T, bucketSteps)
	pp.lens = append([]int(nil), seqLens...)
	for p := pp.Tb - pp.T; p > 0; p -= packedTile {
		pp.lens = append(pp.lens, min(p, packedTile))
	}
	for _, n := range pp.lens {
		pp.NT += (n + packedTile - 1) / packedTile
	}
	pp.NTb = bucketUp(pp.NT, bucketSteps)
	pp.MLb = bucketML(max(pp.ML, packedTile))
	return pp
}

// layoutMeta appends the layout arrays of pp (token start, token length, tiles padded to NTb with tile 0) to dst.
func (pp padPacked) layoutMeta(dst []int32) []int32 {
	start := make([]int32, pp.Tb)
	length := make([]int32, pp.Tb)
	tiles := make([]int32, 0, pp.NTb)
	off := 0
	for _, n := range pp.lens {
		for q := 0; q < n; q++ {
			start[off+q], length[off+q] = int32(off), intconv.To[int32](n)
		}
		for q := 0; q < n; q += packedTile {
			tiles = append(tiles, int32(off+q))
		}
		off += n
	}
	for len(tiles) < pp.NTb {
		tiles = append(tiles, tiles[0]) // a repeated tile rewrites the same values
	}
	dst = append(dst, start...)
	dst = append(dst, length...)
	return append(dst, tiles...)
}

// ---- stages ----

// encProj is the optional projection hidden -> gd after the encoder (w nil: the encoder already has the GLiNER width).
type encProj struct {
	w, b backend.DevicePtr
	gd   int
}

// encode runs the encoder stage over the packed ids and leaves the (projected) token vectors in rt.tok[0:T].
func (rt *batchRT) encode(enc packedEncoder, pj encProj, ids []int32, seqLens []int) error {
	pp := padLayout(seqLens)
	if err := rt.ensureTok(max(pp.Tb, rt.tokRows), pj.gd); err != nil {
		return err
	}
	rt.stats.PaddedTokens += pp.Tb - pp.T
	key := encKey{pp.Tb, pp.NTb, pp.MLb}
	c, err := getProgram(rt, rt.encProgs, key, func() (*prog.Compiled, error) {
		t0 := time.Now()
		b := rt.newPlan()
		meta, err := rt.alloc(int64(3*pp.Tb+pp.NTb) * 4)
		if err != nil {
			return nil, err
		}
		b.Own(meta)
		sl := func(off, n int) backend.DevicePtr { return i32View(meta, off, n) }
		lay := &backend.PackedLayout{TokStart: sl(pp.Tb, pp.Tb), TokLen: sl(2*pp.Tb, pp.Tb), Tiles: sl(3*pp.Tb, pp.NTb), T: pp.Tb, NTiles: pp.NTb, MaxLen: pp.MLb}
		hid := enc.record(b, sl(0, pp.Tb), pp.Tb, lay)
		tok := rt.tok.Offset(0, int64(pp.Tb)*int64(pj.gd)*4)
		if pj.w != nil {
			b.linear(hid, pj.w, pj.b, tok, pp.Tb, enc.hidden(), pj.gd)
		} else {
			b.Copy(hid, tok, int64(pp.Tb)*int64(pj.gd)*4)
		}
		c, err := rt.buildProgram(b)
		if err != nil {
			return nil, err
		}
		c.Aux = &stageAux{meta: meta, metaLen: 3*pp.Tb + pp.NTb}
		rt.noteBuild(true, time.Since(t0))
		return c, nil
	})
	if err != nil {
		return err
	}
	meta := make([]int32, pp.Tb, 3*pp.Tb+pp.NTb)
	copy(meta, ids)
	meta = pp.layoutMeta(meta)
	return rt.launch(c, meta)
}

// launch refills the stage's meta buffer (ONE host-to-device copy) and replays it.
func (rt *batchRT) launch(c *prog.Compiled, meta []int32) error {
	a := c.Aux.(*stageAux)
	if len(meta) != a.metaLen {
		return fmt.Errorf("extract: stage meta has %d values, the program expects %d", len(meta), a.metaLen)
	}
	if err := rt.drv.MemcpyH2D(a.meta, prog.Int32Bytes(meta)); err != nil {
		return err
	}
	return c.Run()
}

func (rt *batchRT) noteBuild(enc bool, d time.Duration) {
	if enc {
		rt.stats.EncBuilds++
	} else {
		rt.stats.HeadBuilds++
	}
	rt.stats.BuildNs += d.Nanoseconds()
}

// headProgram returns the compiled head stage of shape k (recording it with build on first use).
func (rt *batchRT) headProgram(k headKey, metaLen int, build func(b *bp, meta backend.DevicePtr, aux *stageAux)) (*prog.Compiled, error) {
	return getProgram(rt, rt.headProgs, k, func() (*prog.Compiled, error) {
		t0 := time.Now()
		b := rt.newPlan()
		meta, err := rt.alloc(int64(metaLen) * 4)
		if err != nil {
			return nil, err
		}
		b.Own(meta)
		aux := &stageAux{meta: meta, metaLen: metaLen}
		build(b, meta, aux)
		c, err := rt.buildProgram(b)
		if err != nil {
			return nil, err
		}
		c.Aux = aux
		rt.noteBuild(false, time.Since(t0))
		return c, nil
	})
}

// i32Meta lays out the int32 arrays of a stage's meta buffer.
type i32Meta struct{ n int }

func (m *i32Meta) add(n int) int {
	o := m.n
	m.n += n
	return o
}

func i32View(meta backend.DevicePtr, off, n int) backend.DevicePtr {
	return meta.Offset(int64(off)*4, int64(n)*4)
}

// warmWords fills cache with the sub-token ids of every word of texts that is not in it yet. Splitting and tokenising run on all
// cores (the tokenizer is a pure function of its input); the cache itself is only written by the caller's goroutine.
func warmWords(cache map[string][]int32, texts []string, tok func(string) ([]int32, error)) error {
	nw := runtime.GOMAXPROCS(0)
	if nw > len(texts) {
		nw = len(texts)
	}
	if nw < 1 {
		return nil
	}
	local := make([]map[string]struct{}, nw)
	var wg sync.WaitGroup
	for w := 0; w < nw; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			m := map[string]struct{}{}
			for i := w; i < len(texts); i += nw {
				for _, word := range splitWords(texts[i]) {
					if _, ok := cache[word]; !ok { // read-only during this phase
						m[word] = struct{}{}
					}
				}
			}
			local[w] = m
		}(w)
	}
	wg.Wait()
	uniq := map[string]struct{}{}
	for _, m := range local {
		for k := range m {
			uniq[k] = struct{}{}
		}
	}
	words := make([]string, 0, len(uniq))
	for k := range uniq {
		words = append(words, k)
	}
	ids := make([][]int32, len(words))
	bad := make([]bool, len(words))
	for w := 0; w < nw; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			for i := w; i < len(words); i += nw {
				var err error
				if ids[i], err = tok(words[i]); err != nil {
					bad[i] = true // stays uncached: the text that holds it fails (and is skipped) when its prompt is built
				}
			}
		}(w)
	}
	wg.Wait()
	for i, wd := range words {
		if !bad[i] {
			cache[wd] = ids[i]
		}
	}
	return nil
}

// BatchStats are counters of the batch path (cumulative over calls): packed tokens, words, sequences, batches, entity pairs, and
// the compiled-program bookkeeping: rows added by the shape buckets and the programs built (each build is one capture).
type BatchStats struct {
	Tokens, Words, Seqs, Batches, Pairs int
	PaddedTokens, PaddedWords           int   // rows added by the shape buckets (encoder stage tokens, head stage words)
	PaddedPairs                         int   // padded pair rows of the relation head
	EncBuilds, HeadBuilds               int   // programs compiled (a new shape)
	BuildNs                             int64 // host time spent recording + capturing them
	ArenaBytes                          int64 // size of the shared scratch arena (high-water mark)
}

// bucketSteps is the number of shape buckets per octave of the token, tile and sequence counts (a power of two, default 16): more buckets pad less
// and compile more programs.
const bucketSteps = 16
