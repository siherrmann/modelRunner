package ops

import (
	"github.com/siherrmann/modelrunner/core/training/tensor"

	"github.com/siherrmann/modelrunner/core/intconv"
)

// Attention on the device is batched matrix products over chunks of query rows
// (training_gemm on tensor cores) with the element-wise parts between them in training_attention_gemm
// (no scalar per-score kernels):
//
//	S  = Q K^T            (all query heads of the chunk in one batched product)
//	P  = softmax(mask(scale S))        attn_chunk_softmax_kernel (forward: also lse)
//	O  = P V
//
//	dP = dO V^T,  dS = P (dP - rowsum(dO O)) scale          attn_chunk_ds_kernel
//	dQ = dS K,  dK += dS^T Q,  dV += P^T dO
//
// A chunk of CR rows only touches the keys it can see ([r0 - window + 1, r0 + CR) for a sliding
// window), so a window layer costs O(T * window), not O(T^2). Nothing of size T x T exists: the
// scratch holds one chunk, nH * CR * keys floats, three times.

// attChunkRows is the number of query rows per chunk.
const attChunkRows = 256

// maxChunkScratch bounds one scratch matrix in floats (64 MB); a long sequence uses smaller chunks.
const maxChunkScratch = 16 << 20

// keyRange is the keys [lo, hi) that any row of [r0, r1) can see.
func (a *Attention) keyRange(r0, r1, t int) (int, int) {
	if a.Bidirectional {
		return 0, t
	}
	lo := 0
	if a.Window > 0 {
		lo, _ = a.span(r0, t)
	}
	return lo, r1
}

// chunkRows picks the chunk size so that the scratch of the widest chunk stays bounded.
func (a *Attention) chunkRows(t int) int {
	widest := t
	if a.Window > 0 && !a.Bidirectional {
		widest = min(t, a.Window+attChunkRows)
	}
	cr := attChunkRows
	for cr > 32 && a.NHeads*cr*pad4(widest) > maxChunkScratch {
		cr /= 2
	}
	return cr
}

func pad4(n int) int { return (n + 3) &^ 3 }

func (a *Attention) forwardGemm(g Dev, q, k, v *tensor.T, seg []int32) (*tensor.T, any) {
	T := q.Rows()
	segT, useSeg := segTensor(seg, T)
	defer segT.Free()
	nH, nKV, hd := a.NHeads, a.NKV, a.HeadDim
	group := nH / nKV
	qw, kw := nH*hd, nKV*hd
	o, lse := g.Alloc(T, qw), g.Alloc(T*nH)
	cr := a.chunkRows(T)
	widest := T
	if a.Window > 0 && !a.Bidirectional {
		widest = min(T, a.Window+cr)
	}
	scratch := g.Alloc(nH * cr * pad4(widest))
	defer scratch.Free()
	for r0 := 0; r0 < T; r0 += cr {
		rows := min(cr, T-r0)
		k0, k1 := a.keyRange(r0, r0+rows, T)
		kr := k1 - k0
		ld := pad4(kr)
		hs := cr * ld
		must(g.Gemm(GemmArgs{Precise: true, A: q, AOff: r0 * qw, LDA: qw, B: k, BOff: k0 * kw, LDB: kw, TransB: true, C: scratch, LDC: ld,
			M: rows, N: kr, K: hd, Batch: nH, StrideA: hd, StrideB: hd, BDiv: group, StrideC: hs}))
		must(g.Launch("attn_chunk_softmax_kernel", [3]int{rows, nH, 1}, [3]int{256, 1, 1}, scratch, scratch, lse, segT,
			intconv.To[int32](T), intconv.To[int32](nH), int32(r0), intconv.To[int32](k0), intconv.To[int32](kr), intconv.To[int32](ld), intconv.To[uint64](hs), intconv.To[int32](a.Window), b2i(a.Bidirectional), a.scale(), a.Softcap, int32(0), useSeg))
		if len(a.Sinks) > 0 {
			// fold the learned sink into the denominator: lse and P are rescaled, the product with V then sees the sink-aware probabilities
			must(g.Launch("attn_sink_fix_kernel", [3]int{rows, nH, 1}, [3]int{256, 1, 1}, scratch, lse, a.sinkTensor(),
				intconv.To[int32](T), intconv.To[int32](nH), int32(r0), intconv.To[int32](kr), intconv.To[int32](ld), intconv.To[uint64](hs)))
		}
		must(g.Gemm(GemmArgs{Precise: true, A: scratch, LDA: ld, B: v, BOff: k0 * kw, LDB: kw, C: o, COff: r0 * qw, LDC: qw,
			M: rows, N: hd, K: kr, Batch: nH, StrideA: hs, StrideB: hd, BDiv: group, StrideC: hd}))
	}
	return o, tensorRelease{lse}
}

func (a *Attention) backwardGemm(g Dev, bc *BackCtx, dO *tensor.T) []*tensor.T {
	q, k, v := bc.In[0], bc.In[1], bc.In[2]
	segT, useSeg := segTensor(segOf(bc.In), q.Rows())
	defer segT.Free()
	lse := bc.Saved.(tensorRelease)[0]
	T := q.Rows()
	nH, nKV, hd := a.NHeads, a.NKV, a.HeadDim
	group := nH / nKV
	qw, kw := nH*hd, nKV*hd
	delta := g.Alloc(T * nH)
	defer delta.Free()
	must(g.Launch("attn_bwd_delta_kernel", [3]int{T * nH, 1, 1}, [3]int{128, 1, 1}, dO, bc.Out, delta, intconv.To[int32](hd)))
	dq := g.Alloc(T, qw)
	dk, dv := g.Zeros(T, kw), g.Zeros(T, kw)
	cr := a.chunkRows(T)
	widest := T
	if a.Window > 0 && !a.Bidirectional {
		widest = min(T, a.Window+cr)
	}
	size := nH * cr * pad4(widest)
	sBuf, pBuf, dBuf := g.Alloc(size), g.Alloc(size), g.Alloc(size)
	defer func() { sBuf.Free(); pBuf.Free(); dBuf.Free() }()
	for r0 := 0; r0 < T; r0 += cr {
		rows := min(cr, T-r0)
		k0, k1 := a.keyRange(r0, r0+rows, T)
		kr := k1 - k0
		ld := pad4(kr)
		hs := cr * ld
		// S = Q K^T, then P from the saved lse; dP = dO V^T
		must(g.Gemm(GemmArgs{Precise: true, A: q, AOff: r0 * qw, LDA: qw, B: k, BOff: k0 * kw, LDB: kw, TransB: true, C: sBuf, LDC: ld,
			M: rows, N: kr, K: hd, Batch: nH, StrideA: hd, StrideB: hd, BDiv: group, StrideC: hs}))
		must(g.Launch("attn_chunk_softmax_kernel", [3]int{rows, nH, 1}, [3]int{256, 1, 1}, sBuf, pBuf, lse, segT,
			intconv.To[int32](T), intconv.To[int32](nH), int32(r0), intconv.To[int32](k0), intconv.To[int32](kr), intconv.To[int32](ld), intconv.To[uint64](hs), intconv.To[int32](a.Window), b2i(a.Bidirectional), a.scale(), a.Softcap, int32(1), useSeg))
		must(g.Gemm(GemmArgs{Precise: true, A: dO, AOff: r0 * qw, LDA: qw, B: v, BOff: k0 * kw, LDB: kw, TransB: true, C: dBuf, LDC: ld,
			M: rows, N: kr, K: hd, Batch: nH, StrideA: hd, StrideB: hd, BDiv: group, StrideC: hs}))
		must(g.Launch("attn_chunk_ds_kernel", [3]int{rows, nH, 1}, [3]int{256, 1, 1}, sBuf, pBuf, dBuf, delta,
			intconv.To[int32](T), intconv.To[int32](nH), int32(r0), intconv.To[int32](k0), intconv.To[int32](kr), intconv.To[int32](ld), intconv.To[uint64](hs), a.scale(), a.Softcap))
		// dQ = dS K
		must(g.Gemm(GemmArgs{Precise: true, A: dBuf, LDA: ld, B: k, BOff: k0 * kw, LDB: kw, C: dq, COff: r0 * qw, LDC: qw,
			M: rows, N: hd, K: kr, Batch: nH, StrideA: hs, StrideB: hd, BDiv: group, StrideC: hd}))
		// dK += dS^T Q and dV += P^T dO, one query head of every group at a time (batch = KV heads)
		for hh := 0; hh < group; hh++ {
			must(g.Gemm(GemmArgs{Precise: true, A: dBuf, AOff: hh * hs, LDA: ld, TransA: true, B: q, BOff: r0*qw + hh*hd, LDB: qw,
				C: dk, COff: k0 * kw, LDC: kw, M: kr, N: hd, K: rows, Accumulate: true,
				Batch: nKV, StrideA: group * hs, StrideB: group * hd, BDiv: 1, StrideC: hd}))
			must(g.Gemm(GemmArgs{Precise: true, A: pBuf, AOff: hh * hs, LDA: ld, TransA: true, B: dO, BOff: r0*qw + hh*hd, LDB: qw,
				C: dv, COff: k0 * kw, LDC: kw, M: kr, N: hd, K: rows, Accumulate: true,
				Batch: nKV, StrideA: group * hs, StrideB: group * hd, BDiv: 1, StrideC: hd}))
		}
	}
	return a.gradsFor(bc, dq, dk, dv)
}

// sinkTensor is the learned sink logits as a (persistent) tensor the kernels can read.
func (a *Attention) sinkTensor() *tensor.T {
	if a.sinkT == nil {
		a.sinkT = tensor.FromData(append([]float32(nil), a.Sinks...), len(a.Sinks))
	}
	return a.sinkT
}

// ReleaseDevice frees the device copy of the sinks (the op is being dropped).
func (a *Attention) ReleaseDevice() {
	if a.sinkT != nil {
		a.sinkT.Transient = true
		a.sinkT.Free()
		a.sinkT = nil
	}
}

// segTensor is the per-row segment start as a transient float tensor for the softmax kernel (a 1-element dummy when there are no segments).
func segTensor(seg []int32, t int) (*tensor.T, int32) {
	if seg == nil {
		x := tensor.New(1)
		x.Transient = true
		return x, 0
	}
	f := make([]float32, t)
	for i := range f {
		f[i] = float32(seg[i])
	}
	x := tensor.FromData(f, t)
	x.Transient = true
	return x, 1
}

// gradsFor pads the gradient list with nil for the optional segment input.
func (a *Attention) gradsFor(bc *BackCtx, dq, dk, dv *tensor.T) []*tensor.T {
	if len(bc.In) > 3 {
		return []*tensor.T{dq, dk, dv, nil}
	}
	return []*tensor.T{dq, dk, dv}
}
