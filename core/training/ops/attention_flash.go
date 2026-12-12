package ops

import "github.com/siherrmann/modelrunner/core/training/tensor"

// Fused attention (flash-style forward and backward; no score matrix, see gpuer/platform/rocm/shaders/training_flash.hip). A device that has
// the kernels implements FlashDev; Attention.ForwardDev/BackwardDev use it for the plain, sink and segment variants (the retrieval-memory variant and
// head sizes the kernels do not cover stay on the chunked batched-GEMM path of attention_gemm.go).

// FlashArgs is one fused attention call: q [T, nH*hd], k/v [T, nKV*hd], o [T, nH*hd], lse [T, nH]. Seg (per-row segment start as float, may be nil)
// and Sinks (nH logits, may be nil) are optional.
type FlashArgs struct {
	Q, K, V, O, LSE *tensor.T
	Seg, SegEnd     *tensor.T // per-row segment start / exclusive end of the row segment (floats), nil without segments
	Sinks           *tensor.T
	T, NH, NKV, HD  int
	Window          int
	Bidirectional   bool
	Scale, Softcap  float32
}

// FlashBwdArgs adds the incoming gradient dO and the gradients dq/dk/dv to write.
type FlashBwdArgs struct {
	FlashArgs
	DO, DQ, DK, DV *tensor.T
}

// FlashDev is implemented by devices with the fused attention kernels.
type FlashDev interface {
	Dev
	FlashSupported(headDim int) bool
	FlashBwdSupported(headDim int) bool
	FlashFwd(a FlashArgs) error
	FlashBwd(a FlashBwdArgs) error
}

func (a *Attention) flashDev(d Dev, bwd bool) (FlashDev, bool) {
	fd, ok := d.(FlashDev)
	if !ok || a.NKV < 1 || a.NHeads%a.NKV != 0 || !fd.FlashSupported(a.HeadDim) {
		return nil, false
	}
	if bwd && !fd.FlashBwdSupported(a.HeadDim) {
		return nil, false
	}
	return fd, true
}

func (a *Attention) flashArgs(q, k, v, o, lse, segT *tensor.T, useSeg int32) FlashArgs {
	f := FlashArgs{Q: q, K: k, V: v, O: o, LSE: lse, T: q.Rows(), NH: a.NHeads, NKV: a.NKV, HD: a.HeadDim, Window: a.Window,
		Bidirectional: a.Bidirectional, Scale: a.scale(), Softcap: a.Softcap}
	if useSeg != 0 {
		f.Seg = segT
	}
	if len(a.Sinks) > 0 {
		f.Sinks = a.sinkTensor()
	}
	return f
}

func (a *Attention) forwardFlash(fd FlashDev, q, k, v *tensor.T, seg []int32) (*tensor.T, any) {
	T := q.Rows()
	segT, useSeg := segTensor(seg, T)
	defer segT.Free()
	o, lse := fd.Alloc(T, a.NHeads*a.HeadDim), fd.Alloc(T*a.NHeads)
	must(fd.FlashFwd(a.flashArgs(q, k, v, o, lse, segT, useSeg)))
	return o, tensorRelease{lse}
}

func (a *Attention) backwardFlash(fd FlashDev, bc *BackCtx, dO *tensor.T) []*tensor.T {
	q, k, v := bc.In[0], bc.In[1], bc.In[2]
	segT, useSeg := segTensor(segOf(bc.In), q.Rows())
	defer segT.Free()
	lse := bc.Saved.(tensorRelease)[0]
	T := q.Rows()
	dq, dk, dv := fd.Alloc(T, a.NHeads*a.HeadDim), fd.Alloc(T, a.NKV*a.HeadDim), fd.Alloc(T, a.NKV*a.HeadDim)
	f := a.flashArgs(q, k, v, bc.Out, lse, segT, useSeg)
	if useSeg != 0 {
		f.SegEnd = segEndTensor(segOf(bc.In), T)
		defer f.SegEnd.Free()
	}
	must(fd.FlashBwd(FlashBwdArgs{FlashArgs: f, DO: dO, DQ: dq, DK: dk, DV: dv}))
	return a.gradsFor(bc, dq, dk, dv)
}

// segEndTensor is the exclusive end of each row's segment as a transient float tensor (the fused backward bounds its row loops with it).
func segEndTensor(seg []int32, t int) *tensor.T {
	f := make([]float32, t)
	end := t
	for i := t - 1; i >= 0; i-- {
		if i == t-1 || seg[i+1] != seg[i] {
			end = i + 1
		}
		f[i] = float32(end)
	}
	x := tensor.FromData(f, t)
	x.Transient = true
	return x
}
