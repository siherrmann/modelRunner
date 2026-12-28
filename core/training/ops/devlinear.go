package ops

import (
	"fmt"

	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// SupportsDevice: a projection runs on the device when its weight is a DevWeight
// (frozen, resident or streamed) or a frozen host weight the executor can fall back
// on. A trainable dense weight needs dW, which has no device path.
func (l *Linear) SupportsDevice() bool {
	if gw, ok := l.W.(GradWeight); ok && gw.Param().Trainable {
		return false
	}
	_, ok := l.W.(DevWeight)
	return ok
}

type linearDevSaved struct{ t *tensor.T } // x . A^T [m, r] when the adapter is on

func (s *linearDevSaved) Release() {
	if s.t != nil {
		s.t.Free()
	}
}

func (l *Linear) ForwardDev(d Dev, in []*tensor.T) (*tensor.T, any) {
	x := in[0]
	m := x.Rows()
	if x.Cols() != l.W.In() {
		panic(fmt.Sprintf("linear %q: input width %d, weight expects %d", l.Name, x.Cols(), l.W.In()))
	}
	out, inW := l.W.Out(), l.W.In()
	var y *tensor.T
	var sv *linearDevSaved
	if lf, ok := l.W.(LoRAFolder); ok && l.LoRA != nil && l.LoRA.Enabled {
		// the adapter is folded into the projection product (one multiply, no delta tensor)
		if yy, t, ok := lf.LoRAForwardDev(d, x, m, l.LoRA.A.W, l.LoRA.B.W, l.LoRA.Scale); ok {
			y, sv = yy, &linearDevSaved{t: t}
		}
	}
	if y == nil {
		y = l.W.(DevWeight).MulTDev(d, x, m)
	}
	if l.Bias != nil {
		must(d.Launch("bias_add_rows_kernel", g1(y.Size()), block256, y, l.Bias.W, intconv.To[int32](m), intconv.To[int32](out)))
	}
	if sv == nil && l.LoRA != nil && l.LoRA.Enabled {
		r := l.LoRA.Rank()
		t := d.Alloc(m, r)
		must(d.MatMul(t, x, l.LoRA.A.W, m, r, inW, false, true)) // x . A^T
		delta := d.Alloc(m, out)
		must(d.MatMul(delta, t, l.LoRA.B.W, m, out, r, false, true)) // t . B^T
		launch1D(d, "add_scaled_kernel", y.Size(), y, delta, y, intconv.To[int32](y.Size()), l.LoRA.Scale)
		delta.Free()
		sv = &linearDevSaved{t: t}
	}
	if sv == nil {
		return y, nil
	}
	return y, sv
}

func (l *Linear) BackwardDev(d Dev, bc *BackCtx, dy *tensor.T) []*tensor.T {
	x := bc.In[0]
	m := x.Rows()
	in, out := l.W.In(), l.W.Out()
	var dx *tensor.T
	sv, _ := bc.Saved.(*linearDevSaved)
	fused := false
	if lf, ok := l.W.(LoRAFolder); ok && sv != nil && sv.t != nil {
		// adapter folded into the products: dx = [dy | dt] . [W ; A], dB / dA accumulated straight into the gradient buffers
		var gA, gB *tensor.T
		if l.LoRA.A.Trainable {
			gA = gradDev(l.LoRA.A)
		}
		if l.LoRA.B.Trainable {
			gB = gradDev(l.LoRA.B)
		}
		if dxx, ok := lf.LoRABackwardDev(d, dy, x, sv.t, m, l.LoRA.A.W, l.LoRA.B.W, gA, gB, l.LoRA.Scale, bc.Need(0)); ok {
			dx, fused = dxx, true
		}
	}
	if !fused && bc.Need(0) {
		dx = l.W.(DevWeight).MulBackDev(d, dy, m)
	}
	if l.Bias != nil && l.Bias.Trainable {
		g := gradDev(l.Bias)
		must(d.Launch("colsum_acc_kernel", [3]int{(out + 255) / 256, 1, 1}, block256, dy, g, intconv.To[int32](m), intconv.To[int32](out)))
		d.MarkWritten(g)
	}
	if !fused && sv != nil && sv.t != nil {
		lo := l.LoRA
		r := lo.Rank()
		if lo.B.Trainable {
			// dB[out,r] += scale * dy^T . t
			tmp := d.Alloc(out, r)
			must(d.MatMul(tmp, dy, sv.t, out, r, m, true, false))
			g := gradDev(lo.B)
			launch1D(d, "add_scaled_kernel", tmp.Size(), g, tmp, g, intconv.To[int32](tmp.Size()), lo.Scale)
			d.MarkWritten(g)
			tmp.Free()
		}
		// dt[m,r] = scale * dy . B
		dt := d.Alloc(m, r)
		must(d.MatMul(dt, dy, lo.B.W, m, r, out, false, false))
		launch1D(d, "scale_kernel", dt.Size(), dt, dt, intconv.To[int32](dt.Size()), lo.Scale)
		if lo.A.Trainable {
			// dA[r,in] += dt^T . x
			tmp := d.Alloc(r, in)
			must(d.MatMul(tmp, dt, x, r, in, m, true, false))
			g := gradDev(lo.A)
			launch1D(d, "add_scaled_kernel", tmp.Size(), g, tmp, g, intconv.To[int32](tmp.Size()), float32(1))
			d.MarkWritten(g)
			tmp.Free()
		}
		if dx != nil {
			// dx += dt . A
			tmp := d.Alloc(m, in)
			must(d.MatMul(tmp, dt, lo.A.W, m, in, r, false, false))
			must(d.AddInto(dx, tmp))
			tmp.Free()
		}
		dt.Free()
	}
	return []*tensor.T{dx}
}

// ---- fused LM head + loss -----------------------------------------------------

// SupportsDevice: the head needs a DevWeight and no weight gradient.
func (h *HeadLoss) SupportsDevice() bool {
	if gw, ok := h.W.(GradWeight); ok && gw.Param().Trainable {
		return false
	}
	_, ok := h.W.(DevWeight)
	return ok
}

// devChunk is the number of positions whose logits are materialised at once: bounded
// so a [chunk, vocab] fp32 matrix stays near 64 MB.
func (h *HeadLoss) devChunk() int {
	if h.Chunk > 0 {
		return h.Chunk
	}
	// 64M logits (256 MB) per chunk: each chunk dequantizes the whole head once, so the chunk must be big enough to amortise that
	// (a 262k-row head at 64 rows spent 2.4 s of a 5 s Gemma step re-decoding the weight) and to fill the GEMM tiles.
	c := (64 << 20) / h.W.Out()
	if c < 1 {
		c = 1
	}
	if c > 1024 {
		c = 1024
	}
	return c
}

func idxTensor(rows []int) *tensor.T {
	t := tensor.New(len(rows))
	t.Transient = true // its device copy is freed with Free()
	for i, r := range rows {
		t.Data[i] = float32(r)
	}
	return t
}

// chunkLogits gathers the hidden rows of rows[lo:hi] and returns their logits [n, V].
func (h *HeadLoss) chunkLogits(d Dev, hidden *tensor.T, rows []int, lo, hi int) (hb, logits *tensor.T) {
	n := hi - lo
	cols := hidden.Cols()
	idx := idxTensor(rows[lo:hi])
	hb = d.Alloc(n, cols)
	launch1D(d, "gather_rows_kernel", hb.Size(), hidden, idx, hb, intconv.To[int32](n), intconv.To[int32](cols))
	idx.Free()
	logits = h.W.(DevWeight).MulTDev(d, hb, n)
	return hb, logits
}

func (h *HeadLoss) ForwardDev(d Dev, in []*tensor.T) (*tensor.T, any) {
	if p, ok := h.W.(BF16Pinner); ok {
		defer p.PinBF16()()
	}
	hidden, tg := in[0], in[1]
	rows := activeRows(tg)
	v := h.W.Out()
	var total, wsum, correct float64
	ch := h.devChunk()
	for lo := 0; lo < len(rows); lo += ch {
		hi := min(lo+ch, len(rows))
		n := hi - lo
		hb, logits := h.chunkLogits(d, hidden, rows, lo, hi)
		ids, wts := tensor.New(n), tensor.New(n)
		ids.Transient, wts.Transient = true, true
		for i, r := range rows[lo:hi] {
			ids.Data[i], wts.Data[i] = float32(tg.IDs[r]), tg.Data[r]
		}
		lr, cr := d.Alloc(n), d.Alloc(n)
		must(d.Launch("ce_rows_kernel", [3]int{n, 1, 1}, block256, logits, ids, wts, lr, cr, intconv.To[int32](v), h.Softcap, float32(0)))
		lh, ch2 := lr.Host(), cr.Host()
		for i := 0; i < n; i++ {
			total += float64(lh[i])
			correct += float64(ch2[i])
			wsum += float64(wts.Data[i])
		}
		for _, t := range []*tensor.T{hb, logits, lr, cr, ids, wts} {
			t.Free()
		}
	}
	h.LastWeight, h.LastCorrect = wsum, correct
	out := tensor.New(1)
	out.Data[0] = float32(total)
	return out, nil
}

func (h *HeadLoss) BackwardDev(d Dev, bc *BackCtx, dOut *tensor.T) []*tensor.T {
	if p, ok := h.W.(BF16Pinner); ok {
		defer p.PinBF16()()
	}
	hidden, tg := bc.In[0], bc.In[1]
	rows := activeRows(tg)
	v := h.W.Out()
	cols := hidden.Cols()
	seed := dOut.Host()[0]
	if seed == 0 { // ce_rows_kernel leaves the logits untouched when seed == 0 (forward-only call): a zero gradient needs no pass at all
		return []*tensor.T{d.Zeros(hidden.Shape...), nil}
	}
	dh := d.Zeros(hidden.Shape...)
	ch := h.devChunk()
	for lo := 0; lo < len(rows); lo += ch {
		hi := min(lo+ch, len(rows))
		n := hi - lo
		hb, logits := h.chunkLogits(d, hidden, rows, lo, hi)
		ids, wts := tensor.New(n), tensor.New(n)
		ids.Transient, wts.Transient = true, true
		for i, r := range rows[lo:hi] {
			ids.Data[i], wts.Data[i] = float32(tg.IDs[r]), tg.Data[r]
		}
		lr, cr := d.Alloc(n), d.Alloc(n)
		must(d.Launch("ce_rows_kernel", [3]int{n, 1, 1}, block256, logits, ids, wts, lr, cr, intconv.To[int32](v), h.Softcap, seed))
		dhb := h.W.(DevWeight).MulBackDev(d, logits, n) // logits now holds dL/dz_raw
		idx := idxTensor(rows[lo:hi])
		launch1D(d, "scatter_rows_kernel", dhb.Size(), dhb, idx, dh, intconv.To[int32](n), intconv.To[int32](cols))
		for _, t := range []*tensor.T{hb, logits, lr, cr, dhb, ids, wts, idx} {
			t.Free()
		}
	}
	return []*tensor.T{dh, nil}
}
