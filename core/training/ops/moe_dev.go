package ops

import (
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// Device execution of MoE. The routing decision is made on the host from the router logits (T x NExperts floats cross the bus; the
// decision is indices only) and everything else stays on the device: per expert the tokens routed to it are gathered into a dense
// tile, run through gate/up (quantised weights decoded on the fly, possibly streamed), SwiGLU and down, and added back to their rows
// scaled by the combination weight. The backward does the transposed products with the same frozen weights.

var _ DevOp = (*MoE)(nil)

// mulTDev computes x[n,In] . W^T on the device; a Weight without a device implementation goes through the host.
func mulTDev(d Dev, w Weight, x *tensor.T, n int) *tensor.T {
	if dw, ok := w.(DevWeight); ok {
		return dw.MulTDev(d, x, n)
	}
	y := tensor.New(n, w.Out())
	w.MulT(x.Host()[:n*w.In()], n, y.Data)
	return y
}

// mulBackDev computes dy[n,Out] . W on the device.
func mulBackDev(d Dev, w Weight, dy *tensor.T, n int) *tensor.T {
	if dw, ok := w.(DevWeight); ok {
		return dw.MulBackDev(d, dy, n)
	}
	dx := tensor.New(n, w.In())
	w.MulBack(dy.Host()[:n*w.Out()], n, dx.Data)
	return dx
}

// vecTensor is a transient host tensor (its device copy is freed with Free).
func vecTensor(v []float32) *tensor.T {
	t := tensor.FromData(v, len(v))
	t.Transient = true
	return t
}

func gatherDev(d Dev, src *tensor.T, idx *tensor.T, n, cols int) *tensor.T {
	out := d.Alloc(n, cols)
	launch1D(d, "gather_rows_kernel", n*cols, src, idx, out, intconv.To[int32](n), intconv.To[int32](cols))
	return out
}

// expertFwdDev returns Down(silu(Gate x) * Up x) and the pre-activations (caller frees all three).
func expertFwdDev(d Dev, g, u, dn Weight, x *tensor.T, n int) (y, hg, hu *tensor.T) {
	hg = mulTDev(d, g, x, n)
	hu = mulTDev(d, u, x, n)
	a := (&GLU{Act: ActSiLU}).forwardDevTensor(d, hg, hu)
	y = mulTDev(d, dn, a, n)
	a.Free()
	return
}

func (g *GLU) forwardDevTensor(d Dev, gate, up *tensor.T) *tensor.T {
	y, _ := g.ForwardDev(d, []*tensor.T{gate, up})
	return y
}

// expertBwdDev returns dx for dy (gradient of the expert output, unit combination weight).
func expertBwdDev(d Dev, g, u, dn Weight, dy, hg, hu *tensor.T, n int) *tensor.T {
	da := mulBackDev(d, dn, dy, n)
	glu := &GLU{Act: ActSiLU}
	gr := glu.BackwardDev(d, &BackCtx{In: []*tensor.T{hg, hu}}, da)
	da.Free()
	dxg := mulBackDev(d, g, gr[0], n)
	dxu := mulBackDev(d, u, gr[1], n)
	gr[0].Free()
	gr[1].Free()
	dx := d.Add(dxg, dxu)
	dxg.Free()
	dxu.Free()
	return dx
}

type moeSavedDev struct{ route *Route }

func (moeSavedDev) Release() {}

func (m *MoE) routeDev(d Dev, x *tensor.T) *Route {
	t := x.Rows()
	lg := mulTDev(d, m.Router, x, t)
	logits := append([]float32(nil), lg.Host()...)
	lg.Free()
	return m.Routes(logits, t)
}

func (m *MoE) ForwardDev(d Dev, in []*tensor.T) (*tensor.T, any) {
	x := in[0]
	m.check(x)
	if md, mat, ok := m.groupedDev(d); ok {
		if out, g := m.forwardGrouped(md, mat, x); out != nil {
			return out, g
		}
	}
	t, h := x.Rows(), m.Hidden
	r := m.routeDev(d, x)
	out := d.Zeros(t, h)
	for e := 0; e < m.NExperts; e++ {
		pairs := r.PerExp[e]
		if len(pairs) == 0 {
			continue
		}
		n := len(pairs)
		toks := make([]int, n)
		w := make([]float32, n)
		for i, p := range pairs {
			toks[i], w[i] = p/m.TopK, r.Weight[p]
		}
		idx := idxTensor(toks)
		xe := gatherDev(d, x, idx, n, h)
		y, hg, hu := expertFwdDev(d, m.Gate[e], m.Up[e], m.Down[e], xe, n)
		wt := vecTensor(w)
		launch1D(d, "scatter_add_rows_scaled_kernel", n*h, y, idx, wt, out, intconv.To[int32](n), intconv.To[int32](h))
		wt.Free()
		idx.Free()
		xe.Free()
		y.Free()
		hg.Free()
		hu.Free()
	}
	if m.SharedGate != nil {
		y, hg, hu := expertFwdDev(d, m.SharedGate, m.SharedUp, m.SharedDown, x, t)
		must(d.AddInto(out, y))
		y.Free()
		hg.Free()
		hu.Free()
	}
	d.MarkWritten(out)
	return out, &moeSavedDev{route: r}
}

func (m *MoE) BackwardDev(d Dev, bc *BackCtx, dOut *tensor.T) []*tensor.T {
	x := bc.In[0]
	if !bc.Need(0) {
		return []*tensor.T{nil}
	}
	if md, mat, ok := m.groupedDev(d); ok {
		if dx := m.backwardGroupedSaved(md, mat, bc.Saved, x, dOut); dx != nil {
			return []*tensor.T{dx}
		}
	}
	t, h := x.Rows(), m.Hidden
	var r *Route
	if sv, ok := bc.Saved.(*moeSavedDev); ok && sv != nil {
		r = sv.route
	} else {
		r = m.routeDev(d, x)
	}
	dx := d.Zeros(t, h)
	dw := make([]float32, t*m.TopK)
	for e := 0; e < m.NExperts; e++ {
		pairs := r.PerExp[e]
		if len(pairs) == 0 {
			continue
		}
		n := len(pairs)
		toks := make([]int, n)
		w := make([]float32, n)
		for i, p := range pairs {
			toks[i], w[i] = p/m.TopK, r.Weight[p]
		}
		idx := idxTensor(toks)
		xe := gatherDev(d, x, idx, n, h)
		doe := gatherDev(d, dOut, idx, n, h)
		ye, hg, hu := expertFwdDev(d, m.Gate[e], m.Up[e], m.Down[e], xe, n)
		if !m.RouterStopGrad {
			dots := d.Alloc(n)
			launch1D(d, "rowdot_kernel", n, doe, ye, dots, intconv.To[int32](n), intconv.To[int32](h))
			hd := dots.Host()
			for i, p := range pairs {
				dw[p] = hd[i]
			}
			dots.Free()
		}
		dxe := expertBwdDev(d, m.Gate[e], m.Up[e], m.Down[e], doe, hg, hu, n)
		wt := vecTensor(w)
		launch1D(d, "scatter_add_rows_scaled_kernel", n*h, dxe, idx, wt, dx, intconv.To[int32](n), intconv.To[int32](h))
		wt.Free()
		idx.Free()
		for _, tt := range []*tensor.T{xe, doe, ye, hg, hu, dxe} {
			tt.Free()
		}
	}
	if m.SharedGate != nil {
		ys, hg, hu := expertFwdDev(d, m.SharedGate, m.SharedUp, m.SharedDown, x, t)
		ys.Free()
		dxs := expertBwdDev(d, m.SharedGate, m.SharedUp, m.SharedDown, dOut, hg, hu, t)
		must(d.AddInto(dx, dxs))
		dxs.Free()
		hg.Free()
		hu.Free()
	}
	if !m.RouterStopGrad {
		dlogit := tensor.FromData(m.routerDlogit(r, dw, t), t, m.NExperts)
		dlogit.Transient = true
		dxr := mulBackDev(d, m.Router, dlogit, t)
		dlogit.Free()
		must(d.AddInto(dx, dxr))
		dxr.Free()
	}
	d.MarkWritten(dx)
	return []*tensor.T{dx}
}
