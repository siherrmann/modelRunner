package ops

import (
	"fmt"
	"math"
	"sort"

	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// MoE is a sparse mixture-of-experts feed-forward block (Recursive Flint, DeepSeek/Qwen-MoE style): a linear router scores every expert, the
// TopK experts per token are selected on the raw logits, their scores (sigmoid or softmax) are optionally renormalised to sum to 1 and
// scaled, and the token's output is
//
//	y = Shared(x) + sum_{k in top-K} w_k * Expert_k(x),   Expert(x) = Down( silu(Gate x) * Up x )
//
// All weights are FROZEN (they may be quantised and streamed; see Weight). What the op provides is the gradient with respect to the
// input x, which flows through the selected experts, through the shared expert and -- unless RouterStopGrad -- through the routing
// weights back into the router logits (the selection itself is discrete and carries no gradient). Training adapters in the layers
// below the MoE needs exactly this; no expert or router weight is updated.
//
// Every behaviour is an explicit field: Sigmoid (else softmax over all experts), Renorm, Scale, RouterStopGrad.
type MoE struct {
	Name                   string
	Hidden, NExperts, TopK int
	Inter                  int // intermediate width of one routed expert
	Sigmoid, Renorm        bool
	Scale                  float32 // 0 = 1
	RouterStopGrad         bool    // do not propagate through the routing weights (cheaper, slightly inexact)
	Router                 Weight  // [NExperts, Hidden]
	Gate, Up, Down         []Weight
	SharedGate, SharedUp   Weight // optional always-on dense expert [SharedInter, Hidden]
	SharedDown             Weight // [Hidden, SharedInter]
}

func (m *MoE) Kind() string     { return "moe" }
func (m *MoE) Params() []*Param { return nil }

func (m *MoE) scale() float32 {
	if m.Scale == 0 {
		return 1
	}
	return m.Scale
}

// Route is the routing decision of one batch: per token the selected experts (descending by logit, lowest index wins ties) and
// their normalised weights, plus the raw scores needed for the router gradient.
type Route struct {
	T       int
	Expert  []int     // [T*TopK]
	Weight  []float32 // [T*TopK] combination weights
	Score   []float32 // [T*TopK] pre-normalisation scores of the selected experts
	Total   []float32 // [T] sum of the selected scores (Renorm)
	PerExp  [][]int   // expert -> pair indices (t*TopK+k) in token order
	Logits  []float32 // [T*NExperts]
	SoftSum []float32 // [T] softmax normaliser (softmax gating)
}

// Routes computes the routing of x (exported: the device implementation reuses the host decision for its index bookkeeping).
func (m *MoE) Routes(logits []float32, t int) *Route {
	ne, k := m.NExperts, m.TopK
	r := &Route{T: t, Expert: make([]int, t*k), Weight: make([]float32, t*k), Score: make([]float32, t*k), Total: make([]float32, t),
		PerExp: make([][]int, ne), Logits: logits}
	if !m.Sigmoid {
		r.SoftSum = make([]float32, t)
	}
	idx := make([]int, ne)
	for tok := 0; tok < t; tok++ {
		row := logits[tok*ne : (tok+1)*ne]
		for i := range idx {
			idx[i] = i
		}
		sort.SliceStable(idx, func(a, b int) bool { return row[idx[a]] > row[idx[b]] })
		var mx float32 = row[idx[0]]
		var sum float64
		if !m.Sigmoid {
			for _, v := range row {
				sum += math.Exp(float64(v - mx))
			}
			r.SoftSum[tok] = float32(sum)
		}
		var total float32
		for j := 0; j < k; j++ {
			e := idx[j]
			var s float32
			if m.Sigmoid {
				s = float32(1 / (1 + math.Exp(-float64(row[e]))))
			} else {
				s = float32(math.Exp(float64(row[e]-mx)) / sum)
			}
			r.Expert[tok*k+j], r.Score[tok*k+j] = e, s
			total += s
		}
		r.Total[tok] = total
		for j := 0; j < k; j++ {
			w := r.Score[tok*k+j]
			if m.Renorm {
				w /= total
			}
			r.Weight[tok*k+j] = w * m.scale()
			r.PerExp[r.Expert[tok*k+j]] = append(r.PerExp[r.Expert[tok*k+j]], tok*k+j)
		}
	}
	return r
}

func gatherRows(src []float32, w int, rows []int) []float32 {
	out := make([]float32, len(rows)*w)
	for i, r := range rows {
		copy(out[i*w:(i+1)*w], src[r*w:(r+1)*w])
	}
	return out
}

func silu(x float32) float32 { return x / (1 + float32(math.Exp(-float64(x)))) }

// siluGrad is d silu / dx.
func siluGrad(x float32) float32 {
	s := float32(1 / (1 + math.Exp(-float64(x))))
	return s * (1 + x*(1-s))
}

type moeSaved struct{ route *Route }

func (m *MoE) check(x *tensor.T) {
	if x.Cols() != m.Hidden {
		panic(fmt.Sprintf("moe %q: input width %d, want %d", m.Name, x.Cols(), m.Hidden))
	}
	if len(m.Gate) != m.NExperts || len(m.Up) != m.NExperts || len(m.Down) != m.NExperts {
		panic(fmt.Sprintf("moe %q: %d/%d/%d expert weights for %d experts", m.Name, len(m.Gate), len(m.Up), len(m.Down), m.NExperts))
	}
}

// expertFwd computes Down(silu(Gate x) * Up x) for the m rows of x; it also returns the pre-activations (for the backward).
func expertFwd(g, u, d Weight, x []float32, rows, hidden, inter int) (y, hg, hu []float32) {
	hg, hu = make([]float32, rows*inter), make([]float32, rows*inter)
	g.MulT(x, rows, hg)
	u.MulT(x, rows, hu)
	a := make([]float32, rows*inter)
	for i := range a {
		a[i] = silu(hg[i]) * hu[i]
	}
	y = make([]float32, rows*hidden)
	d.MulT(a, rows, y)
	return
}

func (m *MoE) Forward(in []*tensor.T) (*tensor.T, any) {
	x := in[0]
	m.check(x)
	t, h := x.Rows(), m.Hidden
	logits := make([]float32, t*m.NExperts)
	m.Router.MulT(x.Data, t, logits)
	r := m.Routes(logits, t)
	out := tensor.New(t, h)
	for e := 0; e < m.NExperts; e++ {
		pairs := r.PerExp[e]
		if len(pairs) == 0 {
			continue
		}
		toks := make([]int, len(pairs))
		for i, p := range pairs {
			toks[i] = p / m.TopK
		}
		xe := gatherRows(x.Data, h, toks)
		y, _, _ := expertFwd(m.Gate[e], m.Up[e], m.Down[e], xe, len(toks), h, m.Inter)
		for i, p := range pairs {
			axpy(r.Weight[p], y[i*h:(i+1)*h], out.Data[toks[i]*h:(toks[i]+1)*h])
		}
	}
	if m.SharedGate != nil {
		si := m.SharedGate.Out()
		y, _, _ := expertFwd(m.SharedGate, m.SharedUp, m.SharedDown, x.Data, t, h, si)
		axpy(1, y, out.Data)
	}
	return out, &moeSaved{route: r}
}

func (m *MoE) Backward(bc *BackCtx, dOut *tensor.T) []*tensor.T {
	x := bc.In[0]
	if !bc.Need(0) {
		return []*tensor.T{nil}
	}
	t, h := x.Rows(), m.Hidden
	var r *Route
	if sv, ok := bc.Saved.(*moeSaved); ok && sv != nil {
		r = sv.route
	} else {
		logits := make([]float32, t*m.NExperts)
		m.Router.MulT(x.Data, t, logits)
		r = m.Routes(logits, t)
	}
	dx := tensor.New(t, h)
	dw := make([]float32, t*m.TopK) // d loss / d combination weight
	for e := 0; e < m.NExperts; e++ {
		pairs := r.PerExp[e]
		if len(pairs) == 0 {
			continue
		}
		n := len(pairs)
		toks := make([]int, n)
		for i, p := range pairs {
			toks[i] = p / m.TopK
		}
		xe := gatherRows(x.Data, h, toks)
		ye, hg, hu := expertFwd(m.Gate[e], m.Up[e], m.Down[e], xe, n, h, m.Inter)
		dye := make([]float32, n*h)
		for i, p := range pairs {
			do := dOut.Data[toks[i]*h : (toks[i]+1)*h]
			if !m.RouterStopGrad {
				dw[p] = dot(do, ye[i*h:(i+1)*h])
			}
			for j := 0; j < h; j++ {
				dye[i*h+j] = r.Weight[p] * do[j]
			}
		}
		dxe := m.expertBwd(m.Gate[e], m.Up[e], m.Down[e], dye, hg, hu, n, h, m.Inter)
		for i := range toks {
			axpy(1, dxe[i*h:(i+1)*h], dx.Data[toks[i]*h:(toks[i]+1)*h])
		}
	}
	if m.SharedGate != nil {
		si := m.SharedGate.Out()
		_, hg, hu := expertFwd(m.SharedGate, m.SharedUp, m.SharedDown, x.Data, t, h, si)
		axpy(1, m.expertBwd(m.SharedGate, m.SharedUp, m.SharedDown, dOut.Data, hg, hu, t, h, si), dx.Data)
	}
	if !m.RouterStopGrad {
		axpy(1, m.routerBack(r, dw, t), dx.Data)
	}
	return []*tensor.T{dx}
}

// expertBwd returns dx for the rows given dy (the gradient of the expert output) and the saved pre-activations.
func (m *MoE) expertBwd(g, u, d Weight, dy, hg, hu []float32, rows, hidden, inter int) []float32 {
	da := make([]float32, rows*inter)
	d.MulBack(dy, rows, da)
	dhg, dhu := make([]float32, rows*inter), make([]float32, rows*inter)
	for i := range da {
		dhg[i] = da[i] * hu[i] * siluGrad(hg[i])
		dhu[i] = da[i] * silu(hg[i])
	}
	dx := make([]float32, rows*hidden)
	g.MulBack(dhg, rows, dx)
	dx2 := make([]float32, rows*hidden)
	u.MulBack(dhu, rows, dx2)
	axpy(1, dx2, dx)
	return dx
}

// routerBack turns d loss / d combination weight into dx through the routing weights and the router matrix.
func (m *MoE) routerBack(r *Route, dw []float32, t int) []float32 {
	dx := make([]float32, t*m.Hidden)
	m.Router.MulBack(m.routerDlogit(r, dw, t), t, dx)
	return dx
}

// routerDlogit is d loss / d router logits given d loss / d combination weight (the discrete selection carries no gradient).
func (m *MoE) routerDlogit(r *Route, dw []float32, t int) []float32 {
	ne, k := m.NExperts, m.TopK
	dlogit := make([]float32, t*ne)
	sc := m.scale()
	for tok := 0; tok < t; tok++ {
		// d loss / d score_j of the selected experts
		ds := make([]float32, k)
		for j := 0; j < k; j++ {
			p := tok*k + j
			if m.Renorm {
				// w_i = sc * s_i / Z, dw_i/ds_j = sc*(delta_ij/Z - s_i/Z^2)
				z := r.Total[tok]
				var cross float32
				for i := 0; i < k; i++ {
					cross += dw[tok*k+i] * r.Score[tok*k+i]
				}
				ds[j] = sc * (dw[p]/z - cross/(z*z))
			} else {
				ds[j] = sc * dw[p]
			}
		}
		if m.Sigmoid {
			for j := 0; j < k; j++ {
				s := r.Score[tok*k+j]
				dlogit[tok*ne+r.Expert[tok*k+j]] = ds[j] * s * (1 - s)
			}
		} else {
			// softmax over all experts: score_j = p_j; dp_j/dlogit_l = p_j (delta_jl - p_l)
			var acc float32
			for j := 0; j < k; j++ {
				acc += ds[j] * r.Score[tok*k+j]
			}
			for j := 0; j < k; j++ {
				e := r.Expert[tok*k+j]
				dlogit[tok*ne+e] += r.Score[tok*k+j] * (ds[j] - acc)
			}
			// the unselected experts' logits also move the normaliser: d p_j / d logit_l (l unselected) = -p_j p_l
			row := r.Logits[tok*ne : (tok+1)*ne]
			var mx float32 = row[r.Expert[tok*k]]
			for _, v := range row {
				if v > mx {
					mx = v
				}
			}
			sel := map[int]bool{}
			for j := 0; j < k; j++ {
				sel[r.Expert[tok*k+j]] = true
			}
			for l := 0; l < ne; l++ {
				if sel[l] {
					continue
				}
				pl := float32(math.Exp(float64(row[l]-mx))) / r.SoftSum[tok]
				dlogit[tok*ne+l] = -pl * acc
			}
		}
	}
	return dlogit
}
