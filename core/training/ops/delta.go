package ops

import (
	"math"

	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// GatedDeltaRule is the recurrent core of Qwen3.5 / Qwen3-Next linear-attention
// layers ("Gated DeltaNet"). Per value head vh (key head kh = vh % NK: the key
// heads are TILED over the value heads, not repeat-interleaved), with a state
// S in R^{D x D} indexed [i][c] (i: key dim, c: value dim), starting from zero:
//
//	g      = exp( softplus(alpha_t + dtBias[vh]) * A[vh] )     decay, A < 0
//	beta   = sigmoid(betaRaw_t)
//	Sd     = g * S_{t-1}
//	m_c    = sum_i Sd[i][c] k_i
//	e      = v - m
//	delta  = beta * e
//	S_t    = Sd + k (x) delta                                   S_t[i][c] = Sd[i][c] + k_i delta_c
//	o_c    = sum_i S_t[i][c] q_i
//
// q and k arrive already L2-normalised per head (and q scaled by 1/sqrt(D)); the
// gated output norm is the separate GatedRMSNorm op.
//
// Inputs: q [T,NK*D], k [T,NK*D], v [T,NV*D], betaRaw [T,NV], alphaRaw [T,NV].
// Output: o [T,NV*D].
//
// Backward (reverse over t, carrying dS = dL/dS_t; S_{t-1} comes from a state
// checkpoint every CheckpointEvery steps plus recomputation inside the chunk, so
// memory is O(T/C * D^2) per head instead of O(T * D^2)):
//
//	dS      += q (x) do                      dq_i = sum_c S_t[i][c] do_c
//	dk_i     = sum_c dS[i][c] delta_c        ddelta_c = sum_i dS[i][c] k_i
//	dbeta    = sum_c ddelta_c e_c            de = beta ddelta;  dv = de;  dm = -de
//	dSd      = dS + k (x) dm                 dk_i += sum_c Sd[i][c] dm_c
//	dg       = sum_ic dSd[i][c] S_{t-1}[i][c]
//	dS_{t-1} = g dSd
//	dsp      = dg g A    dA += dg g sp    dalpha = dsp sigmoid(alpha+dt)    ddt += dalpha
//	dbetaRaw = dbeta beta (1-beta)
//
// dq and dk of value heads that share a key head are summed (deterministically, in
// head order, after the parallel region).
type GatedDeltaRule struct {
	Name      string
	NV, NK, D int
	A, DtBias *Param // [NV]; A is the stored ssm_a (negative), not A_log
	// CheckpointEvery is the state checkpoint spacing (default 16).
	CheckpointEvery int
}

func (g *GatedDeltaRule) Kind() string { return "gated_delta_rule" }

func (g *GatedDeltaRule) Params() []*Param { return []*Param{g.A, g.DtBias} }

func (g *GatedDeltaRule) every() int {
	if g.CheckpointEvery > 0 {
		return g.CheckpointEvery
	}
	return 16
}

func sigmoid64(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

func softplus64(x float64) float64 {
	if x > 20 {
		return x
	}
	return math.Log1p(math.Exp(x))
}

// step holds the scalars of one (t, head).
type deltaStep struct {
	beta, sp, decay float64
}

func (g *GatedDeltaRule) scalars(betaRaw, alphaRaw float32, vh int) deltaStep {
	sp := softplus64(float64(alphaRaw) + float64(g.DtBias.W.Data[vh]))
	return deltaStep{
		beta:  sigmoid64(float64(betaRaw)),
		sp:    sp,
		decay: math.Exp(sp * float64(g.A.W.Data[vh])),
	}
}

// advance runs one forward step in place on S (len D*D), filling e (len D); returns delta.
func (g *GatedDeltaRule) advance(S []float32, k, v []float32, st deltaStep, m, delta []float32) {
	d := g.D
	dec := float32(st.decay)
	clear(m)
	for i := 0; i < d; i++ {
		axpy(dec*k[i], S[i*d:(i+1)*d], m) // m_c = sum_i g S[i][c] k_i
	}
	b := float32(st.beta)
	for c := 0; c < d; c++ {
		delta[c] = b * (v[c] - m[c])
	}
	for i := 0; i < d; i++ {
		row := S[i*d : (i+1)*d]
		ki := k[i]
		for c := range row {
			row[c] = row[c]*dec + ki*delta[c]
		}
	}
}

func (g *GatedDeltaRule) Forward(in []*tensor.T) (*tensor.T, any) {
	q, k, v, br, ar := in[0], in[1], in[2], in[3], in[4]
	T, d := q.Rows(), g.D
	out := tensor.New(T, g.NV*d)
	c := g.every()
	nck := (T + c - 1) / c
	ckpt := make([][]float32, g.NV) // ckpt[vh][ci] = state before step ci*c
	parallelFor(g.NV, func(lo, hi int) {
		S := make([]float32, d*d)
		m := make([]float32, d)
		delta := make([]float32, d)
		for vh := lo; vh < hi; vh++ {
			kh := vh % g.NK
			clear(S)
			ck := make([]float32, nck*d*d)
			for t := 0; t < T; t++ {
				if t%c == 0 {
					copy(ck[(t/c)*d*d:], S)
				}
				kt := k.Data[(t*g.NK+kh)*d : (t*g.NK+kh+1)*d]
				vt := v.Data[(t*g.NV+vh)*d : (t*g.NV+vh+1)*d]
				qt := q.Data[(t*g.NK+kh)*d : (t*g.NK+kh+1)*d]
				st := g.scalars(br.Data[t*g.NV+vh], ar.Data[t*g.NV+vh], vh)
				g.advance(S, kt, vt, st, m, delta)
				o := out.Data[(t*g.NV+vh)*d : (t*g.NV+vh+1)*d]
				for i := 0; i < d; i++ {
					axpy(qt[i], S[i*d:(i+1)*d], o)
				}
			}
			ckpt[vh] = ck
		}
	})
	return out, ckpt
}

func (g *GatedDeltaRule) Backward(bc *BackCtx, dO *tensor.T) []*tensor.T {
	q, k, v, br, ar := bc.In[0], bc.In[1], bc.In[2], bc.In[3], bc.In[4]
	ckpt := bc.Saved.([][]float32)
	T, d := q.Rows(), g.D
	c := g.every()
	nck := (T + c - 1) / c

	dv := tensor.New(T, g.NV*d)
	dbr, dar := tensor.New(T, g.NV), tensor.New(T, g.NV)
	// per value head private dq/dk, reduced into the shared key head afterwards
	dqh := make([][]float32, g.NV)
	dkh := make([][]float32, g.NV)
	dA := make([]float64, g.NV)
	dDt := make([]float64, g.NV)

	parallelFor(g.NV, func(lo, hi int) {
		dS := make([]float32, d*d)
		Sd := make([]float32, d*d)
		m, delta, e, dm, ddelta := make([]float32, d), make([]float32, d), make([]float32, d), make([]float32, d), make([]float32, d)
		chunk := make([][]float32, c+1) // chunk[j] = state before step c0+j; chunk[len] = state after
		for j := range chunk {
			chunk[j] = make([]float32, d*d)
		}
		for vh := lo; vh < hi; vh++ {
			kh := vh % g.NK
			dq := make([]float32, T*d)
			dk := make([]float32, T*d)
			clear(dS)
			for ci := nck - 1; ci >= 0; ci-- {
				c0 := ci * c
				c1 := min(T, c0+c)
				// replay the chunk forward, remembering the state before every step
				copy(chunk[0], ckpt[vh][ci*d*d:(ci+1)*d*d])
				for t := c0; t < c1; t++ {
					j := t - c0
					copy(chunk[j+1], chunk[j])
					kt := k.Data[(t*g.NK+kh)*d : (t*g.NK+kh+1)*d]
					vt := v.Data[(t*g.NV+vh)*d : (t*g.NV+vh+1)*d]
					st := g.scalars(br.Data[t*g.NV+vh], ar.Data[t*g.NV+vh], vh)
					g.advance(chunk[j+1], kt, vt, st, m, delta)
				}
				for t := c1 - 1; t >= c0; t-- {
					j := t - c0
					Sprev, Spost := chunk[j], chunk[j+1]
					kt := k.Data[(t*g.NK+kh)*d : (t*g.NK+kh+1)*d]
					qt := q.Data[(t*g.NK+kh)*d : (t*g.NK+kh+1)*d]
					vt := v.Data[(t*g.NV+vh)*d : (t*g.NV+vh+1)*d]
					do := dO.Data[(t*g.NV+vh)*d : (t*g.NV+vh+1)*d]
					st := g.scalars(br.Data[t*g.NV+vh], ar.Data[t*g.NV+vh], vh)
					dec, beta := float32(st.decay), float32(st.beta)

					// recompute m, e, delta from Sprev
					clear(m)
					for i := 0; i < d; i++ {
						axpy(dec*kt[i], Sprev[i*d:(i+1)*d], m)
					}
					for cc := 0; cc < d; cc++ {
						e[cc] = vt[cc] - m[cc]
						delta[cc] = beta * e[cc]
					}
					dqt := dq[t*d : (t+1)*d]
					dkt := dk[t*d : (t+1)*d]
					// output contribution
					for i := 0; i < d; i++ {
						row := dS[i*d : (i+1)*d]
						axpy(qt[i], do, row)
						dqt[i] += dot(Spost[i*d:(i+1)*d], do)
					}
					// through S_t = Sd + k (x) delta
					clear(ddelta)
					for i := 0; i < d; i++ {
						row := dS[i*d : (i+1)*d]
						dkt[i] += dot(row, delta)
						axpy(kt[i], row, ddelta)
					}
					var dbeta float32
					for cc := 0; cc < d; cc++ {
						dbeta += ddelta[cc] * e[cc]
						dm[cc] = -beta * ddelta[cc]
						dv.Data[(t*g.NV+vh)*d+cc] = beta * ddelta[cc]
					}
					// Sd = dec*Sprev ; dSd = dS + k (x) dm
					var dg float64
					for i := 0; i < d; i++ {
						sp := Sprev[i*d : (i+1)*d]
						sdr := Sd[i*d : (i+1)*d]
						row := dS[i*d : (i+1)*d]
						var dki float32
						for cc := 0; cc < d; cc++ {
							sdr[cc] = dec * sp[cc]
							dki += sdr[cc] * dm[cc]
							row[cc] += kt[i] * dm[cc] // row is now dSd
						}
						dkt[i] += dki
						dg += float64(dot(row, sp))
						for cc := range row {
							row[cc] *= dec // dS_{t-1} = g * dSd
						}
					}
					A := float64(g.A.W.Data[vh])
					dsp := dg * st.decay * A
					dA[vh] += dg * st.decay * st.sp
					araw := float64(ar.Data[t*g.NV+vh]) + float64(g.DtBias.W.Data[vh])
					dal := dsp * sigmoid64(araw)
					dar.Data[t*g.NV+vh] = float32(dal)
					dDt[vh] += dal
					dbr.Data[t*g.NV+vh] = dbeta * beta * (1 - beta)
				}
			}
			dqh[vh], dkh[vh] = dq, dk
		}
	})

	dq, dk := tensor.New(T, g.NK*d), tensor.New(T, g.NK*d)
	for vh := 0; vh < g.NV; vh++ {
		kh := vh % g.NK
		for t := 0; t < T; t++ {
			axpy(1, dqh[vh][t*d:(t+1)*d], dq.Data[(t*g.NK+kh)*d:(t*g.NK+kh+1)*d])
			axpy(1, dkh[vh][t*d:(t+1)*d], dk.Data[(t*g.NK+kh)*d:(t*g.NK+kh+1)*d])
		}
	}
	if g.A.Trainable {
		ga := g.A.EnsureGrad().Data
		for vh, v := range dA {
			ga[vh] += float32(v)
		}
	}
	if g.DtBias.Trainable {
		gd := g.DtBias.EnsureGrad().Data
		for vh, v := range dDt {
			gd[vh] += float32(v)
		}
	}
	return []*tensor.T{dq, dk, dv, dbr, dar}
}

// GatedRMSNorm is the output stage of a DeltaNet layer: per group of D elements
//
//	y = rmsnorm(o) * w * silu(z),   rmsnorm(o) = o * rsqrt(mean(o^2) + eps)
//
// Inputs: o [T, G*D], z [T, G*D]. Weight w [D] is shared by every group.
type GatedRMSNorm struct {
	Name   string
	D      int
	Eps    float32
	Weight *Param
}

func (n *GatedRMSNorm) Kind() string { return "gated_rmsnorm" }

func (n *GatedRMSNorm) Params() []*Param { return []*Param{n.Weight} }

func (n *GatedRMSNorm) Forward(in []*tensor.T) (*tensor.T, any) {
	o, z := in[0], in[1]
	groups := len(o.Data) / n.D
	y := tensor.New(o.Shape...)
	inv := make([]float32, groups)
	parallelFor(groups, func(lo, hi int) {
		for gi := lo; gi < hi; gi++ {
			or := o.Data[gi*n.D : (gi+1)*n.D]
			zr := z.Data[gi*n.D : (gi+1)*n.D]
			yr := y.Data[gi*n.D : (gi+1)*n.D]
			var ss float64
			for _, v := range or {
				ss += float64(v) * float64(v)
			}
			r := float32(1 / math.Sqrt(ss/float64(n.D)+float64(n.Eps)))
			inv[gi] = r
			for c := range or {
				yr[c] = or[c] * r * n.Weight.W.Data[c] * actFwd(ActSiLU, zr[c])
			}
		}
	})
	return y, inv
}

func (n *GatedRMSNorm) Backward(bc *BackCtx, dy *tensor.T) []*tensor.T {
	o, z := bc.In[0], bc.In[1]
	inv := bc.Saved.([]float32)
	groups := len(o.Data) / n.D
	do, dz := tensor.New(o.Shape...), tensor.New(z.Shape...)
	trainW := n.Weight.Trainable
	w := parallelWorkers(groups)
	partial := make([][]float32, w)
	parallelChunks(groups, w, func(idx, lo, hi int) {
		if trainW {
			partial[idx] = make([]float32, n.D)
		}
		du := make([]float32, n.D)
		for gi := lo; gi < hi; gi++ {
			or := o.Data[gi*n.D : (gi+1)*n.D]
			zr := z.Data[gi*n.D : (gi+1)*n.D]
			dyr := dy.Data[gi*n.D : (gi+1)*n.D]
			r := inv[gi]
			var sdu float64
			for c := range or {
				u := or[c] * r
				s := actFwd(ActSiLU, zr[c])
				w := n.Weight.W.Data[c]
				dz.Data[gi*n.D+c] = dyr[c] * u * w * actGrad(ActSiLU, zr[c])
				if trainW {
					partial[idx][c] += dyr[c] * u * s
				}
				du[c] = dyr[c] * w * s
				sdu += float64(du[c]) * float64(u)
			}
			mean := float32(sdu / float64(n.D))
			for c := range or {
				u := or[c] * r
				do.Data[gi*n.D+c] = r * (du[c] - u*mean)
			}
		}
	})
	if trainW {
		gw := n.Weight.EnsureGrad().Data
		for _, p := range partial {
			if p != nil {
				axpy(1, p, gw)
			}
		}
	}
	return []*tensor.T{do, dz}
}

// L2Norm normalises every group of Dim elements to unit length:
// y = x * rsqrt(sum(x^2) + Eps). Unlike RMSNorm it has no 1/N and no weight.
type L2Norm struct {
	Name string
	Dim  int
	Eps  float32
}

func (n *L2Norm) Kind() string     { return "l2norm" }
func (n *L2Norm) Params() []*Param { return nil }

func (n *L2Norm) Forward(in []*tensor.T) (*tensor.T, any) {
	x := in[0]
	groups := len(x.Data) / n.Dim
	y := tensor.New(x.Shape...)
	inv := make([]float32, groups)
	parallelFor(groups, func(lo, hi int) {
		for gi := lo; gi < hi; gi++ {
			xr := x.Data[gi*n.Dim : (gi+1)*n.Dim]
			var ss float64
			for _, v := range xr {
				ss += float64(v) * float64(v)
			}
			r := float32(1 / math.Sqrt(ss+float64(n.Eps)))
			inv[gi] = r
			for j, v := range xr {
				y.Data[gi*n.Dim+j] = v * r
			}
		}
	})
	return y, inv
}

func (n *L2Norm) Backward(bc *BackCtx, dy *tensor.T) []*tensor.T {
	x := bc.In[0]
	inv := bc.Saved.([]float32)
	groups := len(x.Data) / n.Dim
	dx := tensor.New(x.Shape...)
	parallelFor(groups, func(lo, hi int) {
		for gi := lo; gi < hi; gi++ {
			xr := x.Data[gi*n.Dim : (gi+1)*n.Dim]
			dyr := dy.Data[gi*n.Dim : (gi+1)*n.Dim]
			r := inv[gi]
			var s float64
			for j := range xr {
				s += float64(dyr[j]) * float64(xr[j]*r)
			}
			for j := range xr {
				dx.Data[gi*n.Dim+j] = r * (dyr[j] - xr[j]*r*float32(s))
			}
		}
	})
	return []*tensor.T{dx}
}
