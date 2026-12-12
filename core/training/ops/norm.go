package ops

import (
	"math"

	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// RMSNorm normalizes every contiguous group of Dim elements:
//
//	y = x * rsqrt(mean(x^2) + Eps) * (Scale + Offset)
//
// Dim is the group width, not the tensor width: applied to a [T, nHeads*hd]
// tensor with Dim=hd it is a per-head QK-norm, applied with Dim=hidden it is
// the ordinary layer norm. Weight nil means an unscaled norm (Gemma's value
// norm). Offset=1 is Gemma's (1+w) convention; LLaMA/Qwen use 0.
type RMSNorm struct {
	Name   string
	Dim    int
	Eps    float32
	Weight *Param // [Dim] or nil
	Offset float32
}

func (n *RMSNorm) Kind() string { return "rmsnorm" }

func (n *RMSNorm) Params() []*Param {
	if n.Weight == nil {
		return nil
	}
	return []*Param{n.Weight}
}

func (n *RMSNorm) scale(j int) float32 {
	if n.Weight == nil {
		return 1
	}
	return n.Weight.W.Data[j] + n.Offset
}

func (n *RMSNorm) Forward(in []*tensor.T) (*tensor.T, any) {
	x := in[0]
	groups := len(x.Data) / n.Dim
	y := tensor.New(x.Shape...)
	inv := make([]float32, groups)
	parallelFor(groups, func(lo, hi int) {
		for g := lo; g < hi; g++ {
			xr := x.Data[g*n.Dim : (g+1)*n.Dim]
			yr := y.Data[g*n.Dim : (g+1)*n.Dim]
			var ss float64
			for _, v := range xr {
				ss += float64(v) * float64(v)
			}
			r := float32(1 / math.Sqrt(ss/float64(n.Dim)+float64(n.Eps)))
			inv[g] = r
			for j, v := range xr {
				yr[j] = v * r * n.scale(j)
			}
		}
	})
	return y, inv
}

func (n *RMSNorm) Backward(bc *BackCtx, dy *tensor.T) []*tensor.T {
	x := bc.In[0]
	inv := bc.Saved.([]float32)
	groups := len(x.Data) / n.Dim
	var dx *tensor.T
	if bc.Need(0) {
		dx = tensor.New(x.Shape...)
	}
	trainW := n.Weight != nil && n.Weight.Trainable
	var gw []float32
	if trainW {
		gw = n.Weight.EnsureGrad().Data
	}
	// The weight gradient sums across groups, so give each worker its own
	// partial and reduce -- no shared writes.
	w := parallelWorkers(groups)
	partial := make([][]float32, w)
	parallelChunks(groups, w, func(idx, lo, hi int) {
		if trainW {
			partial[idx] = make([]float32, n.Dim)
		}
		for g := lo; g < hi; g++ {
			xr := x.Data[g*n.Dim : (g+1)*n.Dim]
			dyr := dy.Data[g*n.Dim : (g+1)*n.Dim]
			r := inv[g]
			if trainW {
				p := partial[idx]
				for j := range xr {
					p[j] += dyr[j] * xr[j] * r
				}
			}
			if dx != nil {
				// dx = r*g - r^3/N * x * sum(g*x), g = dy * scale
				var sgx float64
				for j := range xr {
					sgx += float64(dyr[j]) * float64(n.scale(j)) * float64(xr[j])
				}
				coef := float32(sgx) * r * r * r / float32(n.Dim)
				dxr := dx.Data[g*n.Dim : (g+1)*n.Dim]
				for j := range xr {
					dxr[j] = dyr[j]*n.scale(j)*r - coef*xr[j]
				}
			}
		}
	})
	if trainW {
		for _, p := range partial {
			if p != nil {
				axpy(1, p, gw)
			}
		}
	}
	return []*tensor.T{dx}
}

// LayerNorm is the mean-centred norm used by GPT-2/Phi/BERT-style models:
// y = (x-mean)*rsqrt(var+Eps)*W + B over groups of Dim.
type LayerNorm struct {
	Name         string
	Dim          int
	Eps          float32
	Weight, Bias *Param // either may be nil
}

func (n *LayerNorm) Kind() string { return "layernorm" }

func (n *LayerNorm) Params() []*Param {
	var ps []*Param
	if n.Weight != nil {
		ps = append(ps, n.Weight)
	}
	if n.Bias != nil {
		ps = append(ps, n.Bias)
	}
	return ps
}

type lnSaved struct{ mean, inv []float32 }

func (n *LayerNorm) Forward(in []*tensor.T) (*tensor.T, any) {
	x := in[0]
	groups := len(x.Data) / n.Dim
	y := tensor.New(x.Shape...)
	sv := &lnSaved{mean: make([]float32, groups), inv: make([]float32, groups)}
	for g := 0; g < groups; g++ {
		xr := x.Data[g*n.Dim : (g+1)*n.Dim]
		var mu float64
		for _, v := range xr {
			mu += float64(v)
		}
		mu /= float64(n.Dim)
		var vr float64
		for _, v := range xr {
			d := float64(v) - mu
			vr += d * d
		}
		vr /= float64(n.Dim)
		r := float32(1 / math.Sqrt(vr+float64(n.Eps)))
		sv.mean[g], sv.inv[g] = float32(mu), r
		yr := y.Data[g*n.Dim : (g+1)*n.Dim]
		for j, v := range xr {
			h := (v - float32(mu)) * r
			if n.Weight != nil {
				h *= n.Weight.W.Data[j]
			}
			if n.Bias != nil {
				h += n.Bias.W.Data[j]
			}
			yr[j] = h
		}
	}
	return y, sv
}

func (n *LayerNorm) Backward(bc *BackCtx, dy *tensor.T) []*tensor.T {
	x := bc.In[0]
	sv := bc.Saved.(*lnSaved)
	groups := len(x.Data) / n.Dim
	var dx *tensor.T
	if bc.Need(0) {
		dx = tensor.New(x.Shape...)
	}
	for g := 0; g < groups; g++ {
		xr := x.Data[g*n.Dim : (g+1)*n.Dim]
		dyr := dy.Data[g*n.Dim : (g+1)*n.Dim]
		mu, r := sv.mean[g], sv.inv[g]
		var s1, s2 float64 // sum(gh), sum(gh*xhat), gh = dy*W
		for j := range xr {
			gh := dyr[j]
			if n.Weight != nil {
				gh *= n.Weight.W.Data[j]
			}
			xh := (xr[j] - mu) * r
			s1 += float64(gh)
			s2 += float64(gh) * float64(xh)
			if n.Weight != nil && n.Weight.Trainable {
				n.Weight.EnsureGrad().Data[j] += dyr[j] * xh
			}
			if n.Bias != nil && n.Bias.Trainable {
				n.Bias.EnsureGrad().Data[j] += dyr[j]
			}
		}
		if dx != nil {
			dxr := dx.Data[g*n.Dim : (g+1)*n.Dim]
			nf := float64(n.Dim)
			for j := range xr {
				gh := dyr[j]
				if n.Weight != nil {
					gh *= n.Weight.W.Data[j]
				}
				xh := float64(xr[j]-mu) * float64(r)
				dxr[j] = float32(float64(r) * (float64(gh) - s1/nf - xh*s2/nf))
			}
		}
	}
	return []*tensor.T{dx}
}
