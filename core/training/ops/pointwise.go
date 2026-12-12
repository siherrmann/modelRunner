package ops

import (
	"fmt"
	"math"

	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// ActKind selects a pointwise nonlinearity.
type ActKind string

const (
	ActSiLU     ActKind = "silu"
	ActGELU     ActKind = "gelu"      // exact erf form
	ActGELUTanh ActKind = "gelu_tanh" // tanh approximation (Gemma's "gelu_pytorch_tanh")
	ActReLU     ActKind = "relu"
	ActSigmoid  ActKind = "sigmoid"
)

func actFwd(k ActKind, x float32) float32 {
	xf := float64(x)
	switch k {
	case ActSiLU:
		return float32(xf / (1 + math.Exp(-xf)))
	case ActGELU:
		return float32(0.5 * xf * (1 + math.Erf(xf/math.Sqrt2)))
	case ActGELUTanh:
		u := math.Sqrt(2/math.Pi) * (xf + 0.044715*xf*xf*xf)
		return float32(0.5 * xf * (1 + math.Tanh(u)))
	case ActSigmoid:
		return float32(1 / (1 + math.Exp(-xf)))
	case ActReLU:
		if x > 0 {
			return x
		}
		return 0
	}
	panic(fmt.Sprintf("ops: unknown activation %q", k))
}

// actGrad is d act(x) / dx.
func actGrad(k ActKind, x float32) float32 {
	xf := float64(x)
	switch k {
	case ActSiLU:
		s := 1 / (1 + math.Exp(-xf))
		return float32(s * (1 + xf*(1-s)))
	case ActGELU:
		cdf := 0.5 * (1 + math.Erf(xf/math.Sqrt2))
		pdf := math.Exp(-0.5*xf*xf) / math.Sqrt(2*math.Pi)
		return float32(cdf + xf*pdf)
	case ActGELUTanh:
		c := math.Sqrt(2 / math.Pi)
		u := c * (xf + 0.044715*xf*xf*xf)
		th := math.Tanh(u)
		du := c * (1 + 3*0.044715*xf*xf)
		return float32(0.5*(1+th) + 0.5*xf*(1-th*th)*du)
	case ActSigmoid:
		s := 1 / (1 + math.Exp(-xf))
		return float32(s * (1 - s))
	case ActReLU:
		if x > 0 {
			return 1
		}
		return 0
	}
	panic(fmt.Sprintf("ops: unknown activation %q", k))
}

// Act applies a unary activation.
type Act struct {
	Name string
	Fn   ActKind
}

func (a *Act) Kind() string     { return "act" }
func (a *Act) Params() []*Param { return nil }

func (a *Act) Forward(in []*tensor.T) (*tensor.T, any) {
	y := tensor.New(in[0].Shape...)
	for i, v := range in[0].Data {
		y.Data[i] = actFwd(a.Fn, v)
	}
	return y, nil
}

func (a *Act) Backward(bc *BackCtx, dy *tensor.T) []*tensor.T {
	dx := tensor.New(dy.Shape...)
	for i, v := range bc.In[0].Data {
		dx.Data[i] = dy.Data[i] * actGrad(a.Fn, v)
	}
	return []*tensor.T{dx}
}

// GLU is the gated unit used by LLaMA/Qwen (SwiGLU: Act=silu) and Gemma
// (GeGLU: Act=gelu_tanh): out = act(gate) * up.
type GLU struct {
	Name string
	Act  ActKind
}

func (g *GLU) Kind() string     { return "glu" }
func (g *GLU) Params() []*Param { return nil }

func (g *GLU) Forward(in []*tensor.T) (*tensor.T, any) {
	gate, up := in[0], in[1]
	y := tensor.New(gate.Shape...)
	parallelFor(len(y.Data), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			y.Data[i] = actFwd(g.Act, gate.Data[i]) * up.Data[i]
		}
	})
	return y, nil
}

func (g *GLU) Backward(bc *BackCtx, dy *tensor.T) []*tensor.T {
	gate, up := bc.In[0], bc.In[1]
	dg, du := tensor.New(gate.Shape...), tensor.New(gate.Shape...)
	parallelFor(len(dy.Data), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			dg.Data[i] = dy.Data[i] * up.Data[i] * actGrad(g.Act, gate.Data[i])
			du.Data[i] = dy.Data[i] * actFwd(g.Act, gate.Data[i])
		}
	})
	return []*tensor.T{dg, du}
}

// Softcap is cap*tanh(x/cap), applied to logits (Gemma final-logit softcap).
type Softcap struct {
	Name string
	Cap  float32
}

func (s *Softcap) Kind() string     { return "softcap" }
func (s *Softcap) Params() []*Param { return nil }

func (s *Softcap) Forward(in []*tensor.T) (*tensor.T, any) {
	y := tensor.New(in[0].Shape...)
	for i, v := range in[0].Data {
		y.Data[i] = s.Cap * float32(math.Tanh(float64(v/s.Cap)))
	}
	return y, nil
}

func (s *Softcap) Backward(bc *BackCtx, dy *tensor.T) []*tensor.T {
	dx := tensor.New(dy.Shape...)
	for i, y := range bc.Out.Data {
		r := y / s.Cap
		dx.Data[i] = dy.Data[i] * (1 - r*r)
	}
	return []*tensor.T{dx}
}

// Add is the residual connection: out = sum of its inputs.
type Add struct{ Name string }

func (a *Add) Kind() string     { return "add" }
func (a *Add) Params() []*Param { return nil }

func (a *Add) Forward(in []*tensor.T) (*tensor.T, any) {
	y := in[0].Clone()
	for _, o := range in[1:] {
		y.AddInPlace(o)
	}
	return y, nil
}

func (a *Add) Backward(bc *BackCtx, dy *tensor.T) []*tensor.T {
	out := make([]*tensor.T, len(bc.In))
	for i := range out {
		if bc.Need(i) {
			out[i] = dy // shared on purpose: the executor never mutates a gradient it hands out
		}
	}
	return out
}

// Scale multiplies by a constant (Gemma's per-layer output scale, tied-embedding
// scaling).
type Scale struct {
	Name   string
	Factor float32
}

func (s *Scale) Kind() string     { return "scale" }
func (s *Scale) Params() []*Param { return nil }

func (s *Scale) Forward(in []*tensor.T) (*tensor.T, any) {
	y := tensor.New(in[0].Shape...)
	for i, v := range in[0].Data {
		y.Data[i] = v * s.Factor
	}
	return y, nil
}

func (s *Scale) Backward(bc *BackCtx, dy *tensor.T) []*tensor.T {
	dx := tensor.New(dy.Shape...)
	for i, v := range dy.Data {
		dx.Data[i] = v * s.Factor
	}
	return []*tensor.T{dx}
}

// Mul multiplies two tensors elementwise.
type Mul struct{ Name string }

func (m *Mul) Kind() string     { return "mul" }
func (m *Mul) Params() []*Param { return nil }

func (m *Mul) Forward(in []*tensor.T) (*tensor.T, any) {
	y := tensor.New(in[0].Shape...)
	for i := range y.Data {
		y.Data[i] = in[0].Data[i] * in[1].Data[i]
	}
	return y, nil
}

func (m *Mul) Backward(bc *BackCtx, dy *tensor.T) []*tensor.T {
	da, db := tensor.New(dy.Shape...), tensor.New(dy.Shape...)
	for i, g := range dy.Data {
		da.Data[i] = g * bc.In[1].Data[i]
		db.Data[i] = g * bc.In[0].Data[i]
	}
	return []*tensor.T{da, db}
}

// LastRow selects row Index (negative counts from the end) of a [T,D] tensor.
// Generation uses it to run the LM head on one position instead of T.
type LastRow struct {
	Name  string
	Index int
}

func (l *LastRow) Kind() string     { return "lastrow" }
func (l *LastRow) Params() []*Param { return nil }

func (l *LastRow) Forward(in []*tensor.T) (*tensor.T, any) {
	x := in[0]
	r := l.Index
	if r < 0 {
		r += x.Rows()
	}
	d := x.Cols()
	y := tensor.New(1, d)
	copy(y.Data, x.Data[r*d:(r+1)*d])
	return y, r
}

func (l *LastRow) Backward(bc *BackCtx, dy *tensor.T) []*tensor.T {
	x := bc.In[0]
	d := x.Cols()
	dx := tensor.New(x.Shape...)
	copy(dx.Data[bc.Saved.(int)*d:], dy.Data)
	return []*tensor.T{dx}
}

// SliceCols selects columns [Start, Start+Len) of a [T,D] tensor. Gemma's
// per-layer embeddings arrive as one [T, layers*pleDim] tensor that each layer
// reads a pleDim-wide slice of.
type SliceCols struct {
	Name       string
	Start, Len int
}

func (s *SliceCols) Kind() string     { return "slicecols" }
func (s *SliceCols) Params() []*Param { return nil }

func (s *SliceCols) Forward(in []*tensor.T) (*tensor.T, any) {
	x := in[0]
	d := x.Cols()
	y := tensor.New(x.Rows(), s.Len)
	for r := 0; r < x.Rows(); r++ {
		copy(y.Data[r*s.Len:(r+1)*s.Len], x.Data[r*d+s.Start:r*d+s.Start+s.Len])
	}
	return y, nil
}

func (s *SliceCols) Backward(bc *BackCtx, dy *tensor.T) []*tensor.T {
	x := bc.In[0]
	d := x.Cols()
	dx := tensor.New(x.Shape...)
	for r := 0; r < x.Rows(); r++ {
		copy(dx.Data[r*d+s.Start:r*d+s.Start+s.Len], dy.Data[r*s.Len:(r+1)*s.Len])
	}
	return []*tensor.T{dx}
}
