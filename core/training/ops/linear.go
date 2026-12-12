package ops

import (
	"fmt"

	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// Dense is a float32 Weight and RowSource backed by a Param. It is the
// reference implementation and what from-scratch toy models and tests use; a
// trainable Dense is also how full fine-tuning of one matrix works.
type Dense struct {
	P       *Param
	out, in int
}

// NewDense wraps a [out,in] Param.
func NewDense(p *Param) *Dense {
	if len(p.W.Shape) != 2 {
		panic(fmt.Sprintf("ops.NewDense %q: want 2-D weight, got %v", p.Name, p.W.Shape))
	}
	return &Dense{P: p, out: p.W.Shape[0], in: p.W.Shape[1]}
}

func (d *Dense) Out() int      { return d.out }
func (d *Dense) In() int       { return d.in }
func (d *Dense) Param() *Param { return d.P }
func (d *Dense) Rows() int     { return d.out }
func (d *Dense) Dim() int      { return d.in }

func (d *Dense) Row(i int, dst []float32) { copy(dst, d.P.W.Data[i*d.in:(i+1)*d.in]) }

func (d *Dense) MulT(x []float32, m int, y []float32) {
	GemmNT(y, x, d.P.W.Data, m, d.out, d.in, false)
}

func (d *Dense) MulBack(dy []float32, m int, dx []float32) {
	GemmNN(dx, dy, d.P.W.Data, m, d.in, d.out, false)
}

// LoRA is a low-rank update y += Scale * (x . A^T) . B^T with A [r,in] and
// B [out,r]. B starts at zero so a fresh adapter is an exact no-op.
type LoRA struct {
	A, B    *Param
	Scale   float32 // alpha / rank
	Enabled bool
}

// Rank is r.
func (l *LoRA) Rank() int { return l.A.W.Shape[0] }

// Linear computes y = x . W^T (+ bias) (+ LoRA). W is a frozen Weight (possibly
// quantized); the only things that train are the LoRA matrices, the bias and --
// if the Weight is a GradWeight with a trainable Param -- W itself.
type Linear struct {
	Name string
	W    Weight
	Bias *Param // optional, length Out
	LoRA *LoRA  // optional, attached by package lora
}

func (l *Linear) Kind() string { return "linear" }

func (l *Linear) Params() []*Param {
	var ps []*Param
	if gw, ok := l.W.(GradWeight); ok {
		ps = append(ps, gw.Param())
	}
	if l.Bias != nil {
		ps = append(ps, l.Bias)
	}
	if l.LoRA != nil {
		ps = append(ps, l.LoRA.A, l.LoRA.B)
	}
	return ps
}

type linearSaved struct {
	t []float32 // x . A^T, [m, r]
}

func (l *Linear) Forward(in []*tensor.T) (*tensor.T, any) {
	x := in[0]
	m := x.Rows()
	if x.Cols() != l.W.In() {
		panic(fmt.Sprintf("linear %q: input width %d, weight expects %d", l.Name, x.Cols(), l.W.In()))
	}
	y := tensor.New(m, l.W.Out())
	l.W.MulT(x.Data, m, y.Data)
	if l.Bias != nil {
		o := l.W.Out()
		for i := 0; i < m; i++ {
			axpy(1, l.Bias.W.Data, y.Data[i*o:(i+1)*o])
		}
	}
	var sv *linearSaved
	if l.LoRA != nil && l.LoRA.Enabled {
		r := l.LoRA.Rank()
		t := make([]float32, m*r)
		GemmNT(t, x.Data, l.LoRA.A.W.Data, m, r, l.W.In(), false)
		// y += Scale * t . B^T
		delta := make([]float32, m*l.W.Out())
		GemmNT(delta, t, l.LoRA.B.W.Data, m, l.W.Out(), r, false)
		axpy(l.LoRA.Scale, delta, y.Data)
		sv = &linearSaved{t: t}
	}
	return y, sv
}

func (l *Linear) Backward(bc *BackCtx, dy *tensor.T) []*tensor.T {
	x := bc.In[0]
	m := x.Rows()
	in, out := l.W.In(), l.W.Out()
	var dx *tensor.T
	if bc.Need(0) {
		dx = tensor.New(m, in)
		l.W.MulBack(dy.Data, m, dx.Data)
	}
	if gw, ok := l.W.(GradWeight); ok && gw.Param().Trainable {
		// dW[out,in] += dy^T . x
		GemmTN(gw.Param().EnsureGrad().Data, dy.Data, x.Data, out, in, m, true)
	}
	if l.Bias != nil && l.Bias.Trainable {
		g := l.Bias.EnsureGrad().Data
		for i := 0; i < m; i++ {
			axpy(1, dy.Data[i*out:(i+1)*out], g)
		}
	}
	if sv, _ := bc.Saved.(*linearSaved); sv != nil {
		lo := l.LoRA
		r := lo.Rank()
		if lo.B.Trainable {
			// dB[out,r] += Scale * dy^T . t
			gB := lo.B.EnsureGrad().Data
			tmp := make([]float32, out*r)
			GemmTN(tmp, dy.Data, sv.t, out, r, m, false)
			axpy(lo.Scale, tmp, gB)
		}
		// dt[m,r] = Scale * dy . B
		dt := make([]float32, m*r)
		GemmNN(dt, dy.Data, lo.B.W.Data, m, r, out, false)
		for i := range dt {
			dt[i] *= lo.Scale
		}
		if lo.A.Trainable {
			// dA[r,in] += dt^T . x
			GemmTN(lo.A.EnsureGrad().Data, dt, x.Data, r, in, m, true)
		}
		if dx != nil {
			// dx += dt . A
			GemmNN(dx.Data, dt, lo.A.W.Data, m, in, r, true)
		}
	}
	return []*tensor.T{dx}
}

// Embedding looks token ids up in a RowSource and multiplies by Scale (Gemma
// scales embeddings by sqrt(hidden); LLaMA-family models use 1).
type Embedding struct {
	Name  string
	Table RowSource
	Scale float32
}

func (e *Embedding) Kind() string { return "embedding" }

func (e *Embedding) Params() []*Param {
	if d, ok := e.Table.(*Dense); ok {
		return []*Param{d.P}
	}
	return nil
}

func (e *Embedding) Forward(in []*tensor.T) (*tensor.T, any) {
	ids := in[0].IDs
	dim := e.Table.Dim()
	out := tensor.New(len(ids), dim)
	scale := e.Scale
	if scale == 0 {
		scale = 1
	}
	parallelFor(len(ids), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			row := out.Data[i*dim : (i+1)*dim]
			e.Table.Row(int(ids[i]), row)
			if scale != 1 {
				for j := range row {
					row[j] *= scale
				}
			}
		}
	})
	return out, nil
}

func (e *Embedding) Backward(bc *BackCtx, dy *tensor.T) []*tensor.T {
	if d, ok := e.Table.(*Dense); ok && d.P.Trainable {
		g := d.P.EnsureGrad().Data
		dim := d.in
		scale := e.Scale
		if scale == 0 {
			scale = 1
		}
		for i, id := range bc.In[0].IDs {
			axpy(scale, dy.Data[i*dim:(i+1)*dim], g[int(id)*dim:(int(id)+1)*dim])
		}
	}
	return []*tensor.T{nil}
}
