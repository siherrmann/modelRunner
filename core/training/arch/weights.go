package arch

import (
	"fmt"
	"math/rand"

	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// Weights is where a built graph gets its tensors from. Names follow GGUF
// (llama.cpp) conventions -- "token_embd.weight", "blk.3.attn_q.weight",
// "blk.3.attn_q_norm.weight", "output_norm.weight", "output.weight" -- so a
// GGUF-backed provider is a direct lookup and an adapter exported for a model
// is addressable by the same names.
type Weights interface {
	// Has reports whether a tensor exists.
	Has(name string) bool
	// Matrix returns a [out,in] projection as a Weight (possibly quantized).
	Matrix(name string, out, in int) (ops.Weight, error)
	// Rows returns an embedding table of rows x dim.
	Rows(name string, rows, dim int) (ops.RowSource, error)
	// Vector returns a small float parameter (norm scale, bias). def is the
	// value a freshly initialised provider should fill it with (1 for plain norm
	// scales, 0 for Gemma-style offset norms and biases).
	Vector(name string, n int, def float32) (*ops.Param, error)
}

// Random is a Weights provider that invents every tensor: for from-scratch toy
// models, gradient checks and the overfit smoke test. Tensors are cached by
// name, so a tied head and its embedding share one parameter.
type Random struct {
	Seed int64
	Std  float64 // matrix init stddev (default 0.2)
	// TrainBase marks every matrix and vector trainable (full training from
	// scratch). Otherwise only things the caller later marks (LoRA, ...) train.
	TrainBase bool
	// Noise perturbs vectors around their default so norm weights are not all
	// identical (a gradient check on all-ones weights hides transposition bugs).
	Noise float64

	rng   *rand.Rand
	dense map[string]*ops.Dense
	vecs  map[string]*ops.Param
}

func (r *Random) init() {
	if r.rng == nil {
		r.rng = rand.New(rand.NewSource(r.Seed)) // #nosec G404 -- seeded so that a run can be repeated, not security
		r.dense = map[string]*ops.Dense{}
		r.vecs = map[string]*ops.Param{}
		if r.Std == 0 {
			r.Std = 0.2
		}
	}
}

func (r *Random) Has(name string) bool {
	r.init()
	return true
}

func (r *Random) matrix(name string, out, in int) *ops.Dense {
	r.init()
	if d, ok := r.dense[name]; ok {
		return d
	}
	t := tensor.New(out, in)
	for i := range t.Data {
		t.Data[i] = float32(r.rng.NormFloat64() * r.Std)
	}
	d := ops.NewDense(&ops.Param{Name: name, W: t, Trainable: r.TrainBase})
	r.dense[name] = d
	return d
}

func (r *Random) Matrix(name string, out, in int) (ops.Weight, error) {
	d := r.matrix(name, out, in)
	if d.Out() != out || d.In() != in {
		return nil, fmt.Errorf("random weights: %q requested as %dx%d but created as %dx%d", name, out, in, d.Out(), d.In())
	}
	return d, nil
}

func (r *Random) Rows(name string, rows, dim int) (ops.RowSource, error) {
	d := r.matrix(name, rows, dim)
	return d, nil
}

func (r *Random) Vector(name string, n int, def float32) (*ops.Param, error) {
	r.init()
	if p, ok := r.vecs[name]; ok {
		return p, nil
	}
	t := tensor.New(n)
	for i := range t.Data {
		t.Data[i] = def + float32(r.rng.NormFloat64()*r.Noise)
	}
	p := &ops.Param{Name: name, W: t, Trainable: r.TrainBase}
	r.vecs[name] = p
	return p, nil
}
