package weights_test

import (
	"bytes"
	"math"
	"math/rand"
	"testing"

	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/training/arch"
	"github.com/siherrmann/modelrunner/core/training/data"
	"github.com/siherrmann/modelrunner/core/training/fit"
	"github.com/siherrmann/modelrunner/core/training/lora"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/optim"
	"github.com/siherrmann/modelrunner/core/training/weights"
	"github.com/siherrmann/modelrunner/core/training/weights/weightstest"
)

func examples(vocab int) []data.Example {
	rng := rand.New(rand.NewSource(4))
	out := make([]data.Example, 3)
	for i := range out {
		e := data.Example{Tokens: make([]int32, 8), Weights: make([]float32, 8)}
		for j := range e.Tokens {
			e.Tokens[j] = int32(rng.Intn(vocab))
			e.Weights[j] = 1
		}
		out[i] = e
	}
	return out
}

func TestGGUFMatchesDequantizedReference(t *testing.T) {
	for _, q := range weightstest.Quants {
		t.Run(q.Name, func(t *testing.T) {
			ref, refSpec, image := weightstest.Fixture(t, q, 9)
			r, err := gguf.ParseBytes(image)
			if err != nil {
				t.Fatal(err)
			}
			g := weights.FromReader(r)
			spec, err := g.Spec()
			if err != nil {
				t.Fatal(err)
			}
			if spec.Hidden != refSpec.Hidden || spec.Vocab != 32 || spec.Layers != 2 || spec.NKV != 2 || spec.HeadDim != q.Hidden/4 {
				t.Fatalf("spec from metadata: %+v", spec)
			}
			m, err := arch.Build(spec, g)
			if err != nil {
				t.Fatal(err)
			}
			ds := examples(spec.Vocab)
			want, _ := fit.Evaluate(ref, ds, 0)
			got, err := fit.Evaluate(m, ds, 0)
			if err != nil {
				t.Fatal(err)
			}
			if d := math.Abs(got.Loss - want.Loss); d > 1e-4 {
				t.Fatalf("loss from GGUF %.6f vs reference %.6f", got.Loss, want.Loss)
			}
		})
	}
}

// TestLoRAOnQuantizedBase: the adapter trains against the lazily dequantized
// base, and the mapped weights are never written.
func TestLoRAOnQuantizedBase(t *testing.T) {
	_, _, image := weightstest.Fixture(t, weightstest.Quants[0], 9)
	orig := append([]byte(nil), image...)
	r, _ := gguf.ParseBytes(image)
	g := weights.FromReader(r)
	spec, _ := g.Spec()
	m, err := arch.Build(spec, g)
	if err != nil {
		t.Fatal(err)
	}
	ad, err := lora.Apply(m, lora.Config{Rank: 4, Alpha: 8, Targets: []string{"attn_q", "attn_v", "ffn_down"}, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	ds := examples(spec.Vocab)
	before, _ := fit.Evaluate(m, ds, 0)
	tr := fit.New(m, ad.Params(), fit.Config{Schedule: optim.Constant(1e-2), BatchExamples: 3, Epochs: 40, ClipNorm: 1})
	if _, err := tr.Fit(t.Context(), ds); err != nil {
		t.Fatal(err)
	}
	after, _ := fit.Evaluate(m, ds, 0)
	t.Logf("quantized base + LoRA: loss %.3f -> %.3f", before.Loss, after.Loss)
	if after.Loss > before.Loss*0.6 {
		t.Fatalf("adapter did not learn on a quantized base: %.3f -> %.3f", before.Loss, after.Loss)
	}
	if !bytes.Equal(orig, image) {
		t.Fatal("training modified the mapped base weights")
	}
}

func TestLoaderRejectsWrongShapes(t *testing.T) {
	_, _, image := weightstest.Fixture(t, weightstest.Quants[0], 9)
	r, _ := gguf.ParseBytes(image)
	g := weights.FromReader(r)
	if _, err := g.Matrix("blk.0.attn_q.weight", 999, 32); err == nil {
		t.Fatal("a projection requested with the wrong shape must be rejected")
	}
	if _, err := g.Matrix("blk.0.nonexistent.weight", 32, 32); err == nil {
		t.Fatal("a missing tensor must be reported")
	}
	if _, err := g.Vector("blk.0.attn_norm.weight", 7, 1); err == nil {
		t.Fatal("a vector of the wrong length must be rejected")
	}
}

var _ ops.Weight = (*weights.QWeight)(nil)
