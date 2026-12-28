package weights_test

import (
	"bytes"
	"encoding/binary"
	"math"
	"math/rand"
	"os"
	"path/filepath"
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
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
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

// f32le encodes values as little-endian float32, the layout of an unquantized tensor.
func f32le(v ...float32) []byte {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(x))
	}
	return b
}

// checkpoint wraps an in-memory GGUF of the given tensors.
func checkpoint(t *testing.T, meta weightstest.Meta, ts ...weightstest.Tensor) *weights.GGUF {
	t.Helper()
	r, err := gguf.ParseBytes(weightstest.WriteGGUF(meta.KVs(), ts))
	require.NoError(t, err)
	return weights.FromReader(r)
}

func TestOpen(t *testing.T) {
	_, _, image := weightstest.Fixture(t, weightstest.Quants[0], 9)
	t.Run("opens a file and closes it", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "m.gguf")
		require.NoError(t, os.WriteFile(p, image, 0o600))
		g, err := weights.Open(p)
		require.NoError(t, err)
		assert.True(t, g.Has("token_embd.weight"))
		assert.NoError(t, g.Close())
	})
	t.Run("names a file that does not exist", func(t *testing.T) {
		_, err := weights.Open(filepath.Join(t.TempDir(), "absent.gguf"))
		assert.ErrorContains(t, err, "absent.gguf")
	})
	t.Run("rejects a file that is no GGUF", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "bad.gguf")
		require.NoError(t, os.WriteFile(p, bytes.Repeat([]byte("nope"), 32), 0o600))
		_, err := weights.Open(p)
		assert.ErrorContains(t, err, "bad.gguf")
	})
}

func TestGGUF_Has(t *testing.T) {
	t.Run("tells present and absent tensors apart", func(t *testing.T) {
		g := checkpoint(t, nil, weightstest.Tensor{Name: "a", Dims: []uint64{1}, Data: f32le(1)})
		assert.True(t, g.Has("a"))
		assert.False(t, g.Has("b"))
	})
}

func TestGGUF_Spec(t *testing.T) {
	meta := weightstest.Meta{
		"general.architecture": "llama", "llama.block_count": 1, "llama.embedding_length": 4,
		"llama.feed_forward_length": 8, "llama.attention.head_count": 2,
	}
	t.Run("takes the vocabulary from the embedding rows", func(t *testing.T) {
		s, err := checkpoint(t, meta, weightstest.Tensor{Name: "token_embd.weight", Dims: []uint64{4, 3}, Data: f32le(make([]float32, 12)...)}).Spec()
		require.NoError(t, err)
		assert.Equal(t, 3, s.Vocab)
		assert.Equal(t, 4, s.Hidden)
		assert.Equal(t, 2, s.HeadDim)
	})
	t.Run("needs an embedding table", func(t *testing.T) {
		_, err := checkpoint(t, meta).Spec()
		assert.ErrorContains(t, err, "no 2-D token_embd.weight")
	})
	t.Run("rejects an embedding of one dimension", func(t *testing.T) {
		_, err := checkpoint(t, meta, weightstest.Tensor{Name: "token_embd.weight", Dims: []uint64{4}, Data: f32le(1, 2, 3, 4)}).Spec()
		assert.ErrorContains(t, err, "no 2-D token_embd.weight")
	})
}

func TestSpecOf(t *testing.T) {
	t.Run("reports broken Hadamard metadata", func(t *testing.T) {
		g := checkpoint(t, weightstest.Meta{"general.architecture": "llama", "prism.hadamard.block_size": 8, "prism.hadamard.transform": "dct"})
		_, err := weights.SpecOf(g.R, 8)
		assert.ErrorContains(t, err, `unsupported transform "dct"`)
	})
	t.Run("reports an architecture without a preset", func(t *testing.T) {
		_, err := weights.SpecOf(checkpoint(t, weightstest.Meta{"general.architecture": "martian"}).R, 8)
		assert.ErrorContains(t, err, `no preset for architecture "martian"`)
	})
}

func TestGGUF_Matrix(t *testing.T) {
	g := checkpoint(t, nil,
		weightstest.Tensor{Name: "f32", Dims: []uint64{3, 2}, Data: f32le(1, 2, 3, 4, 5, 6)},
		weightstest.Tensor{Name: "split block", Dims: []uint64{8, 12}, Typ: 8, Data: make([]byte, 3*34)},
		weightstest.Tensor{Name: "q2_k", Dims: []uint64{256, 1}, Typ: 10, Data: make([]byte, 84)},
	)
	t.Run("serves rows of output features", func(t *testing.T) {
		w, err := g.Matrix("f32", 2, 3)
		require.NoError(t, err)
		require.Equal(t, []int{2, 3}, []int{w.Out(), w.In()})
		y := make([]float32, 2)
		w.MulT([]float32{1, 10, 100}, 1, y)
		assert.Equal(t, []float32{321, 654}, y)
	})
	t.Run("rejects rows that are no whole blocks", func(t *testing.T) {
		_, err := g.Matrix("split block", 12, 8)
		assert.ErrorContains(t, err, "102 bytes do not split into 12 rows")
	})
	t.Run("rejects a quantization it cannot decode", func(t *testing.T) {
		_, err := g.Matrix("q2_k", 1, 256)
		assert.ErrorContains(t, err, "unsupported quantization type 10")
	})
}

func TestGGUF_Vector(t *testing.T) {
	g := checkpoint(t, nil,
		weightstest.Tensor{Name: "v", Dims: []uint64{3}, Data: f32le(1, 2, 3)},
		weightstest.Tensor{Name: "q2_k", Dims: []uint64{256}, Typ: 10, Data: make([]byte, 84)},
	)
	t.Run("returns the stored values as a frozen parameter", func(t *testing.T) {
		p, err := g.Vector("v", 3, 1)
		require.NoError(t, err)
		assert.Equal(t, "v", p.Name)
		assert.Equal(t, []float32{1, 2, 3}, p.W.Data)
		assert.False(t, p.Trainable)
	})
	t.Run("does not invent an absent vector", func(t *testing.T) {
		_, err := g.Vector("w", 3, 1)
		assert.ErrorContains(t, err, `"w" not in checkpoint`)
	})
	t.Run("rejects a quantization it cannot decode", func(t *testing.T) {
		_, err := g.Vector("q2_k", 256, 1)
		assert.ErrorContains(t, err, "unsupported quantization type 10")
	})
}

func TestNewQWeight(t *testing.T) {
	t.Run("wraps raw bytes", func(t *testing.T) {
		raw := f32le(1, 2, 3, 4)
		w, err := weights.NewQWeight("w", raw, 0, 2, 2)
		require.NoError(t, err)
		data, typ := w.Raw()
		assert.Equal(t, raw, data)
		assert.Equal(t, uint32(0), typ)
		assert.Equal(t, []int{2, 2, 2, 2}, []int{w.Out(), w.In(), w.Rows(), w.Dim()})
	})
	for name, c := range map[string]struct {
		data []byte
		typ  uint32
		out  int
		want string
	}{
		"rejects a matrix without rows":           {f32le(1), 0, 0, "do not split into 0 rows"},
		"rejects bytes that do not split":         {make([]byte, 7), 0, 2, "7 bytes do not split into 2 rows"},
		"rejects an unknown type":                 {make([]byte, 8), 999, 2, "unsupported quantization type 999"},
		"rejects rows shorter than the row width": {make([]byte, 8), 0, 2, "size mismatch"},
	} {
		t.Run(name, func(t *testing.T) {
			_, err := weights.NewQWeight("w", c.data, c.typ, c.out, 2)
			assert.ErrorContains(t, err, c.want)
		})
	}
}

func TestQWeight_Row(t *testing.T) {
	t.Run("decodes one row", func(t *testing.T) {
		w, err := weights.NewQWeight("w", f32le(1, 2, 3, 4, 5, 6), 0, 3, 2)
		require.NoError(t, err)
		row := make([]float32, 2)
		w.Row(2, row)
		assert.Equal(t, []float32{5, 6}, row)
	})
}

// wideWeight is a matrix of 5 rows so wide that the products decode it in two chunks (4 rows and 1 row); element [r,c] is
// (r+1)*(c%3-1).
func wideWeight(t *testing.T) *weights.QWeight {
	t.Helper()
	const in = 1 << 20
	v := make([]float32, 5*in)
	for r := 0; r < 5; r++ {
		for c := 0; c < in; c++ {
			v[r*in+c] = float32((r + 1) * (c%3 - 1))
		}
	}
	w, err := weights.NewQWeight("wide", f32le(v...), 0, 5, in)
	require.NoError(t, err)
	return w
}

func TestQWeight_MulT(t *testing.T) {
	t.Run("a product over several chunks fills every output column", func(t *testing.T) {
		w := wideWeight(t)
		x := make([]float32, 2*w.In())
		x[0], x[5] = 3, 10      // columns with factor -1 and +1
		x[w.In()+w.In()-1] = -2 // last column of the second row: (2^20-1)%3 = 0, factor -1
		y := make([]float32, 10)
		w.MulT(x, 2, y)
		assert.Equal(t, []float32{7, 14, 21, 28, 35, 2, 4, 6, 8, 10}, y)
	})
}

func TestQWeight_MulBack(t *testing.T) {
	t.Run("a product over several chunks adds every row", func(t *testing.T) {
		w := wideWeight(t)
		dx := make([]float32, w.In())
		dx[0], dx[1] = 99, 99 // must be overwritten
		w.MulBack([]float32{1, 0, 0, 2, 4}, 1, dx)
		// 1*1 + 2*4 + 4*5 = 29 times the column factor
		assert.Equal(t, []float32{-29, 0, 29, -29}, dx[:4])
		assert.Equal(t, float32(-29), dx[w.In()-1])
	})
}

func TestGGUF_ExpertStack(t *testing.T) {
	raw := f32le(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
	g := checkpoint(t, nil,
		weightstest.Tensor{Name: "exps", Dims: []uint64{3, 2, 2}, Data: raw},
		weightstest.Tensor{Name: "split block", Dims: []uint64{8, 3, 4}, Typ: 8, Data: make([]byte, 3*34)},
	)
	t.Run("describes the stack without decoding it", func(t *testing.T) {
		st, err := g.ExpertStack("exps", 2, 2, 3)
		require.NoError(t, err)
		assert.Equal(t, &weights.ExpertStack{Raw: raw, N: 2, Out: 2, In: 3, BytesPerExp: 24}, st)
	})
	for name, c := range map[string]struct {
		tensor     string
		n, out, in int
		want       string
	}{
		"reports an absent stack":               {"none", 2, 2, 3, "not in checkpoint"},
		"rejects another number of experts":     {"exps", 3, 2, 3, "want [3 2 3]"},
		"rejects a transposed expert":           {"exps", 2, 3, 2, "want [2 3 2]"},
		"rejects rows that are no whole blocks": {"split block", 4, 3, 8, "do not split into 4 experts of 3 rows"},
	} {
		t.Run(name, func(t *testing.T) {
			_, err := g.ExpertStack(c.tensor, c.n, c.out, c.in)
			assert.ErrorContains(t, err, c.want)
		})
	}
}

func TestGGUF_Experts(t *testing.T) {
	g := checkpoint(t, nil,
		weightstest.Tensor{Name: "exps", Dims: []uint64{3, 2, 2}, Data: f32le(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)},
		weightstest.Tensor{Name: "q2_k", Dims: []uint64{256, 1, 2}, Typ: 10, Data: make([]byte, 168)},
	)
	t.Run("every expert multiplies with its own slice of the stack", func(t *testing.T) {
		ws, err := g.Experts("exps", 2, 2, 3)
		require.NoError(t, err)
		require.Len(t, ws, 2)
		x := []float32{1, 10, 100}
		y0, y1 := make([]float32, 2), make([]float32, 2)
		ws[0].MulT(x, 1, y0)
		ws[1].MulT(x, 1, y1)
		assert.Equal(t, []float32{321, 654}, y0)
		assert.Equal(t, []float32{987, 1320}, y1)
	})
	t.Run("reports an absent stack", func(t *testing.T) {
		_, err := g.Experts("none", 2, 2, 3)
		assert.ErrorContains(t, err, "not in checkpoint")
	})
	t.Run("rejects a quantization it cannot decode", func(t *testing.T) {
		_, err := g.Experts("q2_k", 2, 1, 256)
		assert.ErrorContains(t, err, "unsupported quantization type 10")
	})
}
