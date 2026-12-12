package graphs

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	ggraph "github.com/siherrmann/gpuer/core/engine/graph"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
)

func fakeT5Spec() T5Spec {
	return T5Spec{Layers: 2, Dim: 64, Heads: 4, HeadDim: 16, FF: 128, Eps: 1e-6}
}

func TestT5Spec_Inner(t *testing.T) {
	assert.Equal(t, 64, fakeT5Spec().Inner())
	assert.Equal(t, 4096, T5Spec{Heads: 64, HeadDim: 64}.Inner())
}

func TestT5Spec_Validate(t *testing.T) {
	assert.NoError(t, fakeT5Spec().Validate())
	for _, mutate := range []func(*T5Spec){
		func(s *T5Spec) { s.Layers = 0 },
		func(s *T5Spec) { s.Dim = 0 },
		func(s *T5Spec) { s.Heads = 0 },
		func(s *T5Spec) { s.HeadDim = 0 },
		func(s *T5Spec) { s.FF = 0 },
		func(s *T5Spec) { s.Eps = 0 },
	} {
		s := fakeT5Spec()
		mutate(&s)
		assert.Error(t, s.Validate())
	}
}

func TestBuilder_BuildT5Encoder(t *testing.T) {
	s := fakeT5Spec()
	const seq = 12

	t.Run("every layer is norm, attention with the shared bias, norm, gated GELU feed-forward", func(t *testing.T) {
		w := fakeT5Weights(t, s, gprogram.QUANT_Q_4_0)
		prog, g, h := runBuild(t, func(bg *Builder) *T5Handles {
			hh, err := bg.BuildT5Encoder(w, s, seq)
			require.NoError(t, err)
			return hh
		})
		ops := prog.Ops()
		assert.Equal(t, 2*s.Layers+1, countOp(ops, gprogram.OP_RMS_NORM), "two norms per layer and the final norm")
		assert.Equal(t, s.Layers, countOp(ops, gprogram.OP_GE_GLU), "the gated GELU of the feed-forward")
		assert.Equal(t, s.Layers*s.Heads, countOp(ops, gprogram.OP_ELEMENTWISE_ADD)-2*s.Layers, "one bias add per head and layer (the residual adds are the other two per layer)")
		assert.Equal(t, s.Layers*s.Heads, countOp(ops, gprogram.OP_SOFTMAX_ROWS))
		assert.Equal(t, s.Layers*(7+2*s.Heads), countOp(ops, gprogram.OP_DENSE_GEMM), "q k v o gate up down plus two matmuls per head")
		for _, op := range ops {
			if gprogram.VMOpCode(op.OpCode) == gprogram.OP_SOFTMAX_ROWS {
				assert.Equal(t, float32(1), op.ScalarParam1, "T5 does not scale the scores")
			}
		}
		assert.Equal(t, g.P.Offset(h.Embeddings), ops[0].InAOffset, "the first op norms the embeddings")
		assert.Equal(t, g.P.Offset(h.Out), ops[len(ops)-1].OutOffset, "the final norm writes the output")
		assert.Equal(t, uint32(rmsNormPlain), ops[0].Flags&0xFF)
		assert.NotEqual(t, ggraph.INVALID_TENSOR, h.Bias)
	})

	t.Run("a spec that does not validate is rejected", func(t *testing.T) {
		bad := s
		bad.Eps = 0
		_, err := NewBuilder().BuildT5Encoder(fakeT5Weights(t, s, gprogram.QUANT_Q_4_0), bad, seq)
		assert.Error(t, err)
	})

	t.Run("the number of layers of weights must match the spec", func(t *testing.T) {
		w := fakeT5Weights(t, s, gprogram.QUANT_Q_4_0)
		w.Layers = w.Layers[:1]
		_, err := NewBuilder().BuildT5Encoder(w, s, seq)
		assert.ErrorContains(t, err, "1 layers of weights for a 2-layer spec")
		_, err = NewBuilder().BuildT5Encoder(nil, s, seq)
		assert.ErrorContains(t, err, "0 layers of weights")
	})

	t.Run("an empty sequence is rejected", func(t *testing.T) {
		_, err := NewBuilder().BuildT5Encoder(fakeT5Weights(t, s, gprogram.QUANT_Q_4_0), s, 0)
		assert.ErrorContains(t, err, "0 tokens")
	})

	t.Run("a missing weight is reported by name", func(t *testing.T) {
		w := fakeT5Weights(t, s, gprogram.QUANT_Q_4_0)
		w.Layers[1].Gate = Linear{}
		g := NewBuilder()
		_, err := g.BuildT5Encoder(w, s, seq)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "t5.l1.gate.w: weight is missing")
	})

	t.Run("a missing norm scale is reported by name", func(t *testing.T) {
		w := fakeT5Weights(t, s, gprogram.QUANT_Q_4_0)
		w.FinalNorm = nil
		_, err := NewBuilder().BuildT5Encoder(w, s, seq)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "t5.final_norm.scale: weight is missing")
	})

	t.Run("a weight of the wrong size is reported", func(t *testing.T) {
		w := fakeT5Weights(t, s, gprogram.QUANT_Q_4_0)
		w.Layers[0].Dn.W.Quant = gprogram.QUANT_Q_8_0
		_, err := NewBuilder().BuildT5Encoder(w, s, seq)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "t5.l0.down")
	})
}
