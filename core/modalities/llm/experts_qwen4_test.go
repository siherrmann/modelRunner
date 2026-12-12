package llm

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/formats"
)

func TestQwen4ExpertGeometry(t *testing.T) {
	t.Run("one Q4_1 matrix of FF x H values", func(t *testing.T) {
		f := newFakeQwen4Checkpoint()
		n, err := qwen4ExpertGeometry(f, f.cfg)
		require.NoError(t, err)
		assert.Equal(t, formats.Q4_1BytesForElemCount(32*32), n)
	})

	t.Run("a missing expert is an error", func(t *testing.T) {
		f := newFakeQwen4Checkpoint()
		delete(f.tensors, qwen4ExpertName(1, 1, "down_proj"))
		_, err := qwen4ExpertGeometry(f, f.cfg)
		require.Error(t, err)
	})

	t.Run("a width that is no whole Q4_1 block is an error", func(t *testing.T) {
		f := newFakeQwen4Checkpoint()
		f.cfg.RoutedExpertFF = 40
		_, err := qwen4ExpertGeometry(f, f.cfg)
		require.Error(t, err)
	})
}

func TestQwen4ExpertName(t *testing.T) {
	t.Run("the checkpoint name of the projection", func(t *testing.T) {
		assert.Equal(t, "model.language_model.layers.3.mlp.experts.7.up_proj.weight", qwen4ExpertName(3, 7, "up_proj"))
	})
}

func TestExpertStore_fillLayerQwen4(t *testing.T) {
	f := newFakeQwen4Checkpoint()
	mat := formats.Q4_1BytesForElemCount(32 * 32)
	s := &expertStore{experts: 2, hidden: 32, expertFF: 32, matBytes: mat, unitBytes: 3 * mat}

	t.Run("each expert's gate, up and down in its unit", func(t *testing.T) {
		dst := make([]byte, 2*3*mat)
		require.NoError(t, s.fillLayerQwen4(f, 1, dst))
		for e, p := range map[int]string{0: "gate_proj", 1: "down_proj"} {
			want := make([]byte, mat)
			require.NoError(t, formats.QuantizeF32ToQ4_1Blocks(f.values(qwen4ExpertName(1, e, p)), want))
			i := map[string]int64{"gate_proj": 0, "down_proj": 2}[p]
			at := int64(e)*s.unitBytes + i*mat
			assert.Equal(t, want, dst[at:at+mat], "expert %d %s", e, p)
		}
	})

	t.Run("a missing tensor is an error", func(t *testing.T) {
		g := newFakeQwen4Checkpoint()
		delete(g.tensors, qwen4ExpertName(1, 1, "up_proj"))
		require.Error(t, s.fillLayerQwen4(g, 1, make([]byte, 2*3*mat)))
	})
}
