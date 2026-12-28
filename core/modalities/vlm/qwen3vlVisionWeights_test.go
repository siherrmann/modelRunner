package vlm

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/formats/safetensors"
)

func TestLoadQwen3VLVisionWeights(t *testing.T) {
	t.Run("a whole tower", func(t *testing.T) {
		env := newCPUEnv(t)
		w, tower := loadTinyQwen3VL(t, env)
		defer w.Close(env.G.Driver)
		require.Len(t, w.Blocks, 2)
		d := tinyQwen3VL.EmbeddingDim
		bias := tower["blocks.1.attn.qkv.bias"]
		assert.Equal(t, bias[:d], downloadF32(t, env.G.Driver, w.Blocks[1].Q.B, d))
		assert.Equal(t, bias[2*d:], downloadF32(t, env.G.Driver, w.Blocks[1].V.B, d), "the fused projection is split")
		assert.Equal(t, tower["pos_embed.weight"], downloadF32(t, env.G.Driver, w.Position, 25*d))
	})
	t.Run("a missing or misshapen tensor is an error", func(t *testing.T) {
		env := newCPUEnv(t)
		dir := t.TempDir()
		writeQwen3VLTower(t, dir, tinyQwen3VL)
		files, err := safetensors.ParseDir(dir)
		require.NoError(t, err)
		defer files.Close()
		deeper, wider := tinyQwen3VL, tinyQwen3VL
		deeper.Depth, wider.InterDim = 3, 25
		_, err = LoadQwen3VLVisionWeights(env.G, deeper, files)
		assert.ErrorContains(t, err, "blocks.2.")
		_, err = LoadQwen3VLVisionWeights(env.G, wider, files)
		assert.ErrorContains(t, err, "blocks.0.mlp.linear_fc1")
	})
}

func TestQwen3VLVisionWeights_Close(t *testing.T) {
	t.Run("twice, and nil", func(t *testing.T) {
		env := newCPUEnv(t)
		w, _ := loadTinyQwen3VL(t, env)
		w.Close(env.G.Driver)
		w.Close(env.G.Driver)
		assert.Nil(t, w.Patch.W)
		(*Qwen3VLVisionWeights)(nil).Close(env.G.Driver)
	})
}
