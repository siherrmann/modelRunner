package vlm

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/mmproj"
)

// tinyPixtral is a miniature tower with patches of 2x2 pixels.
var tinyPixtral = PixtralVisionConfig{EmbeddingDim: 16, Depth: 2, NumHeads: 2, InterDim: 24, Patch: 2, Merge: 2, OutHiddenDim: 64, Eps: 1e-5, Theta: 10000}

// pixtralTower are the tensors of a tower as the reference reads them.
type pixtralTower map[string][]float32

// writePixtral writes an mmproj file with random weights for tinyPixtral and returns it with them.
func writePixtral(t *testing.T) (*mmproj.File, pixtralTower) {
	t.Helper()
	c, tower := tinyPixtral, pixtralTower{}
	d, inter, out := uint64(c.EmbeddingDim), uint64(c.InterDim), uint64(c.OutHiddenDim)
	shapes := map[string][]uint64{"v.patch_embd.weight": {2, 2, 3, d}, "v.pre_ln.weight": {d}, "v.token_embd.img_break": {out},
		"mm.input_norm.weight": {d}, "mm.patch_merger.weight": {4 * d, d}, "mm.1.weight": {d, out}, "mm.2.weight": {out, out}}
	for l := range c.Depth {
		for name, shape := range map[string][]uint64{"ln1": {d}, "ln2": {d}, "attn_q": {d, d}, "attn_k": {d, d}, "attn_v": {d, d}, "attn_out": {d, d},
			"ffn_gate": {d, inter}, "ffn_up": {d, inter}, "ffn_down": {inter, d}} {
			shapes[fmt.Sprintf("v.blk.%d.%s.weight", l, name)] = shape
		}
	}
	var tensors []testTensorInfo
	for name, shape := range shapes {
		info, seed := f32TensorInfo(name, shape...), 0
		for _, r := range name {
			seed = seed*31%1009 + int(r)
		}
		tower[name] = detVals(len(info.Data)/4, seed)
		info.Data = core.Float32ToBytes(tower[name])
		tensors = append(tensors, info)
	}
	return writeSyntheticMMProj(t, map[string]any{
		"general.architecture": "clip", "general.alignment": uint64(32), "clip.has_vision_encoder": true, "clip.projector_type": "pixtral",
		"clip.vision.embedding_length": uint32(c.EmbeddingDim), "clip.vision.block_count": uint32(c.Depth), "clip.vision.attention.head_count": uint32(c.NumHeads),
		"clip.vision.feed_forward_length": uint32(c.InterDim), "clip.vision.patch_size": uint32(c.Patch), "clip.vision.image_size": uint32(16),
		"clip.vision.projection_dim": uint32(c.OutHiddenDim), "clip.vision.spatial_merge_size": uint32(c.Merge), "clip.vision.attention.layer_norm_epsilon": c.Eps,
		"clip.rope.freq_base": c.Theta,
	}, tensors), tower
}

func TestNewPixtralVisionConfig(t *testing.T) {
	file := func() *mmproj.EncoderConfig {
		return &mmproj.EncoderConfig{EmbeddingDim: 16, BlockCount: 2, HeadCount: 2, FeedForwardDim: 24, ProjectionDim: 64, LayerNormEps: 1e-5, PatchSize: 2}
	}
	t.Run("what the file says", func(t *testing.T) {
		cfg, err := newPixtralVisionConfig(file(), 2, 10000)
		require.NoError(t, err)
		assert.Equal(t, tinyPixtral, cfg)
	})
	t.Run("something is missing", func(t *testing.T) {
		_, err := newPixtralVisionConfig(file(), 0, 10000)
		assert.ErrorContains(t, err, "merge size")
	})
	t.Run("heads that do not fit", func(t *testing.T) {
		c := file()
		c.HeadCount = 8
		_, err := newPixtralVisionConfig(c, 2, 10000)
		assert.ErrorContains(t, err, "not supported")
	})
}

func TestLoadPixtralVisionWeights(t *testing.T) {
	env := newCPUEnv(t)
	f, tower := writePixtral(t)
	t.Run("every tensor", func(t *testing.T) {
		w, err := LoadPixtralVisionWeights(env.G, tinyPixtral, f.Reader())
		require.NoError(t, err)
		defer w.Close(env.G.Driver)
		assert.Len(t, w.owned, len(tower))
		assert.Equal(t, tower["v.token_embd.img_break"], downloadF32(t, env.G.Driver, w.Break, tinyPixtral.OutHiddenDim))
	})
	t.Run("another shape", func(t *testing.T) {
		cfg := tinyPixtral
		cfg.InterDim = 20
		_, err := LoadPixtralVisionWeights(env.G, cfg, f.Reader())
		assert.ErrorContains(t, err, "v.blk.0.ffn_gate.weight")
	})
	t.Run("a layer that is not there", func(t *testing.T) {
		cfg := tinyPixtral
		cfg.Depth = 3
		_, err := LoadPixtralVisionWeights(env.G, cfg, f.Reader())
		assert.ErrorContains(t, err, "v.blk.2.ln1.weight")
	})
}

func TestPixtralVisionWeights_Close(t *testing.T) {
	t.Run("twice, and nil", func(t *testing.T) {
		env := newCPUEnv(t)
		f, _ := writePixtral(t)
		w, err := LoadPixtralVisionWeights(env.G, tinyPixtral, f.Reader())
		require.NoError(t, err)
		w.Close(env.G.Driver)
		w.Close(env.G.Driver)
		assert.Nil(t, w.Blocks)
		(*PixtralVisionWeights)(nil).Close(env.G.Driver)
	})
}
