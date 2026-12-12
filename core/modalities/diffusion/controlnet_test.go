package diffusion

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/media/image"
)

// tinyControlNetTensors is a structurally complete ControlNet in the diffusers
// layout with a base width of 4: conv_in, time embedding, one down resnet and a
// downsampler (3 skip connections), a mid resnet, a 3x3-conv hint embedding
// (3 -> 2 -> 2 -> 4 -> 4 channels) and the zero convolutions.
func tinyControlNetTensors() map[string]stTensor {
	ts := map[string]stTensor{}
	add := func(name string, shape ...int64) {
		n := int64(1)
		for _, d := range shape {
			n *= d
		}
		ts[name] = stTensor{Shape: shape, Vals: seq(int(n), 0.01, 0.003)}
	}
	conv := func(prefix string, outC, inC, k int64) {
		add(prefix+".weight", outC, inC, k, k)
		add(prefix+".bias", outC)
	}
	lin := func(prefix string, outC, inC int64) {
		add(prefix+".weight", outC, inC)
		add(prefix+".bias", outC)
	}
	norm := func(prefix string, c int64) {
		add(prefix+".weight", c)
		add(prefix+".bias", c)
	}
	resnet := func(prefix string) {
		norm(prefix+".norm1", 4)
		conv(prefix+".conv1", 4, 4, 3)
		lin(prefix+".time_emb_proj", 4, 8)
		norm(prefix+".norm2", 4)
		conv(prefix+".conv2", 4, 4, 3)
	}
	conv("conv_in", 4, 4, 3)
	lin("time_embedding.linear_1", 8, 4)
	lin("time_embedding.linear_2", 8, 8)
	resnet("down_blocks.0.resnets.0")
	conv("down_blocks.0.downsamplers.0.conv", 4, 4, 3)
	resnet("mid_block.resnets.0")
	resnet("mid_block.resnets.1")
	conv("controlnet_cond_embedding.conv_in", 2, 3, 3)
	conv("controlnet_cond_embedding.blocks.0", 2, 2, 3)
	conv("controlnet_cond_embedding.blocks.1", 4, 2, 3)
	conv("controlnet_cond_embedding.conv_out", 4, 4, 3)
	for i := 0; i < 3; i++ {
		conv("controlnet_down_blocks."+string(rune('0'+i)), 4, 4, 1)
	}
	conv("controlnet_mid_block", 4, 4, 1)
	return ts
}

// tinyControlNetRunner opens the tiny ControlNet from a file on a CPU backend.
func tinyControlNetRunner(t *testing.T, drop ...string) *ControlNetRunner {
	t.Helper()
	ts := tinyControlNetTensors()
	for _, d := range drop {
		delete(ts, d)
	}
	path := filepath.Join(t.TempDir(), "diffusion_pytorch_model.safetensors")
	writeSafetensorsF32(t, path, ts)
	c, err := LoadControlNet(newCPUBase(t), path)
	require.NoError(t, err)
	t.Cleanup(func() { _ = c.Close() })
	return c
}

func TestNewControlNetRunner(t *testing.T) {
	bmr := newCPUBase(t)

	t.Run("a nil provider yields a runner without weights and scale 1", func(t *testing.T) {
		runner := NewControlNetRunner(bmr, nil)
		require.NotNil(t, runner)
		assert.Same(t, bmr, runner.Base)
		assert.Nil(t, runner.Provider)
		assert.NotNil(t, runner.Weights)
		assert.Equal(t, float32(1), runner.Scale)
	})

	t.Run("a provider is wrapped so diffusers names resolve as ldm names", func(t *testing.T) {
		prov := newMockProvider(map[string][]float32{"conv_in.weight": {1, 2}})
		runner := NewControlNetRunner(bmr, prov)
		require.NotNil(t, runner.Provider)
		assert.True(t, runner.Provider.HasTensor("input_blocks.0.0.weight"))
		v, err := runner.Weights.GetTensor("input_blocks.0.0.weight")
		require.NoError(t, err)
		assert.Equal(t, []float32{1, 2}, v)
	})
}

func TestLoadControlNet(t *testing.T) {
	bmr := newCPUBase(t)

	t.Run("a missing path is an error naming it", func(t *testing.T) {
		_, err := LoadControlNet(bmr, filepath.Join(t.TempDir(), "absent"))
		require.Error(t, err)
		assert.Contains(t, err.Error(), "absent")
	})

	t.Run("pickle checkpoints are rejected", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "control.ckpt")
		require.NoError(t, os.WriteFile(p, []byte("x"), 0o600))
		_, err := LoadControlNet(bmr, p)
		assert.ErrorContains(t, err, "unsupported format")
	})

	t.Run("a directory without a checkpoint is an error", func(t *testing.T) {
		_, err := LoadControlNet(bmr, t.TempDir())
		assert.ErrorContains(t, err, "no safetensors checkpoint")
	})

	t.Run("a corrupt safetensors file is an error", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "bad.safetensors")
		require.NoError(t, os.WriteFile(p, []byte("not safetensors"), 0o600))
		_, err := LoadControlNet(bmr, p)
		assert.Error(t, err)
	})

	t.Run("a directory with diffusion_pytorch_model.safetensors and a plain file both load", func(t *testing.T) {
		dir := t.TempDir()
		file := filepath.Join(dir, "diffusion_pytorch_model.safetensors")
		writeSafetensorsF32(t, file, tinyControlNetTensors())

		c, err := LoadControlNet(bmr, dir)
		require.NoError(t, err)
		assert.True(t, c.Provider.HasTensor("controlnet_mid_block.weight"))
		require.NoError(t, c.Close())

		c, err = LoadControlNet(bmr, file)
		require.NoError(t, err)
		assert.True(t, c.Provider.HasTensor("input_blocks.1.0.in_layers.2.weight"))
		require.NoError(t, c.Close())
	})

	t.Run("a directory holding model.safetensors is accepted", func(t *testing.T) {
		dir := t.TempDir()
		writeSafetensorsF32(t, filepath.Join(dir, "model.safetensors"), tinyControlNetTensors())
		c, err := LoadControlNet(bmr, dir)
		require.NoError(t, err)
		require.NoError(t, c.Close())
	})
}

func TestControlNetRunner_Resolve(t *testing.T) {
	t.Run("a complete checkpoint resolves to the encoder, hint network and zero convs", func(t *testing.T) {
		c := tinyControlNetRunner(t)
		cw, err := c.Resolve()
		require.NoError(t, err)
		require.NotNil(t, cw)
		require.NotNil(t, cw.Enc)
		assert.Len(t, cw.Enc.InputBlocks, 2, "one resnet block and one downsampler")
		assert.NotNil(t, cw.Enc.ConvInW)
		assert.NotNil(t, cw.Enc.MidResBlock0.Weights.InNormWeight)

		require.Len(t, cw.Hint, 4)
		assert.Equal(t, []int{1, 1, 2, 1}, []int{cw.Hint[0].Stride, cw.Hint[1].Stride, cw.Hint[2].Stride, cw.Hint[3].Stride})
		assert.Equal(t, 3, cw.Hint[0].InC)
		assert.Equal(t, 2, cw.Hint[0].OutC)
		assert.Equal(t, 2, cw.Hint[2].InC)
		assert.Equal(t, 4, cw.Hint[2].OutC)
		assert.True(t, cw.Hint[0].Activate && cw.Hint[1].Activate && cw.Hint[2].Activate)
		assert.False(t, cw.Hint[3].Activate, "conv_out has no activation")

		assert.Len(t, cw.ZeroW, 3, "one per skip connection")
		assert.Equal(t, []int{4, 4, 4}, cw.ZeroC)
		assert.NotNil(t, cw.MidW)
		assert.NotNil(t, cw.MidB)
	})

	t.Run("the result is cached", func(t *testing.T) {
		c := tinyControlNetRunner(t)
		a, err := c.Resolve()
		require.NoError(t, err)
		b, err := c.Resolve()
		require.NoError(t, err)
		assert.Same(t, a, b)
	})

	t.Run("a nil runner and a runner without weights are errors", func(t *testing.T) {
		var nilRunner *ControlNetRunner
		_, err := nilRunner.Resolve()
		assert.ErrorContains(t, err, "no ControlNet attached")
		_, err = NewControlNetRunner(newCPUBase(t), nil).Resolve()
		assert.ErrorContains(t, err, "no checkpoint loaded")
	})

	t.Run("every required tensor is reported by name when missing", func(t *testing.T) {
		for _, tc := range []struct{ drop, want string }{
			{"conv_in.weight", "input_blocks.0.0.weight"},
			{"time_embedding.linear_1.weight", "time_embed.0.weight"},
			{"mid_block.resnets.0.norm1.weight", "middle_block.0.in_layers.0.weight"},
			{"controlnet_cond_embedding.conv_in.weight", "controlnet_cond_embedding.conv_in.weight"},
			{"controlnet_cond_embedding.conv_out.weight", "controlnet_cond_embedding.conv_out.weight"},
			{"controlnet_down_blocks.0.weight", "controlnet_down_blocks.0.weight"},
			{"controlnet_mid_block.weight", "controlnet_mid_block.weight"},
		} {
			c := tinyControlNetRunner(t, tc.drop)
			_, err := c.Resolve()
			require.Error(t, err, tc.drop)
			assert.Contains(t, err.Error(), tc.want)
		}
	})

	t.Run("a missing zero convolution for a later skip connection is reported", func(t *testing.T) {
		c := tinyControlNetRunner(t, "controlnet_down_blocks.2.weight", "controlnet_down_blocks.2.bias")
		_, err := c.Resolve()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "controlnet_down_blocks.2.weight")
		assert.Contains(t, err.Error(), "3 skip connections")
	})

	t.Run("a hint convolution that is not 3x3 is reported", func(t *testing.T) {
		ts := tinyControlNetTensors()
		ts["controlnet_cond_embedding.blocks.0.weight"] = stTensor{Shape: []int64{2, 2, 2, 2}, Vals: seq(16, 0, 1)}
		path := filepath.Join(t.TempDir(), "m.safetensors")
		writeSafetensorsF32(t, path, ts)
		c, err := LoadControlNet(newCPUBase(t), path)
		require.NoError(t, err)
		t.Cleanup(func() { _ = c.Close() })
		_, err = c.Resolve()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "controlnet_cond_embedding.blocks.0.weight")
		assert.Contains(t, err.Error(), "3x3")
	})
}

func TestPrepareControlHint(t *testing.T) {
	t.Run("an RGB image of the right size is copied unchanged", func(t *testing.T) {
		img := image.NewImageTensor(3, 2, 2)
		copy(img.Data, seq(12, 0, 0.05))
		out, err := PrepareControlHint(img, 2, 2)
		require.NoError(t, err)
		assert.Equal(t, img.Data, out.Data)
		out.Data[0] = 99
		assert.NotEqual(t, float32(99), img.Data[0], "the input is not aliased")
	})

	t.Run("a single channel is replicated to RGB", func(t *testing.T) {
		img := image.NewImageTensor(1, 2, 2)
		copy(img.Data, []float32{0, 0.25, 0.5, 1})
		out, err := PrepareControlHint(img, 2, 2)
		require.NoError(t, err)
		require.Equal(t, 3, out.Channels)
		for ch := 0; ch < 3; ch++ {
			assert.Equal(t, img.Data, out.Data[ch*4:(ch+1)*4])
		}
	})

	t.Run("an alpha channel is dropped", func(t *testing.T) {
		img := image.NewImageTensor(4, 1, 2)
		copy(img.Data, []float32{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8})
		out, err := PrepareControlHint(img, 2, 1)
		require.NoError(t, err)
		assert.Equal(t, []float32{0.1, 0.2, 0.3, 0.4, 0.5, 0.6}, out.Data)
	})

	t.Run("a different size is resized and stays within the input range", func(t *testing.T) {
		img := image.NewImageTensor(3, 2, 2)
		for i := range img.Data {
			img.Data[i] = 0.5
		}
		out, err := PrepareControlHint(img, 8, 6)
		require.NoError(t, err)
		assert.Equal(t, 6, out.Height)
		assert.Equal(t, 8, out.Width)
		require.Len(t, out.Data, 3*6*8)
		for _, v := range out.Data {
			assert.InDelta(t, 0.5, float64(v), 1e-5, "a constant image stays constant")
		}
	})

	t.Run("invalid inputs are errors", func(t *testing.T) {
		_, err := PrepareControlHint(nil, 8, 8)
		assert.ErrorContains(t, err, "empty")
		_, err = PrepareControlHint(&image.ImageTensor{}, 8, 8)
		assert.ErrorContains(t, err, "empty")
		_, err = PrepareControlHint(image.NewImageTensor(3, 2, 2), 0, 8)
		assert.ErrorContains(t, err, "invalid")
		_, err = PrepareControlHint(&image.ImageTensor{Data: make([]float32, 5), Channels: 3, Height: 2, Width: 2}, 2, 2)
		assert.ErrorContains(t, err, "inconsistent")
		_, err = PrepareControlHint(image.NewImageTensor(2, 2, 2), 2, 2)
		assert.ErrorContains(t, err, "1 or at least 3 channels")
	})
}

func TestControlNetRunner_Close(t *testing.T) {
	t.Run("a nil runner closes cleanly", func(t *testing.T) {
		var c *ControlNetRunner
		assert.NoError(t, c.Close())
	})

	t.Run("a loaded runner releases its weights and the file, and can be closed twice", func(t *testing.T) {
		c := tinyControlNetRunner(t)
		_, err := c.Resolve()
		require.NoError(t, err)
		require.NoError(t, c.Close())
		assert.Nil(t, c.resolved)
		assert.NoError(t, c.Close())
	})

	t.Run("a runner without a file closes cleanly", func(t *testing.T) {
		assert.NoError(t, NewControlNetRunner(newCPUBase(t), nil).Close())
	})
}
