package tts

import (
	"errors"
	"math"
	"os"
	"path/filepath"
	"sort"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/backend/mocks"
	"github.com/siherrmann/gpuer/platform/cpu"

	"github.com/siherrmann/modelrunner/core/formats/safetensors"
)

// shapesWithout returns a copy of shapes minus the named tensors.
func shapesWithout(shapes map[string][]int64, drop ...string) map[string][]int64 {
	out := make(map[string][]int64, len(shapes))
	for k, v := range shapes {
		out[k] = v
	}
	for _, d := range drop {
		delete(out, d)
	}
	return out
}

// shapesWithPrefixDropped returns a copy of shapes without any tensor
// whose name starts with prefix.
func shapesWithPrefixDropped(shapes map[string][]int64, prefix string) map[string][]int64 {
	out := map[string][]int64{}
	for k, v := range shapes {
		if len(k) >= len(prefix) && k[:len(prefix)] == prefix {
			continue
		}
		out[k] = v
	}
	return out
}

func shapesWith(shapes map[string][]int64, extra map[string][]int64) map[string][]int64 {
	out := make(map[string][]int64, len(shapes)+len(extra))
	for k, v := range shapes {
		out[k] = v
	}
	for k, v := range extra {
		out[k] = v
	}
	return out
}

// weightsShapesOnly builds a Weights that carries only shapes, which is
// all validate looks at.
func weightsShapesOnly(shapes map[string][]int64) *Weights {
	return &Weights{shapes: shapes}
}

func TestLoadWeights(t *testing.T) {
	cfg := tinyConfig()

	t.Run("loads every decoder tensor and skips encoder-only ones", func(t *testing.T) {
		shapes := shapesWith(tinyShapes(cfg), map[string][]int64{
			"mimi.encoder.model.0.conv.weight":           {2, 2, 3},
			"mimi.encoder_transformer.layers.0.w":        {4},
			"mimi.downsample.conv.conv.weight":           {2, 1, 4},
			"mimi.encoder.model.0.conv.bias":             {2},
			"mimi.encoder_transformer.layers.0.w.second": {3},
		})
		path := writeCheckpointFrom(t, t.TempDir(), "m.safetensors", shapes)

		w, err := LoadWeights(cpu.NewDriver(), path, cfg)
		require.NoError(t, err)
		defer w.Close()

		assert.Len(t, w.Names(), len(tinyShapes(cfg)))
		assert.False(t, w.Has("mimi.encoder.model.0.conv.weight"))
		assert.False(t, w.Has("mimi.downsample.conv.conv.weight"))
		assert.True(t, w.Has("flow_lm.bos_emb"))
	})

	t.Run("uploads the exact tensor bytes", func(t *testing.T) {
		ctx := newCPUContext(t)
		w := loadTinyWeights(t, ctx, cfg)
		host, err := w.HostTensor("flow_lm.bos_emb")
		require.NoError(t, err)
		assert.Equal(t, host, readDeviceFloats(t, ctx, w.Get("flow_lm.bos_emb"), cfg.LatentDim))
	})

	t.Run("nil driver", func(t *testing.T) {
		w, err := LoadWeights(nil, "whatever", cfg)
		assert.ErrorContains(t, err, "needs a GPU driver")
		assert.Nil(t, w)
	})

	t.Run("missing file", func(t *testing.T) {
		w, err := LoadWeights(cpu.NewDriver(), filepath.Join(t.TempDir(), "nope.safetensors"), cfg)
		assert.ErrorIs(t, err, os.ErrNotExist)
		assert.Nil(t, w)
	})

	t.Run("loadWeights error paths and cleanup", loadWeightsScenarios)
}

func TestLoadWeightsWithEncoder(t *testing.T) {
	cfg := tinyConfig()
	shapes := shapesWith(tinyShapes(cfg), map[string][]int64{
		"mimi.encoder.model.0.conv.weight":    {2, 2, 3},
		"mimi.encoder_transformer.layers.0.w": {4},
		"mimi.downsample.conv.conv.weight":    {2, 1, 4},
	})
	path := writeCheckpointFrom(t, t.TempDir(), "m.safetensors", shapes)

	t.Run("keeps the encoder tensors", func(t *testing.T) {
		w, err := LoadWeightsWithEncoder(cpu.NewDriver(), path, cfg)
		require.NoError(t, err)
		defer w.Close()
		assert.Len(t, w.Names(), len(shapes))
		for _, n := range []string{"mimi.encoder.model.0.conv.weight", "mimi.encoder_transformer.layers.0.w", "mimi.downsample.conv.conv.weight"} {
			assert.True(t, w.Has(n), n)
		}
		assert.Equal(t, []int64{2, 2, 3}, w.Shape("mimi.encoder.model.0.conv.weight"))
	})

	t.Run("plain LoadWeights on the same file drops them", func(t *testing.T) {
		w, err := LoadWeights(cpu.NewDriver(), path, cfg)
		require.NoError(t, err)
		defer w.Close()
		assert.Len(t, w.Names(), len(tinyShapes(cfg)))
	})

	t.Run("nil driver", func(t *testing.T) {
		_, err := LoadWeightsWithEncoder(nil, path, cfg)
		assert.ErrorContains(t, err, "needs a GPU driver")
	})
}

// loadWeightsScenarios holds the error-path and cleanup scenarios of the
// unexported loadWeights; TestLoadWeights runs them (the checker maps both
// LoadWeights and loadWeights to that one test).
func loadWeightsScenarios(t *testing.T) {
	cfg := tinyConfig()
	full := tinyShapes(cfg)

	t.Run("not a safetensors file", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "junk.safetensors")
		require.NoError(t, os.WriteFile(p, []byte("this is not a checkpoint"), 0o644))
		w, err := loadWeights(cpu.NewDriver(), p, cfg, false)
		assert.ErrorContains(t, err, "parsing")
		assert.Nil(t, w)
	})

	t.Run("no tensors at all", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "empty.safetensors")
		require.NoError(t, safetensors.WriteFile(p, nil))
		w, err := loadWeights(cpu.NewDriver(), p, cfg, false)
		assert.ErrorContains(t, err, "contains no tensors")
		assert.Nil(t, w)
	})

	t.Run("a foreign checkpoint is rejected by prefix", func(t *testing.T) {
		p := writeCheckpointFrom(t, t.TempDir(), "other.safetensors", map[string][]int64{"model.weight": {2, 2}})
		w, err := loadWeights(cpu.NewDriver(), p, cfg, false)
		assert.ErrorContains(t, err, "is it a Pocket TTS checkpoint")
		assert.Nil(t, w)
	})

	t.Run("missing mimi half", func(t *testing.T) {
		p := writeCheckpointFrom(t, t.TempDir(), "m.safetensors", shapesWithPrefixDropped(full, "mimi."))
		_, err := loadWeights(cpu.NewDriver(), p, cfg, false)
		assert.ErrorContains(t, err, "mimi.")
	})

	t.Run("missing flow_lm half", func(t *testing.T) {
		p := writeCheckpointFrom(t, t.TempDir(), "m.safetensors", shapesWithPrefixDropped(full, "flow_lm."))
		_, err := loadWeights(cpu.NewDriver(), p, cfg, false)
		assert.ErrorContains(t, err, "flow_lm.")
	})

	t.Run("a shape that disagrees with the config fails validation", func(t *testing.T) {
		bad := shapesWith(full, map[string][]int64{"flow_lm.out_norm.weight": {int64(cfg.DModel + 1)}})
		p := writeCheckpointFrom(t, t.TempDir(), "m.safetensors", bad)
		w, err := loadWeights(cpu.NewDriver(), p, cfg, false)
		assert.ErrorContains(t, err, "flow_lm.out_norm.weight")
		assert.ErrorContains(t, err, "config implies")
		assert.Nil(t, w)
	})

	t.Run("a missing required tensor fails validation", func(t *testing.T) {
		p := writeCheckpointFrom(t, t.TempDir(), "m.safetensors", shapesWithout(full, "flow_lm.emb_std"))
		w, err := loadWeights(cpu.NewDriver(), p, cfg, false)
		assert.ErrorContains(t, err, "missing flow_lm.emb_std")
		assert.Nil(t, w)
	})

	t.Run("a config for another architecture fails validation", func(t *testing.T) {
		p := writeCheckpointFrom(t, t.TempDir(), "m.safetensors", full)
		w, err := loadWeights(cpu.NewDriver(), p, EnglishConfig(), false)
		assert.Error(t, err)
		assert.Nil(t, w)
	})

	path := writeCheckpointFrom(t, t.TempDir(), "ok.safetensors", full)

	t.Run("allocation failure frees what was already uploaded", func(t *testing.T) {
		drv := mocks.NewMockGPUDriver(t)
		first := cpu.WrapBytes(make([]byte, 1<<10))
		drv.EXPECT().Alloc(mock.Anything).Return(first, nil).Once()
		drv.EXPECT().MemcpyH2D(mock.Anything, mock.Anything).Return(nil).Once()
		drv.EXPECT().Alloc(mock.Anything).Return(nil, errors.New("out of memory")).Once()
		freed := 0
		drv.EXPECT().Free(mock.Anything).RunAndReturn(func(p backend.DevicePtr) error {
			freed++
			return nil
		}).Maybe()

		w, err := loadWeights(drv, path, cfg, false)
		assert.ErrorContains(t, err, "allocating")
		assert.ErrorContains(t, err, "out of memory")
		assert.Nil(t, w)
		assert.Equal(t, 1, freed, "the one tensor that made it to the device is released")
	})

	t.Run("upload failure frees the failed buffer", func(t *testing.T) {
		drv := mocks.NewMockGPUDriver(t)
		buf := cpu.WrapBytes(make([]byte, 1<<10))
		drv.EXPECT().Alloc(mock.Anything).Return(buf, nil).Once()
		drv.EXPECT().MemcpyH2D(mock.Anything, mock.Anything).Return(errors.New("bus error")).Once()
		drv.EXPECT().Free(buf).Return(nil).Once()

		w, err := loadWeights(drv, path, cfg, false)
		assert.ErrorContains(t, err, "uploading")
		assert.ErrorContains(t, err, "bus error")
		assert.Nil(t, w)
	})
}

func Test_isEncoderOnly(t *testing.T) {
	tests := []struct {
		name string
		in   string
		want bool
	}{
		{"encoder conv", "mimi.encoder.model.0.conv.weight", true},
		{"encoder transformer", "mimi.encoder_transformer.transformer.layers.0.linear1.weight", true},
		{"downsample", "mimi.downsample.conv.conv.weight", true},
		{"decoder is needed", "mimi.decoder.model.0.conv.weight", false},
		{"decoder transformer is needed", "mimi.decoder_transformer.transformer.layers.0.norm1.weight", false},
		{"upsample is needed", "mimi.upsample.convtr.convtr.weight", false},
		{"flow lm", "flow_lm.bos_emb", false},
		{"prefix must be anchored", "x.mimi.encoder.w", false},
		{"bare prefix without dot", "mimi.encoder", false},
		{"empty", "", false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, isEncoderOnly(tt.in))
		})
	}
}

func TestWeights_validate(t *testing.T) {
	cfg := tinyConfig()

	t.Run("a complete checkpoint passes", func(t *testing.T) {
		assert.NoError(t, weightsShapesOnly(tinyShapes(cfg)).validate(cfg))
	})

	required := []string{
		"flow_lm.conditioner.embed.weight",
		"flow_lm.input_linear.weight",
		"flow_lm.out_norm.weight",
		"flow_lm.out_eos.weight",
		"flow_lm.bos_emb",
		"flow_lm.emb_mean",
		"flow_lm.emb_std",
		"flow_lm.flow_net.cond_embed.weight",
		"flow_lm.flow_net.input_proj.weight",
		"flow_lm.flow_net.final_layer.linear.weight",
		"mimi.quantizer.output_proj.weight",
		"mimi.upsample.convtr.convtr.weight",
		"flow_lm.transformer.layers.0.self_attn.in_proj.weight",
		"flow_lm.transformer.layers.1.linear2.weight",
		"mimi.decoder_transformer.transformer.layers.1.layer_scale_1.scale",
	}
	for _, name := range required {
		t.Run("missing "+name, func(t *testing.T) {
			err := weightsShapesOnly(shapesWithout(tinyShapes(cfg), name)).validate(cfg)
			assert.ErrorContains(t, err, "missing "+name)
		})
		t.Run("wrong size "+name, func(t *testing.T) {
			shapes := tinyShapes(cfg)
			shapes[name] = append(append([]int64(nil), shapes[name]...), 1)
			err := weightsShapesOnly(shapes).validate(cfg)
			assert.ErrorContains(t, err, name)
			assert.ErrorContains(t, err, "config implies")
		})
	}

	t.Run("right rank, wrong extent", func(t *testing.T) {
		shapes := tinyShapes(cfg)
		shapes["flow_lm.input_linear.weight"] = []int64{int64(cfg.DModel), int64(cfg.LatentDim) + 3}
		assert.ErrorContains(t, weightsShapesOnly(shapes).validate(cfg), "flow_lm.input_linear.weight")
	})

	t.Run("a vocabulary of the wrong size", func(t *testing.T) {
		other := cfg
		other.VocabSize += 5
		assert.ErrorContains(t, weightsShapesOnly(tinyShapes(cfg)).validate(other), "flow_lm.conditioner.embed.weight")
	})

	t.Run("no shapes at all", func(t *testing.T) {
		assert.Error(t, (&Weights{}).validate(cfg))
	})
}

func TestWeights_Get(t *testing.T) {
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, tinyConfig())

	t.Run("present", func(t *testing.T) {
		p := w.Get("flow_lm.bos_emb")
		require.NotNil(t, p)
		assert.EqualValues(t, tinyConfig().LatentDim*4, p.Size())
	})
	t.Run("absent", func(t *testing.T) {
		assert.Nil(t, w.Get("no.such.tensor"))
	})
	t.Run("nil receiver", func(t *testing.T) {
		var nilW *Weights
		assert.Nil(t, nilW.Get("flow_lm.bos_emb"))
	})
}

func TestWeights_Require(t *testing.T) {
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, tinyConfig())

	t.Run("present", func(t *testing.T) {
		p, err := w.Require("flow_lm.emb_mean")
		require.NoError(t, err)
		assert.NotNil(t, p)
	})
	t.Run("absent names the tensor", func(t *testing.T) {
		p, err := w.Require("flow_lm.nope")
		assert.ErrorContains(t, err, "checkpoint is missing flow_lm.nope")
		assert.Nil(t, p)
	})
	t.Run("nil receiver reports missing instead of panicking", func(t *testing.T) {
		var nilW *Weights
		_, err := nilW.Require("x")
		assert.ErrorContains(t, err, "missing x")
	})
}

func TestWeights_HostTensor(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)
	shapes := shapesWith(tinyShapes(cfg), map[string][]int64{"flow_lm.big_extra": {HOST_COPY_MAX_FLOATS + 1}})
	path := writeCheckpointFrom(t, t.TempDir(), "m.safetensors", shapes)
	w, err := LoadWeights(ctx.Driver, path, cfg)
	require.NoError(t, err)
	t.Cleanup(w.Close)

	t.Run("small tensors keep a host copy that matches the device", func(t *testing.T) {
		host, err := w.HostTensor("flow_lm.emb_std")
		require.NoError(t, err)
		assert.Len(t, host, cfg.LatentDim)
		assert.Equal(t, readDeviceFloats(t, ctx, w.Get("flow_lm.emb_std"), cfg.LatentDim), host)
	})
	t.Run("a tensor right at the limit is kept", func(t *testing.T) {
		shapes := shapesWith(tinyShapes(cfg), map[string][]int64{"flow_lm.at_limit": {HOST_COPY_MAX_FLOATS}})
		p := writeCheckpointFrom(t, t.TempDir(), "m.safetensors", shapes)
		ww, err := LoadWeights(ctx.Driver, p, cfg)
		require.NoError(t, err)
		defer ww.Close()
		host, err := ww.HostTensor("flow_lm.at_limit")
		require.NoError(t, err)
		assert.Len(t, host, HOST_COPY_MAX_FLOATS)
	})
	t.Run("a larger tensor has none", func(t *testing.T) {
		host, err := w.HostTensor("flow_lm.big_extra")
		assert.ErrorContains(t, err, "no host copy")
		assert.Nil(t, host)
		assert.True(t, w.Has("flow_lm.big_extra"), "it is on the device, only the host copy is skipped")
	})
	t.Run("absent", func(t *testing.T) {
		_, err := w.HostTensor("flow_lm.nope")
		assert.ErrorContains(t, err, "checkpoint is missing flow_lm.nope")
	})
	t.Run("nil receiver", func(t *testing.T) {
		var nilW *Weights
		_, err := nilW.HostTensor("x")
		assert.ErrorContains(t, err, "no weights loaded")
	})
}

func TestWeights_Shape(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, cfg)

	t.Run("matches the file", func(t *testing.T) {
		assert.Equal(t, []int64{int64(cfg.VocabSize + 1), int64(cfg.DModel)}, w.Shape("flow_lm.conditioner.embed.weight"))
		assert.Equal(t, []int64{int64(cfg.CodecDim), int64(cfg.LatentDim), 1}, w.Shape("mimi.quantizer.output_proj.weight"))
	})
	t.Run("absent", func(t *testing.T) {
		assert.Nil(t, w.Shape("flow_lm.nope"))
	})
	t.Run("nil receiver", func(t *testing.T) {
		var nilW *Weights
		assert.Nil(t, nilW.Shape("x"))
	})
}

func TestWeights_Has(t *testing.T) {
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, tinyConfig())

	assert.True(t, w.Has("flow_lm.bos_emb"))
	assert.False(t, w.Has("flow_lm.nope"))
	assert.False(t, w.Has(""))
	var nilW *Weights
	assert.False(t, nilW.Has("flow_lm.bos_emb"))
}

func TestWeights_Names(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, cfg)

	t.Run("sorted and complete", func(t *testing.T) {
		names := w.Names()
		assert.True(t, sort.StringsAreSorted(names))
		assert.Len(t, names, len(tinyShapes(cfg)))
		assert.Contains(t, names, "mimi.quantizer.output_proj.weight")
	})
	t.Run("nil receiver", func(t *testing.T) {
		var nilW *Weights
		assert.Nil(t, nilW.Names())
	})
}

func TestWeights_Close(t *testing.T) {
	cfg := tinyConfig()
	path := writeCheckpointFrom(t, t.TempDir(), "m.safetensors", tinyShapes(cfg))

	t.Run("frees every tensor exactly once and empties the maps", func(t *testing.T) {
		real := cpu.NewDriver()
		drv := mocks.NewMockGPUDriver(t)
		drv.EXPECT().Alloc(mock.Anything).RunAndReturn(real.Alloc)
		drv.EXPECT().MemcpyH2D(mock.Anything, mock.Anything).RunAndReturn(real.MemcpyH2D)
		freed := 0
		drv.EXPECT().Free(mock.Anything).RunAndReturn(func(p backend.DevicePtr) error {
			freed++
			return real.Free(p)
		}).Maybe()

		w, err := LoadWeights(drv, path, cfg)
		require.NoError(t, err)
		n := len(w.Names())
		require.Positive(t, n)

		w.Close()
		assert.Equal(t, n, freed)
		assert.Empty(t, w.Names())
		assert.Nil(t, w.Get("flow_lm.bos_emb"))
		assert.False(t, w.Has("flow_lm.bos_emb"))

		w.Close()
		assert.Equal(t, n, freed, "closing twice must not free again")
	})

	t.Run("nil receiver and zero value are safe", func(t *testing.T) {
		var nilW *Weights
		assert.NotPanics(t, nilW.Close)
		assert.NotPanics(t, (&Weights{}).Close)
	})
}

func Test_bytesToF32(t *testing.T) {
	t.Run("little endian decode", func(t *testing.T) {
		assert.Equal(t, []float32{1}, bytesToF32([]byte{0x00, 0x00, 0x80, 0x3F}))
		assert.Equal(t, []float32{-2, 0.5}, bytesToF32([]byte{0x00, 0x00, 0x00, 0xC0, 0x00, 0x00, 0x00, 0x3F}))
	})
	t.Run("round trip with f32Bytes", func(t *testing.T) {
		in := []float32{0, -0.25, 3.5, 1e-20, -7e12}
		assert.Equal(t, in, bytesToF32(f32Bytes(in)))
	})
	t.Run("special values keep their bits", func(t *testing.T) {
		got := bytesToF32(f32Bytes([]float32{float32(math.Inf(1)), float32(math.NaN())}))
		require.Len(t, got, 2)
		assert.True(t, math.IsInf(float64(got[0]), 1))
		assert.True(t, math.IsNaN(float64(got[1])))
	})
	t.Run("a trailing partial float is ignored", func(t *testing.T) {
		assert.Equal(t, []float32{1}, bytesToF32([]byte{0x00, 0x00, 0x80, 0x3F, 0xAA, 0xBB}))
	})
	t.Run("short and empty input", func(t *testing.T) {
		assert.Empty(t, bytesToF32(nil))
		assert.Empty(t, bytesToF32([]byte{1, 2, 3}))
	})
}

func Test_f32Bytes(t *testing.T) {
	t.Run("length and byte order", func(t *testing.T) {
		got := f32Bytes([]float32{1, -2})
		assert.Equal(t, []byte{0x00, 0x00, 0x80, 0x3F, 0x00, 0x00, 0x00, 0xC0}, got)
	})
	t.Run("empty and nil slices give nil", func(t *testing.T) {
		assert.Nil(t, f32Bytes(nil))
		assert.Nil(t, f32Bytes([]float32{}))
	})
	t.Run("the view aliases the source", func(t *testing.T) {
		src := []float32{1, 2}
		view := f32Bytes(src)
		src[0] = -2
		assert.Equal(t, []byte{0x00, 0x00, 0x00, 0xC0}, view[:4], "f32Bytes must not copy: uploads rely on it being a view")
	})
}
