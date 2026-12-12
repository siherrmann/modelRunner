package mmproj

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestModality_tensorPrefix(t *testing.T) {
	tests := []struct {
		name string
		m    Modality
		want string
	}{
		{"vision", VISION, "v."},
		{"audio", AUDIO, "a."},
		{"unknown defaults to vision", Modality("other"), "v."},
		{"zero value defaults to vision", Modality(""), "v."},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, tt.m.tensorPrefix())
		})
	}
}

func TestEncoderConfig_HeadDim(t *testing.T) {
	t.Run("nil receiver", func(t *testing.T) {
		var c *EncoderConfig
		assert.Equal(t, 0, c.HeadDim())
	})
	t.Run("zero head count does not divide by zero", func(t *testing.T) {
		assert.Equal(t, 0, (&EncoderConfig{EmbeddingDim: 768}).HeadDim())
	})
	t.Run("normal division", func(t *testing.T) {
		assert.Equal(t, 64, (&EncoderConfig{EmbeddingDim: 768, HeadCount: 12}).HeadDim())
	})
	t.Run("integer truncation", func(t *testing.T) {
		assert.Equal(t, 2, (&EncoderConfig{EmbeddingDim: 7, HeadCount: 3}).HeadDim())
	})
}

func TestIsMMProj(t *testing.T) {
	tests := []struct {
		name  string
		metas []metaKV
		want  bool
	}{
		{"general.type mmproj", []metaKV{mStr("general.type", "mmproj")}, true},
		{"general.type case-insensitive", []metaKV{mStr("general.type", "MMProj")}, true},
		{"architecture clip", []metaKV{mStr("general.architecture", "clip")}, true},
		{"architecture CLIP case-insensitive", []metaKV{mStr("general.architecture", "CLIP")}, true},
		{"vision flag only", []metaKV{mStr("general.architecture", "llama"), mBool("clip.has_vision_encoder", true)}, true},
		{"audio flag only", []metaKV{mBool("clip.has_audio_encoder", true)}, true},
		{"flags false", []metaKV{mBool("clip.has_vision_encoder", false), mBool("clip.has_audio_encoder", false)}, false},
		{"plain text model", []metaKV{mStr("general.architecture", "llama")}, false},
		{"empty metadata", nil, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := parseTestGGUF(t, tt.metas, nil)
			assert.Equal(t, tt.want, IsMMProj(r))
		})
	}
	t.Run("nil reader", func(t *testing.T) {
		assert.False(t, IsMMProj(nil))
	})
}

func TestOpen(t *testing.T) {
	t.Run("valid file", func(t *testing.T) {
		p := writeTestGGUF(t, visionMetas(), []tensorKV{f32t("v.blk.0.x", 4, 0)})
		f, err := Open(p)
		require.NoError(t, err)
		require.NotNil(t, f)
		t.Cleanup(func() { _ = f.Close() })
		assert.Equal(t, p, f.Path)
		require.NotNil(t, f.Vision)
		assert.Equal(t, "gemma4v", f.Vision.ProjectorType)
		assert.NotNil(t, f.Reader())
	})
	t.Run("missing file", func(t *testing.T) {
		f, err := Open(filepath.Join(t.TempDir(), "nope.gguf"))
		assert.Nil(t, f)
		assert.ErrorContains(t, err, "mmproj.Open")
	})
	t.Run("not a gguf", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "junk.gguf")
		require.NoError(t, os.WriteFile(p, make([]byte, 64), 0o644))
		f, err := Open(p)
		assert.Nil(t, f)
		assert.ErrorContains(t, err, "mmproj.Open")
	})
	t.Run("text model gguf is rejected", func(t *testing.T) {
		p := writeTestGGUF(t, []metaKV{mStr("general.architecture", "llama")}, nil)
		f, err := Open(p)
		assert.Nil(t, f)
		assert.ErrorContains(t, err, "not an mmproj")
	})
}

func TestNewFile(t *testing.T) {
	t.Run("nil reader", func(t *testing.T) {
		f, err := NewFile("x.gguf", nil)
		assert.Nil(t, f)
		assert.ErrorContains(t, err, "nil reader")
	})
	t.Run("not an mmproj mentions architecture", func(t *testing.T) {
		r := parseTestGGUF(t, []metaKV{mStr("general.architecture", "llama")}, nil)
		f, err := NewFile("x.gguf", r)
		assert.Nil(t, f)
		assert.ErrorContains(t, err, `general.architecture="llama"`)
	})
	t.Run("clip without any encoder flag", func(t *testing.T) {
		r := parseTestGGUF(t, []metaKV{mStr("general.architecture", "clip")}, nil)
		f, err := NewFile("x.gguf", r)
		assert.Nil(t, f)
		assert.ErrorContains(t, err, "neither a vision nor an audio")
	})
	t.Run("vision only", func(t *testing.T) {
		f, err := NewFile("x.gguf", parseTestGGUF(t, visionMetas(), nil))
		require.NoError(t, err)
		assert.Equal(t, "x.gguf", f.Path)
		assert.NotNil(t, f.Vision)
		assert.Nil(t, f.Audio)
	})
	t.Run("vision and audio", func(t *testing.T) {
		metas := append(visionMetas(),
			mBool("clip.has_audio_encoder", true),
			mStr("clip.audio.projector_type", "gemma4a"),
			mU32("clip.audio.num_mel_bins", 128))
		f, err := NewFile("x.gguf", parseTestGGUF(t, metas, nil))
		require.NoError(t, err)
		require.NotNil(t, f.Vision)
		require.NotNil(t, f.Audio)
		assert.Equal(t, "gemma4a", f.Audio.ProjectorType)
		assert.Equal(t, 128, f.Audio.NumMelBins)
	})
	t.Run("audio only", func(t *testing.T) {
		metas := []metaKV{mStr("general.type", "mmproj"), mBool("clip.has_audio_encoder", true)}
		f, err := NewFile("x.gguf", parseTestGGUF(t, metas, nil))
		require.NoError(t, err)
		assert.Nil(t, f.Vision)
		assert.NotNil(t, f.Audio)
	})
	t.Run("flag false yields no tower", func(t *testing.T) {
		metas := []metaKV{mStr("general.type", "mmproj"), mBool("clip.has_vision_encoder", false)}
		f, err := NewFile("x.gguf", parseTestGGUF(t, metas, nil))
		assert.Nil(t, f)
		assert.Error(t, err)
	})
}

func Test_projectorTypeKeys(t *testing.T) {
	t.Run("vision", func(t *testing.T) {
		assert.Equal(t, []string{"clip.vision.projector_type", "clip.projector_type"}, projectorTypeKeys(VISION))
	})
	t.Run("audio", func(t *testing.T) {
		assert.Equal(t, []string{"clip.audio.projector_type", "clip.projector_type"}, projectorTypeKeys(AUDIO))
	})
}

func Test_readEncoderConfig(t *testing.T) {
	t.Run("full vision config", func(t *testing.T) {
		c := readEncoderConfig(parseTestGGUF(t, visionMetas(), nil), VISION)
		require.NotNil(t, c)
		assert.Equal(t, "gemma4v", c.ProjectorType)
		assert.Equal(t, 768, c.EmbeddingDim)
		assert.Equal(t, 2, c.BlockCount)
		assert.Equal(t, 12, c.HeadCount)
		assert.Equal(t, 3072, c.FeedForwardDim)
		assert.Equal(t, 2560, c.ProjectionDim)
		assert.InDelta(t, 1e-6, c.LayerNormEps, 1e-9)
		assert.Equal(t, 16, c.PatchSize)
		assert.Equal(t, 224, c.ImageSize)
		assert.Equal(t, []float32{0.5, 0.5, 0.5}, c.ImageMean)
		assert.Equal(t, []float32{0.25, 0.25, 0.25}, c.ImageStd)
		assert.Equal(t, 0, c.NumMelBins)
	})
	t.Run("audio config ignores vision-only keys", func(t *testing.T) {
		metas := append(visionMetas(),
			mU32("clip.audio.num_mel_bins", 80),
			mU32("clip.audio.embedding_length", 1024),
			mU32("clip.audio.patch_size", 99))
		c := readEncoderConfig(parseTestGGUF(t, metas, nil), AUDIO)
		assert.Equal(t, 80, c.NumMelBins)
		assert.Equal(t, 1024, c.EmbeddingDim)
		assert.Equal(t, 0, c.PatchSize)
		assert.Nil(t, c.ImageMean)
	})
	t.Run("missing keys stay zero", func(t *testing.T) {
		c := readEncoderConfig(parseTestGGUF(t, nil, nil), VISION)
		assert.Equal(t, &EncoderConfig{}, c)
	})
	t.Run("legacy flat projector type", func(t *testing.T) {
		r := parseTestGGUF(t, []metaKV{mStr("clip.projector_type", "idefics3")}, nil)
		assert.Equal(t, "idefics3", readEncoderConfig(r, VISION).ProjectorType)
	})
	t.Run("per-modality projector type wins over flat", func(t *testing.T) {
		r := parseTestGGUF(t, []metaKV{mStr("clip.projector_type", "old"), mStr("clip.vision.projector_type", "new")}, nil)
		assert.Equal(t, "new", readEncoderConfig(r, VISION).ProjectorType)
	})
	t.Run("empty per-modality type falls back to flat", func(t *testing.T) {
		r := parseTestGGUF(t, []metaKV{mStr("clip.projector_type", "old"), mStr("clip.vision.projector_type", "")}, nil)
		assert.Equal(t, "old", readEncoderConfig(r, VISION).ProjectorType)
	})
}

func TestFile_Config(t *testing.T) {
	f := &File{Vision: &EncoderConfig{ProjectorType: "v"}, Audio: &EncoderConfig{ProjectorType: "a"}}
	t.Run("vision", func(t *testing.T) { assert.Same(t, f.Vision, f.Config(VISION)) })
	t.Run("audio", func(t *testing.T) { assert.Same(t, f.Audio, f.Config(AUDIO)) })
	t.Run("unknown modality defaults to vision", func(t *testing.T) { assert.Same(t, f.Vision, f.Config(Modality("x"))) })
	t.Run("absent tower is nil", func(t *testing.T) { assert.Nil(t, (&File{}).Config(AUDIO)) })
	t.Run("nil receiver", func(t *testing.T) {
		var nf *File
		assert.Nil(t, nf.Config(VISION))
	})
}

func TestFile_Reader(t *testing.T) {
	t.Run("returns the underlying reader", func(t *testing.T) {
		r := parseTestGGUF(t, visionMetas(), nil)
		f, err := NewFile("x", r)
		require.NoError(t, err)
		assert.Same(t, r, f.Reader())
	})
	t.Run("zero file has nil reader", func(t *testing.T) {
		assert.Nil(t, (&File{}).Reader())
	})
}

func TestFile_TensorDims(t *testing.T) {
	r := parseTestGGUF(t, visionMetas(), []tensorKV{{name: "v.w", dims: []uint64{3, 4}, data: make([]float32, 12)}})
	f, err := NewFile("x", r)
	require.NoError(t, err)
	t.Run("existing tensor", func(t *testing.T) {
		dims, ok := f.TensorDims("v.w")
		assert.True(t, ok)
		assert.Equal(t, []uint64{3, 4}, dims)
	})
	t.Run("missing tensor", func(t *testing.T) {
		dims, ok := f.TensorDims("nope")
		assert.False(t, ok)
		assert.Nil(t, dims)
	})
	t.Run("nil receiver", func(t *testing.T) {
		var nf *File
		_, ok := nf.TensorDims("v.w")
		assert.False(t, ok)
	})
	t.Run("nil reader", func(t *testing.T) {
		_, ok := (&File{}).TensorDims("v.w")
		assert.False(t, ok)
	})
}

func TestFile_BlockCount(t *testing.T) {
	tensors := []tensorKV{
		f32t("v.blk.0.attn", 1, 0), f32t("v.blk.1.attn", 1, 0), f32t("v.blk.4.attn", 1, 0),
		f32t("a.blk.2.attn", 1, 0),
		f32t("v.blk.x.attn", 1, 0), f32t("v.blk.7", 1, 0), f32t("v.other.9.attn", 1, 0),
	}
	f, err := NewFile("x", parseTestGGUF(t, visionMetas(), tensors))
	require.NoError(t, err)
	t.Run("vision uses highest index plus one", func(t *testing.T) { assert.Equal(t, 5, f.BlockCount(VISION)) })
	t.Run("audio counts only a. prefix", func(t *testing.T) { assert.Equal(t, 3, f.BlockCount(AUDIO)) })
	t.Run("no block tensors", func(t *testing.T) {
		g, err := NewFile("x", parseTestGGUF(t, visionMetas(), []tensorKV{f32t("v.w", 1, 0)}))
		require.NoError(t, err)
		assert.Equal(t, 0, g.BlockCount(VISION))
	})
	t.Run("nil receiver", func(t *testing.T) {
		var nf *File
		assert.Equal(t, 0, nf.BlockCount(VISION))
	})
	t.Run("nil reader", func(t *testing.T) { assert.Equal(t, 0, (&File{}).BlockCount(VISION)) })
}

func TestFile_ReleasePageCache(t *testing.T) {
	t.Run("nil receiver", func(t *testing.T) {
		var nf *File
		assert.NoError(t, nf.ReleasePageCache())
	})
	t.Run("nil reader", func(t *testing.T) { assert.NoError(t, (&File{}).ReleasePageCache()) })
	t.Run("in-memory reader", func(t *testing.T) {
		f, err := NewFile("x", parseTestGGUF(t, visionMetas(), []tensorKV{f32t("v.w", 8, 0)}))
		require.NoError(t, err)
		assert.NoError(t, f.ReleasePageCache())
	})
	t.Run("file backed reader", func(t *testing.T) {
		f, err := Open(writeTestGGUF(t, visionMetas(), []tensorKV{f32t("v.w", 8, 0)}))
		require.NoError(t, err)
		t.Cleanup(func() { _ = f.Close() })
		assert.NoError(t, f.ReleasePageCache())
	})
}

func TestFile_Close(t *testing.T) {
	t.Run("nil receiver", func(t *testing.T) {
		var nf *File
		assert.NoError(t, nf.Close())
	})
	t.Run("nil reader", func(t *testing.T) { assert.NoError(t, (&File{}).Close()) })
	t.Run("in-memory reader", func(t *testing.T) {
		f, err := NewFile("x", parseTestGGUF(t, visionMetas(), nil))
		require.NoError(t, err)
		assert.NoError(t, f.Close())
	})
	t.Run("file backed reader, idempotent", func(t *testing.T) {
		f, err := Open(writeTestGGUF(t, visionMetas(), []tensorKV{f32t("v.w", 8, 0)}))
		require.NoError(t, err)
		assert.NoError(t, f.Close())
		assert.NoError(t, f.Close())
	})
}
