package embed

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestIsGemma2Dir(t *testing.T) {
	t.Run("true for an embedding_gemma2 checkpoint", func(t *testing.T) {
		assert.True(t, isGemma2Dir(synthGemma2Dir(t, synthOpts{})))
	})

	t.Run("false for a missing directory", func(t *testing.T) {
		assert.False(t, isGemma2Dir(filepath.Join(t.TempDir(), "nope")))
	})

	t.Run("false for a directory without config.json", func(t *testing.T) {
		assert.False(t, isGemma2Dir(t.TempDir()))
	})

	t.Run("false for malformed config.json", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.WriteFile(filepath.Join(dir, "config.json"), []byte("{not json"), 0o644))
		assert.False(t, isGemma2Dir(dir))
	})

	t.Run("false for another model_type", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{"model_type":"bert"}`), 0o644))
		assert.False(t, isGemma2Dir(dir))
	})

	t.Run("false when model_type is absent", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{}`), 0o644))
		assert.False(t, isGemma2Dir(dir))
	})
}

func TestOpenGemma2Checkpoint(t *testing.T) {
	t.Run("opens a checkpoint and parses its config", func(t *testing.T) {
		dir := synthGemma2Dir(t, synthOpts{Vision: true, Audio: true})
		ck, err := openGemma2Checkpoint(dir)
		require.NoError(t, err)
		require.NotNil(t, ck)
		defer ck.Close()

		assert.Equal(t, dir, ck.Dir)
		assert.Equal(t, "embedding_gemma2", ck.Cfg.ModelType)
		assert.Equal(t, synthHidden, ck.Cfg.Text.HiddenSize)
		assert.Equal(t, synthLayers, ck.Cfg.Text.NumLayers)
		assert.Equal(t, []string{"sliding_attention", "full_attention"}, ck.Cfg.Text.LayerTypes)
		assert.EqualValues(t, synthBOSID, ck.Cfg.Text.BOSTokenID)
		assert.EqualValues(t, synthImageID, ck.Cfg.ImageTokenID)
		assert.EqualValues(t, synthEOAID, ck.Cfg.EOATokenID)
		require.NotNil(t, ck.Cfg.Vision)
		assert.Equal(t, synthPatch, ck.Cfg.Vision.PatchSize)
		require.NotNil(t, ck.Cfg.Audio)
		assert.Equal(t, []int{synthCh0, synthCh1}, ck.Cfg.Audio.SubsamplingConvChannels)
		assert.True(t, ck.Reader.HasTensor("language_model.norm.weight"))
	})

	t.Run("text-only checkpoint has no vision or audio config", func(t *testing.T) {
		ck, err := openGemma2Checkpoint(synthGemma2Dir(t, synthOpts{}))
		require.NoError(t, err)
		defer ck.Close()
		assert.Nil(t, ck.Cfg.Vision)
		assert.Nil(t, ck.Cfg.Audio)
	})

	t.Run("missing config.json errors", func(t *testing.T) {
		_, err := openGemma2Checkpoint(t.TempDir())
		assert.ErrorContains(t, err, "read config.json")
	})

	t.Run("malformed config.json errors", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.WriteFile(filepath.Join(dir, "config.json"), []byte("{oops"), 0o644))
		_, err := openGemma2Checkpoint(dir)
		assert.ErrorContains(t, err, "parse config.json")
	})

	t.Run("wrong model_type errors", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{"model_type":"bert"}`), 0o644))
		_, err := openGemma2Checkpoint(dir)
		assert.ErrorContains(t, err, "not embedding_gemma2")
	})

	t.Run("missing model.safetensors errors", func(t *testing.T) {
		dir := synthGemma2Dir(t, synthOpts{})
		require.NoError(t, os.Remove(filepath.Join(dir, "model.safetensors")))
		_, err := openGemma2Checkpoint(dir)
		assert.ErrorContains(t, err, "open model.safetensors")
	})
}

func TestGemma2Checkpoint_Close(t *testing.T) {
	t.Run("nil checkpoint is a no-op", func(t *testing.T) {
		var ck *gemma2Checkpoint
		assert.NoError(t, ck.Close())
	})

	t.Run("checkpoint without reader is a no-op", func(t *testing.T) {
		assert.NoError(t, (&gemma2Checkpoint{}).Close())
	})

	t.Run("closes an opened checkpoint", func(t *testing.T) {
		ck, err := openGemma2Checkpoint(synthGemma2Dir(t, synthOpts{}))
		require.NoError(t, err)
		assert.NoError(t, ck.Close())
	})
}

func Test_modelPrefixProvider_strip(t *testing.T) {
	p := modelPrefixProvider{}
	tests := []struct{ in, want string }{
		{"model.vision_tower.x", "vision_tower.x"},
		{"vision_tower.x", "vision_tower.x"},
		{"model.model.x", "model.x"},
		{"", ""},
		{"modelx", "modelx"},
	}
	for _, tc := range tests {
		t.Run(tc.in, func(t *testing.T) {
			assert.Equal(t, tc.want, p.strip(tc.in))
		})
	}
}

func Test_modelPrefixProvider_HasTensor(t *testing.T) {
	ck, err := openGemma2Checkpoint(synthGemma2Dir(t, synthOpts{}))
	require.NoError(t, err)
	defer ck.Close()
	p := modelPrefixProvider{inner: ck.Reader}

	t.Run("prefixed name resolves", func(t *testing.T) {
		assert.True(t, p.HasTensor("model.language_model.norm.weight"))
	})
	t.Run("bare name resolves too", func(t *testing.T) {
		assert.True(t, p.HasTensor("language_model.norm.weight"))
	})
	t.Run("unknown tensor is absent", func(t *testing.T) {
		assert.False(t, p.HasTensor("model.language_model.nope"))
	})
}

func Test_modelPrefixProvider_TensorNames(t *testing.T) {
	ck, err := openGemma2Checkpoint(synthGemma2Dir(t, synthOpts{}))
	require.NoError(t, err)
	defer ck.Close()
	p := modelPrefixProvider{inner: ck.Reader}

	names := p.TensorNames()
	inner := ck.Reader.TensorNames()
	require.Len(t, names, len(inner))
	require.NotEmpty(t, names)
	want := make([]string, len(inner))
	for i, n := range inner {
		want[i] = "model." + n
	}
	for _, n := range names {
		assert.True(t, strings.HasPrefix(n, "model."), n)
	}
	assert.ElementsMatch(t, want, names)
}

func Test_modelPrefixProvider_GetTensorFloat32(t *testing.T) {
	ck, err := openGemma2Checkpoint(synthGemma2Dir(t, synthOpts{}))
	require.NoError(t, err)
	defer ck.Close()
	p := modelPrefixProvider{inner: ck.Reader}

	t.Run("prefixed read equals bare read", func(t *testing.T) {
		want, err := ck.Reader.GetTensorFloat32("language_model.norm.weight")
		require.NoError(t, err)
		got, err := p.GetTensorFloat32("model.language_model.norm.weight")
		require.NoError(t, err)
		assert.Len(t, got, synthHidden)
		assert.Equal(t, want, got)
	})

	t.Run("unknown tensor errors", func(t *testing.T) {
		_, err := p.GetTensorFloat32("model.does.not.exist")
		assert.Error(t, err)
	})
}
