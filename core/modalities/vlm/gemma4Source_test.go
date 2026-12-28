package vlm

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/model"
)

func TestGemma4VisionSource(t *testing.T) {
	t.Run("safetensors path reads the sibling config.json", func(t *testing.T) {
		dir := t.TempDir()
		path := filepath.Join(dir, "model.safetensors")
		// minimal valid safetensors: 8 byte little endian header length then "{}"
		require.NoError(t, os.WriteFile(path, append([]byte{2, 0, 0, 0, 0, 0, 0, 0}, []byte("{}")...), 0o644))
		cfgDoc := gemma4ConfigMap(2560, 768, 16, 12, 64, 3072, 16, 280)
		b, errJ := json.Marshal(cfgDoc)
		require.NoError(t, errJ)
		require.NoError(t, os.WriteFile(filepath.Join(dir, "config.json"), b, 0o644))
		provider, closer, spec, err := gemma4VisionSource(path, "")
		require.NoError(t, err)
		defer closer.Close()
		assert.NotNil(t, provider)
		v := model.PresetGemma4E4B().Vision
		assert.Equal(t, v.VisionDim, spec.HiddenDim)
		assert.Equal(t, v.NumVisionLayers, spec.NumLayers)
		assert.Equal(t, v.LLMHiddenDim, spec.LLMHiddenDim)
		assert.Equal(t, v.MaxSoftTokens, spec.MaxSoftTokens)
	})
	t.Run("safetensors without config.json is an error", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "model.safetensors")
		require.NoError(t, os.WriteFile(path, append([]byte{2, 0, 0, 0, 0, 0, 0, 0}, []byte("{}")...), 0o644))
		_, _, _, err := gemma4VisionSource(path, "")
		require.Error(t, err)
		assert.ErrorContains(t, err, "config.json")
	})
	t.Run("E2B like config yields a smaller spec", func(t *testing.T) {
		dir := t.TempDir()
		path := filepath.Join(dir, "model.safetensors")
		require.NoError(t, os.WriteFile(path, append([]byte{2, 0, 0, 0, 0, 0, 0, 0}, []byte("{}")...), 0o644))
		b, errJ := json.Marshal(gemma4ConfigMap(1536, 512, 12, 8, 64, 2048, 14, 140))
		require.NoError(t, errJ)
		require.NoError(t, os.WriteFile(filepath.Join(dir, "config.json"), b, 0o644))
		_, closer, spec, err := gemma4VisionSource(path, "")
		require.NoError(t, err)
		defer closer.Close()
		assert.Equal(t, 1536, spec.LLMHiddenDim)
		assert.Equal(t, 512, spec.HiddenDim)
		assert.Equal(t, 14, spec.PatchSize)
	})
	t.Run("missing safetensors file", func(t *testing.T) {
		_, _, _, err := gemma4VisionSource(filepath.Join(t.TempDir(), "none.safetensors"), "")
		require.Error(t, err)
		assert.ErrorContains(t, err, "loading vision checkpoint")
	})
	t.Run("mmproj path builds provider and spec", func(t *testing.T) {
		path, _ := syntheticGemma4MMProj(t, 64, false, nil)
		provider, closer, spec, err := gemma4VisionSource("ignored", path)
		require.NoError(t, err)
		defer closer.Close()
		assert.True(t, provider.HasTensor("model.vision_tower.patch_embedder.input_proj.weight"))
		assert.Equal(t, 64, spec.LLMHiddenDim)
	})
	t.Run("missing mmproj file", func(t *testing.T) {
		_, _, _, err := gemma4VisionSource("ignored", filepath.Join(t.TempDir(), "none.gguf"))
		assert.Error(t, err)
	})
	t.Run("mmproj with the wrong projector type is closed and rejected", func(t *testing.T) {
		path, _ := syntheticGemma4MMProj(t, 64, false, func(m map[string]any) { m["clip.vision.projector_type"] = "idefics3" })
		_, _, _, err := gemma4VisionSource("ignored", path)
		require.Error(t, err)
		assert.ErrorContains(t, err, "not gemma4v")
	})
}

// writeTinySafetensors writes a minimal valid safetensors file plus a sibling
// config.json document and returns the safetensors path.
func writeTinySafetensors(t *testing.T, cfgDoc map[string]any) string {
	t.Helper()
	dir := t.TempDir()
	path := filepath.Join(dir, "model.safetensors")
	require.NoError(t, os.WriteFile(path, append([]byte{2, 0, 0, 0, 0, 0, 0, 0}, []byte("{}")...), 0o644))
	if cfgDoc != nil {
		b, err := json.Marshal(cfgDoc)
		require.NoError(t, err)
		require.NoError(t, os.WriteFile(filepath.Join(dir, "config.json"), b, 0o644))
	}
	return path
}

func TestGemma4AudioSource(t *testing.T) {
	t.Run("safetensors path reads the audio block of the sibling config.json", func(t *testing.T) {
		path := writeTinySafetensors(t, gemma4AudioConfigDoc())
		provider, closer, spec, err := gemma4AudioSource(path, "")
		require.NoError(t, err)
		defer closer.Close()
		assert.NotNil(t, provider)
		assert.Equal(t, 1024, spec.HiddenDim)
		assert.Equal(t, 2560, spec.LLMHiddenDim)
	})
	t.Run("a config without an audio block is an error", func(t *testing.T) {
		doc := gemma4AudioConfigDoc()
		delete(doc, "audio_config")
		_, _, _, err := gemma4AudioSource(writeTinySafetensors(t, doc), "")
		assert.ErrorContains(t, err, "no audio tower")
	})
	t.Run("safetensors without config.json is an error", func(t *testing.T) {
		_, _, _, err := gemma4AudioSource(writeTinySafetensors(t, nil), "")
		assert.ErrorContains(t, err, "config.json")
	})
	t.Run("missing safetensors file", func(t *testing.T) {
		dir := t.TempDir()
		b, err := json.Marshal(gemma4AudioConfigDoc())
		require.NoError(t, err)
		require.NoError(t, os.WriteFile(filepath.Join(dir, "config.json"), b, 0o644))
		_, _, _, err = gemma4AudioSource(filepath.Join(dir, "none.safetensors"), "")
		assert.ErrorContains(t, err, "loading audio checkpoint")
	})
	t.Run("mmproj path builds provider and spec", func(t *testing.T) {
		path, _ := syntheticGemma4MMProj(t, 64, true, nil)
		provider, closer, spec, err := gemma4AudioSource("ignored", path)
		require.NoError(t, err)
		defer closer.Close()
		assert.True(t, provider.HasTensor("model.audio_tower.layers.0.norm_out.weight"))
		assert.Equal(t, 64, spec.LLMHiddenDim)
	})
	t.Run("mmproj without an audio tower is rejected", func(t *testing.T) {
		path, _ := syntheticGemma4MMProj(t, 64, false, nil)
		_, _, _, err := gemma4AudioSource("ignored", path)
		assert.ErrorContains(t, err, "no audio encoder")
	})
	t.Run("missing mmproj file", func(t *testing.T) {
		_, _, _, err := gemma4AudioSource("ignored", filepath.Join(t.TempDir(), "none.gguf"))
		assert.Error(t, err)
	})
}
