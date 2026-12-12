package extract

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestLoadGliner(t *testing.T) {
	ctx, eng := newCPUCtx(t)

	t.Run("missing directory errors on the companion config file", func(t *testing.T) {
		g, err := LoadGliner(ctx, eng, filepath.Join(t.TempDir(), "does-not-exist"))
		assert.Nil(t, g)
		assert.ErrorContains(t, err, "gliner_extra_config.json")
	})

	t.Run("directory exists but has no gliner_extra_config.json", func(t *testing.T) {
		dir := t.TempDir()
		g, err := LoadGliner(ctx, eng, dir)
		assert.Nil(t, g)
		assert.ErrorContains(t, err, "gliner_extra_config.json")
	})

	t.Run("malformed gliner_extra_config.json errors", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.WriteFile(filepath.Join(dir, "gliner_extra_config.json"), []byte("{not valid json"), 0644))
		g, err := LoadGliner(ctx, eng, dir)
		assert.Nil(t, g)
		assert.ErrorContains(t, err, "gliner_extra_config.json")
	})

	t.Run("valid companion config but no HF encoder files errors from the encoder loader", func(t *testing.T) {
		dir := t.TempDir()
		validExtra := `{"class_token_index":1,"sep_marker_index":2,"gliner_hidden_size":8,"max_width":4}`
		require.NoError(t, os.WriteFile(filepath.Join(dir, "gliner_extra_config.json"), []byte(validExtra), 0644))
		g, err := LoadGliner(ctx, eng, dir)
		assert.Nil(t, g)
		assert.Error(t, err)
		assert.NotContains(t, err.Error(), "gliner_extra_config.json", "should fail past the companion-config stage, inside the HF encoder loader")
	})

	t.Run("synthetic checkpoint loads every head tensor with the configured dimensions", func(t *testing.T) {
		g, err := LoadGliner(ctx, eng, synthGlinerDir(t))
		require.NoError(t, err)
		require.NotNil(t, g)
		defer g.Close()

		assert.Equal(t, synthHidden, g.hiddenDim)
		assert.Equal(t, synthGlinerDim, g.glinerHiddenDim)
		assert.Equal(t, int32(synthClassTok), g.cfg.ClassTokenIndex)
		assert.Equal(t, int32(synthSepTok), g.cfg.SepMarkerIndex)
		assert.Equal(t, synthMaxWidth, g.spanRep.MaxWidth)
		assert.NotNil(t, g.dProjW)
		assert.NotNil(t, g.dProjB)
		assert.Equal(t, synthGlinerDim/2, g.lstmFwd.HiddenDim)
		assert.Equal(t, synthGlinerDim/2, g.lstmBwd.HiddenDim)
		assert.Equal(t, synthGlinerDim, g.lstmFwd.InputDim)
		assert.Equal(t, 2*synthGlinerDim, g.spanRep.OutProject.InDim)
		assert.Equal(t, 4*synthGlinerDim, g.promptRepMLP.MidDim)
	})

	missing := []string{
		"token_rep_layer.projection.weight",
		"token_rep_layer.projection.bias",
		"span_rep_layer.span_rep_layer.project_start.0.weight",
		"span_rep_layer.span_rep_layer.project_end.3.bias",
		"span_rep_layer.span_rep_layer.out_project.0.bias",
		"prompt_rep_layer.3.weight",
		"rnn.lstm.weight_ih_l0",
		"rnn.lstm.weight_hh_l0",
		"rnn.lstm.bias_ih_l0",
		"rnn.lstm.bias_hh_l0",
		"rnn.lstm.weight_ih_l0_reverse",
	}
	for _, name := range missing {
		t.Run("synthetic checkpoint without tensor "+name+" errors", func(t *testing.T) {
			tensors := synthGlinerTensors()
			delete(tensors, name)
			dir := writeSynthDir(t, tensors, "gliner_extra_config.json", map[string]any{
				"class_token_index": synthClassTok, "sep_marker_index": synthSepTok,
				"gliner_hidden_size": synthGlinerDim, "max_width": synthMaxWidth,
			})
			g, err := LoadGliner(ctx, eng, dir)
			assert.Nil(t, g)
			assert.ErrorContains(t, err, name)
		})
	}

	t.Run("real checkpoint", func(t *testing.T) {
		dir := requireCheckpoint(t)

		g, err := LoadGliner(ctx, eng, dir)
		require.NoError(t, err)
		require.NotNil(t, g)
		defer g.Close()

		assert.Greater(t, g.hiddenDim, 0)
		assert.Greater(t, g.glinerHiddenDim, 0)
		assert.NotNil(t, g.dProjW)
		assert.NotNil(t, g.dProjB)
		assert.NotNil(t, g.lstmFwd.dWeightIH)
		assert.NotNil(t, g.lstmBwd.dWeightIH)
		assert.Equal(t, g.glinerHiddenDim/2, g.lstmFwd.HiddenDim)
		assert.Equal(t, g.cfg.MaxWidth, g.spanRep.MaxWidth)
	})
}

func TestLoadedGliner_Close(t *testing.T) {
	t.Run("synthetic checkpoint closes without panicking", func(t *testing.T) {
		ctx, eng := newCPUCtx(t)
		g, err := LoadGliner(ctx, eng, synthGlinerDir(t))
		require.NoError(t, err)
		require.NotNil(t, g)

		assert.NotPanics(t, func() { g.Close() })
	})

	t.Run("real checkpoint closes without panicking", func(t *testing.T) {
		dir := requireCheckpoint(t)
		ctx, eng := newCPUCtx(t)

		g, err := LoadGliner(ctx, eng, dir)
		require.NoError(t, err)
		require.NotNil(t, g)

		assert.NotPanics(t, func() { g.Close() })
	})
}

func TestBytesToF32(t *testing.T) {
	t.Run("decodes little-endian float32 values", func(t *testing.T) {
		values := []float32{0, 1, -1, 3.14159, -0.5, 1e10, -1e-10}
		buf := make([]byte, len(values)*4)
		for i, v := range values {
			binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
		}

		got := bytesToF32(buf)
		assert.Equal(t, values, got)
	})

	t.Run("empty and nil input give an empty slice", func(t *testing.T) {
		assert.Empty(t, bytesToF32(nil))
		assert.Empty(t, bytesToF32([]byte{}))
	})

	t.Run("trailing partial float is ignored", func(t *testing.T) {
		buf := make([]byte, 6)
		binary.LittleEndian.PutUint32(buf, math.Float32bits(2.5))
		assert.Equal(t, []float32{2.5}, bytesToF32(buf))
	})
}
