package extract

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestLoadGlirel(t *testing.T) {
	ctx, eng := newCPUCtx(t)

	t.Run("missing directory errors on the companion config file", func(t *testing.T) {
		g, err := LoadGlirel(ctx, eng, filepath.Join(t.TempDir(), "does-not-exist"))
		assert.Nil(t, g)
		assert.ErrorContains(t, err, "glirel_extra_config.json")
	})

	t.Run("malformed glirel_extra_config.json errors", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.WriteFile(filepath.Join(dir, "glirel_extra_config.json"), []byte("{nope"), 0o644))
		g, err := LoadGlirel(ctx, eng, dir)
		assert.Nil(t, g)
		assert.ErrorContains(t, err, "glirel_extra_config.json")
	})

	t.Run("valid companion config but no HF encoder files errors from the encoder loader", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.WriteFile(filepath.Join(dir, "glirel_extra_config.json"),
			[]byte(`{"rel_token_index":1,"sep_marker_index":2,"glirel_hidden_size":8}`), 0o644))
		g, err := LoadGlirel(ctx, eng, dir)
		assert.Nil(t, g)
		require.Error(t, err)
		assert.NotContains(t, err.Error(), "glirel_extra_config.json")
	})

	t.Run("synthetic checkpoint loads every head with the configured dimensions", func(t *testing.T) {
		g, err := LoadGlirel(ctx, eng, synthGlirelDir(t))
		require.NoError(t, err)
		require.NotNil(t, g)
		defer g.Close()

		assert.Equal(t, synthHidden, g.hiddenDim)
		assert.Equal(t, synthGlinerDim, g.glirelHiddenDim)
		assert.Equal(t, int32(synthClassTok), g.cfg.RelTokenIndex)
		assert.Equal(t, int32(synthSepTok), g.cfg.SepMarkerIndex)
		assert.NotNil(t, g.dProjW)
		assert.NotNil(t, g.dProjB)
		assert.Equal(t, 2*synthGlinerDim, g.spanOut.InDim)
		assert.Equal(t, 2*synthGlinerDim, g.pairOut.InDim)
		assert.Equal(t, synthGlinerDim, g.projectStart.InDim)
		assert.Equal(t, synthGlinerDim/2, g.lstmFwd.HiddenDim)
		assert.Equal(t, synthGlinerDim/2, g.lstmBwd.HiddenDim)
	})

	missing := []string{
		"token_rep_layer.projection.weight",
		"token_rep_layer.projection.bias",
		"prompt_rep_layer.0.weight",
		"span_rep_layer.rel_rep_layer.span_marker.project_start.0.weight",
		"span_rep_layer.rel_rep_layer.span_marker.project_end.3.weight",
		"span_rep_layer.rel_rep_layer.span_marker.out_project.3.bias",
		"span_rep_layer.rel_rep_layer.out_project.0.bias",
		"rnn.lstm.weight_ih_l0",
		"rnn.lstm.bias_hh_l0_reverse",
	}
	for _, name := range missing {
		t.Run("synthetic checkpoint without tensor "+name+" errors", func(t *testing.T) {
			tensors := synthGlirelTensors()
			delete(tensors, name)
			dir := writeSynthDir(t, tensors, "glirel_extra_config.json", map[string]any{
				"rel_token_index": synthClassTok, "sep_marker_index": synthSepTok,
				"glirel_hidden_size": synthGlinerDim,
			})
			g, err := LoadGlirel(ctx, eng, dir)
			assert.Nil(t, g)
			assert.ErrorContains(t, err, name)
		})
	}
}

func TestLoadedGlirel_Close(t *testing.T) {
	t.Run("synthetic checkpoint closes without panicking", func(t *testing.T) {
		ctx, eng := newCPUCtx(t)
		g, err := LoadGlirel(ctx, eng, synthGlirelDir(t))
		require.NoError(t, err)
		assert.NotPanics(t, func() { g.Close() })
	})
}
