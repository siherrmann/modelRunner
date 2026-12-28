package mlp

import (
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/siherrmann/modelrunner/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestMLP_Save(t *testing.T) {
	m, _ := NewMLP(smallSpec(model.TABULAR_BINARY, model.TABULAR_ACT_GELU, 1), 5)
	m.FitStandardization(randRows(10, 3, 2))
	m.Meta["features"] = "a,b,c"
	p := filepath.Join(t.TempDir(), "m.safetensors")
	require.NoError(t, m.Save(p))
	b, err := os.ReadFile(p)
	require.NoError(t, err)
	hl := binary.LittleEndian.Uint64(b[:8])
	assert.Equal(t, uint64(0), (8+hl)%8, "data section 8-byte aligned")
	assert.Contains(t, string(b[8:8+hl]), `"layers.0.weight"`)
	t.Run("reports a target that cannot be written", func(t *testing.T) {
		assert.Error(t, m.Save(filepath.Join(t.TempDir(), "no", "such", "dir")))
	})
}

func TestLoadMLP(t *testing.T) {
	dir := t.TempDir()
	m, _ := NewMLP(smallSpec(model.TABULAR_MULTICLASS, model.TABULAR_ACT_SILU, 3), 5)
	m.FitStandardization(randRows(10, 3, 2))
	m.Meta["features"] = "a,b,c"
	p := filepath.Join(dir, "m.safetensors")
	require.NoError(t, m.Save(p))
	t.Run("round trip", func(t *testing.T) {
		got, err := LoadMLP(p)
		require.NoError(t, err)
		assert.Equal(t, m.Spec, got.Spec)
		assert.Equal(t, m.W, got.W)
		assert.Equal(t, m.B, got.B)
		assert.Equal(t, m.Mean, got.Mean)
		assert.Equal(t, m.Std, got.Std)
		assert.Equal(t, "a,b,c", got.Meta["features"])
	})
	t.Run("errors", func(t *testing.T) {
		_, err := LoadMLP(filepath.Join(dir, "missing"))
		assert.Error(t, err)
		bad := filepath.Join(dir, "bad")
		require.NoError(t, os.WriteFile(bad, []byte{1, 2, 3}, 0o600))
		_, err = LoadMLP(bad)
		assert.Error(t, err)
		huge := filepath.Join(dir, "huge")
		require.NoError(t, os.WriteFile(huge, []byte{255, 255, 255, 255, 0, 0, 0, 0, '{'}, 0o600))
		_, err = LoadMLP(huge)
		assert.Error(t, err)
		other := filepath.Join(dir, "other")
		hdr := []byte(`{"__metadata__":{"format":"something else"}}`)
		buf := binary.LittleEndian.AppendUint64(nil, uint64(len(hdr)))
		require.NoError(t, os.WriteFile(other, append(buf, hdr...), 0o600))
		_, err = LoadMLP(other)
		assert.Error(t, err)
	})
	t.Run("damaged files", func(t *testing.T) {
		good, err := os.ReadFile(p)
		require.NoError(t, err)
		hl := binary.LittleEndian.Uint64(good[:8])
		// rewrite returns the file with a changed header.
		rewrite := func(change func(h map[string]any)) []byte {
			var h map[string]any
			require.NoError(t, json.Unmarshal(good[8:8+hl], &h))
			change(h)
			hb, err := json.Marshal(h)
			require.NoError(t, err)
			return append(append(binary.LittleEndian.AppendUint64(nil, uint64(len(hb))), hb...), good[8+hl:]...)
		}
		meta := func(key, value string) []byte {
			return rewrite(func(h map[string]any) { h["__metadata__"].(map[string]any)[key] = value })
		}
		cases := map[string]struct {
			file []byte
			want string
		}{
			"header longer than the file": {append([]byte{0xFF, 0xFF, 0xFF}, good[3:]...), "exceeds file"},
			"header that is no JSON":      {append(append(append([]byte(nil), good[:8]...), '!'), good[9:]...), "header: "},
			"no metadata":                 {rewrite(func(h map[string]any) { delete(h, "__metadata__") }), "metadata: "},
			"another format":              {meta("format", "pt"), `not a modelrunner MLP (format "pt")`},
			"spec that is no JSON":        {meta("spec", "{"), "spec: "},
			"spec without inputs":         {meta("spec", "{}"), ""},
			"data cut off":                {good[:len(good)-4], "tensor norm.std has dtype F32 / wrong size"},
		}
		for _, name := range []string{"layers.0.weight", "layers.2.bias", "norm.mean", "norm.std"} {
			cases["without "+name] = struct {
				file []byte
				want string
			}{rewrite(func(h map[string]any) { delete(h, name) }), "tensor " + name + " missing"}
		}
		for name, c := range cases {
			t.Run(name, func(t *testing.T) {
				path := filepath.Join(t.TempDir(), "m.safetensors")
				require.NoError(t, os.WriteFile(path, c.file, 0o600))
				_, err := LoadMLP(path)
				assert.ErrorContains(t, err, c.want)
			})
		}
	})
}
