package tts

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/formats/safetensors"
)

const (
	TEST_VOICE_DIR  = "../../../.cache/pocket-tts/voices"
	TEST_MODEL_PATH = "../../../.cache/pocket-tts/model.safetensors"
	TEST_SPM_PATH   = "../../../.cache/pocket-tts/tokenizer.model"
)

// testVoiceDir / testModelPath are the staged Kyutai Pocket TTS
// checkpoint, following this repo's convention that model files are put
// in .cache by hand (nothing here has the rights to fetch one). Tests
// skip when they are absent.

// refLoadVoiceRealCheckpoint is the real-checkpoint scenario of TestLoadVoice.
func refLoadVoiceRealCheckpoint(t *testing.T) {
	requireE2E(t)
	if _, err := os.Stat(TEST_VOICE_DIR); err != nil {
		t.Skipf("skipping: no staged voices at %s", TEST_VOICE_DIR)
	}
	cfg := EnglishConfig()

	peter, err := LoadVoice(TEST_VOICE_DIR, DEFAULT_VOICE, cfg)
	require.NoError(t, err)
	assert.Equal(t, DEFAULT_VOICE, peter.Name)
	assert.Equal(t, 76, peter.PrefixLen, "peter_yearsley's cache is 76 positions")
	require.Len(t, peter.K, cfg.NumLayers)
	for l := range peter.K {
		assert.Len(t, peter.K[l], peter.PrefixLen*cfg.NumHeads*cfg.HeadDim())
		assert.Len(t, peter.V[l], peter.PrefixLen*cfg.NumHeads*cfg.HeadDim())
	}

	alba, err := LoadVoice(TEST_VOICE_DIR, "alba", cfg)
	if err != nil {
		t.Skipf("skipping the differing-length half: %v", err)
	}
	assert.Equal(t, 126, alba.PrefixLen, "alba's cache is 126 positions")
	assert.NotEqual(t, peter.PrefixLen, alba.PrefixLen,
		"the prefix length is per-voice -- this is the assertion that stops someone hardcoding it")
}

func refListVoicesRealCheckpoint(t *testing.T) {
	requireE2E(t)
	if _, err := os.Stat(TEST_VOICE_DIR); err != nil {
		t.Skipf("skipping: no staged voices at %s", TEST_VOICE_DIR)
	}
	names, err := ListVoices(TEST_VOICE_DIR)
	require.NoError(t, err)
	assert.Contains(t, names, DEFAULT_VOICE)
}

func writeVoiceEntries(t *testing.T, path string, entries []safetensors.Entry) {
	t.Helper()
	require.NoError(t, os.MkdirAll(filepath.Dir(path), 0o755))
	require.NoError(t, safetensors.WriteFile(path, entries))
}

func TestLoadVoice(t *testing.T) {
	cfg := tinyConfig()
	perPos := cfg.NumHeads * cfg.HeadDim()

	t.Run("directory plus name", func(t *testing.T) {
		dir := t.TempDir()
		writeTinyVoice(t, filepath.Join(dir, "alba.safetensors"), cfg, 3)
		v, err := LoadVoice(dir, "alba", cfg)
		require.NoError(t, err)
		assert.Equal(t, "alba", v.Name)
		assert.Equal(t, 3, v.PrefixLen)
		assert.Equal(t, cfg.NumHeads, v.NumHeads)
		assert.Equal(t, cfg.HeadDim(), v.HeadDim)
		require.Len(t, v.K, cfg.NumLayers)
		require.Len(t, v.V, cfg.NumLayers)
		for l := range v.K {
			assert.Len(t, v.K[l], 3*perPos)
			assert.Len(t, v.V[l], 3*perPos)
			assert.True(t, allFinite(v.K[l]))
		}
	})

	t.Run("keys and values come from the right halves of the cache", func(t *testing.T) {
		dir := t.TempDir()
		entries := voiceEntries(cfg, 3, func(int) int64 { return 3 })
		writeVoiceEntries(t, filepath.Join(dir, "v.safetensors"), entries)
		v, err := LoadVoice(dir, "v", cfg)
		require.NoError(t, err)
		flat := bytesToF32(entries[0].Data)
		half := 3 * perPos
		assert.Equal(t, flat[:half], v.K[0])
		assert.Equal(t, flat[half:], v.V[0])
		assert.NotEqual(t, v.K[0], v.V[0])
	})

	t.Run("a shorter offset trims the cache to the offset", func(t *testing.T) {
		dir := t.TempDir()
		entries := voiceEntries(cfg, 5, func(int) int64 { return 3 })
		writeVoiceEntries(t, filepath.Join(dir, "v.safetensors"), entries)
		v, err := LoadVoice(dir, "v", cfg)
		require.NoError(t, err)
		assert.Equal(t, 3, v.PrefixLen)
		flat := bytesToF32(entries[0].Data)
		assert.Equal(t, flat[:3*perPos], v.K[0])
		assert.Equal(t, flat[5*perPos:5*perPos+3*perPos], v.V[0], "values start at the second half of the FULL cache, not of the trimmed one")
	})

	t.Run("the prefix length is per voice", func(t *testing.T) {
		dir := t.TempDir()
		writeTinyVoice(t, filepath.Join(dir, "short.safetensors"), cfg, 2)
		writeTinyVoice(t, filepath.Join(dir, "long.safetensors"), cfg, 6)
		a, err := LoadVoice(dir, "short", cfg)
		require.NoError(t, err)
		b, err := LoadVoice(dir, "long", cfg)
		require.NoError(t, err)
		assert.Equal(t, 2, a.PrefixLen)
		assert.Equal(t, 6, b.PrefixLen)
	})

	t.Run("directory with empty name uses the default voice", func(t *testing.T) {
		dir := t.TempDir()
		writeTinyVoice(t, filepath.Join(dir, DEFAULT_VOICE+".safetensors"), cfg, 3)
		v, err := LoadVoice(dir, "", cfg)
		require.NoError(t, err)
		assert.Equal(t, DEFAULT_VOICE, v.Name)
	})

	t.Run("file path with explicit name", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "file.safetensors")
		writeTinyVoice(t, p, cfg, 3)
		v, err := LoadVoice(p, "custom", cfg)
		require.NoError(t, err)
		assert.Equal(t, "custom", v.Name)
	})

	t.Run("file path without name derives it from the file", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "marius.safetensors")
		writeTinyVoice(t, p, cfg, 3)
		v, err := LoadVoice(p, "", cfg)
		require.NoError(t, err)
		assert.Equal(t, "marius", v.Name)
	})

	t.Run("missing voice", func(t *testing.T) {
		v, err := LoadVoice(t.TempDir(), "ghost", cfg)
		assert.ErrorIs(t, err, os.ErrNotExist)
		assert.ErrorContains(t, err, "ghost")
		assert.Nil(t, v)
	})

	t.Run("not a safetensors file", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "bad.safetensors")
		require.NoError(t, os.WriteFile(p, []byte("nope"), 0o644))
		v, err := LoadVoice(p, "", cfg)
		assert.ErrorContains(t, err, "parsing voice")
		assert.Nil(t, v)
	})

	t.Run("invalid files", func(t *testing.T) {
		oneLayer := func(mutate func(e []safetensors.Entry) []safetensors.Entry) []safetensors.Entry {
			return mutate(voiceEntries(cfg, 3, func(int) int64 { return 3 }))
		}
		tests := []struct {
			name    string
			entries []safetensors.Entry
			wantErr string
		}{
			{"cache tensor missing", oneLayer(func(e []safetensors.Entry) []safetensors.Entry { return e[1:] }), "is missing transformer.layers.0.self_attn/cache"},
			{"offset tensor missing", oneLayer(func(e []safetensors.Entry) []safetensors.Entry { return append([]safetensors.Entry{e[0]}, e[2:]...) }), "missing transformer.layers.0.self_attn/offset"},
			{"wrong rank", oneLayer(func(e []safetensors.Entry) []safetensors.Entry {
				e[0].Shape = []int64{2, 3, int64(perPos)}
				return e
			}), "want [2, 1, T, heads, headDim]"},
			{"leading dim is not k/v", oneLayer(func(e []safetensors.Entry) []safetensors.Entry {
				e[0].Shape = []int64{3, 1, 2, int64(cfg.NumHeads), int64(cfg.HeadDim())}
				return e
			}), "want [2, 1, T, heads, headDim]"},
			{"wrong head count", oneLayer(func(e []safetensors.Entry) []safetensors.Entry {
				e[0].Shape = []int64{2, 1, 3, int64(cfg.NumHeads) + 1, int64(cfg.HeadDim())}
				return e
			}), "heads, model has"},
			{"wrong head dim", oneLayer(func(e []safetensors.Entry) []safetensors.Entry {
				e[0].Shape = []int64{2, 1, 3, int64(cfg.NumHeads), int64(cfg.HeadDim()) + 1}
				return e
			}), "head dim"},
			{"offset beyond the cache", voiceEntries(cfg, 3, func(int) int64 { return 4 }), "outside its 3 cached positions"},
			{"negative offset", voiceEntries(cfg, 3, func(int) int64 { return -1 }), "outside its 3 cached positions"},
			{"layers disagree on the offset", voiceEntries(cfg, 3, func(l int) int64 { return int64(3 - l) }), "layer 0 has 3"},
			{"empty cache", voiceEntries(cfg, 3, func(int) int64 { return 0 }), "empty cache"},
			{"offset tensor too short", oneLayer(func(e []safetensors.Entry) []safetensors.Entry {
				e[1].Data = e[1].Data[:4]
				e[1].DType = "I32"
				return e
			}), "holds 4 bytes"},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				p := filepath.Join(t.TempDir(), "v.safetensors")
				writeVoiceEntries(t, p, tt.entries)
				v, err := LoadVoice(p, "v", cfg)
				assert.ErrorContains(t, err, tt.wantErr)
				assert.Nil(t, v)
			})
		}
	})

	t.Run("a voice for a bigger model is rejected", func(t *testing.T) {
		dir := t.TempDir()
		writeTinyVoice(t, filepath.Join(dir, "v.safetensors"), cfg, 3)
		other := cfg
		other.NumLayers = cfg.NumLayers + 1
		_, err := LoadVoice(dir, "v", other)
		assert.ErrorContains(t, err, "is missing transformer.layers.2")
	})

	t.Run("staged real checkpoint", refLoadVoiceRealCheckpoint)
}

func Test_readInt64Tensor(t *testing.T) {
	le := func(v int64) []byte {
		b := make([]byte, 8)
		binary.LittleEndian.PutUint64(b, uint64(v))
		return b
	}
	p := filepath.Join(t.TempDir(), "o.safetensors")
	writeVoiceEntries(t, p, []safetensors.Entry{
		{Name: "pos", DType: "I64", Shape: []int64{1}, Data: le(42)},
		{Name: "neg", DType: "I64", Shape: []int64{1}, Data: le(-5)},
		{Name: "many", DType: "I64", Shape: []int64{2}, Data: append(le(7), le(9)...)},
		{Name: "short", DType: "I32", Shape: []int64{1}, Data: []byte{1, 0, 0, 0}},
	})
	r, err := safetensors.ParseFile(p)
	require.NoError(t, err)
	defer r.Close()

	tests := []struct {
		name    string
		tensor  string
		want    int
		wantErr string
	}{
		{"positive", "pos", 42, ""},
		{"negative", "neg", -5, ""},
		{"only the first element is read", "many", 7, ""},
		{"fewer than eight bytes", "short", 0, "holds 4 bytes"},
		{"absent", "ghost", 0, "missing ghost"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := readInt64Tensor(r, tt.tensor)
			if tt.wantErr != "" {
				assert.ErrorContains(t, err, tt.wantErr)
				return
			}
			require.NoError(t, err)
			assert.Equal(t, tt.want, got)
		})
	}
}

func Test_sortedNames(t *testing.T) {
	write := func(t *testing.T, names ...string) *safetensors.Reader {
		t.Helper()
		var entries []safetensors.Entry
		for _, n := range names {
			entries = append(entries, safetensors.Entry{Name: n, DType: "F32", Shape: []int64{1}, Data: f32Bytes([]float32{1})})
		}
		p := filepath.Join(t.TempDir(), "n.safetensors")
		writeVoiceEntries(t, p, entries)
		r, err := safetensors.ParseFile(p)
		require.NoError(t, err)
		t.Cleanup(func() { r.Close() })
		return r
	}

	t.Run("sorted", func(t *testing.T) {
		assert.Equal(t, []string{"a", "b", "c"}, sortedNames(write(t, "c", "a", "b")))
	})
	t.Run("exactly six is kept whole", func(t *testing.T) {
		assert.Equal(t, []string{"a", "b", "c", "d", "e", "f"}, sortedNames(write(t, "f", "e", "d", "c", "b", "a")))
	})
	t.Run("more than six is truncated with an ellipsis", func(t *testing.T) {
		assert.Equal(t, []string{"a", "b", "c", "d", "e", "f", "..."}, sortedNames(write(t, "g", "f", "e", "d", "c", "b", "a")))
	})
	t.Run("empty", func(t *testing.T) {
		assert.Empty(t, sortedNames(write(t)))
	})
}

func TestListVoices(t *testing.T) {
	t.Run("lists safetensors files sorted without extension", func(t *testing.T) {
		dir := t.TempDir()
		for _, n := range []string{"zed.safetensors", "alba.safetensors", "notes.txt", "alba.safetensors.bak"} {
			require.NoError(t, os.WriteFile(filepath.Join(dir, n), []byte("x"), 0o644))
		}
		require.NoError(t, os.Mkdir(filepath.Join(dir, "folder.safetensors"), 0o755))

		got, err := ListVoices(dir)
		require.NoError(t, err)
		assert.Equal(t, []string{"alba", "zed"}, got)
	})

	t.Run("empty directory", func(t *testing.T) {
		got, err := ListVoices(t.TempDir())
		require.NoError(t, err)
		assert.Empty(t, got)
	})

	t.Run("missing directory", func(t *testing.T) {
		got, err := ListVoices(filepath.Join(t.TempDir(), "nope"))
		assert.ErrorIs(t, err, os.ErrNotExist)
		assert.ErrorContains(t, err, "listing voices")
		assert.Nil(t, got)
	})

	t.Run("a tiny voice written by the test is listed", func(t *testing.T) {
		dir := t.TempDir()
		writeTinyVoice(t, filepath.Join(dir, DEFAULT_VOICE+".safetensors"), tinyConfig(), 3)
		got, err := ListVoices(dir)
		require.NoError(t, err)
		assert.Equal(t, []string{DEFAULT_VOICE}, got)
	})

	t.Run("staged real voices", refListVoicesRealCheckpoint)
}
