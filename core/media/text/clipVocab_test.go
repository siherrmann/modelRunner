package text

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// clipFullVocabJSON returns a vocab.json with n entries, ending in the CLIP special tokens.
func clipFullVocabJSON(n int) string {
	var b strings.Builder
	b.WriteString("{")
	for i := 0; i < n-2; i++ {
		if i > 0 {
			b.WriteString(",")
		}
		fmt.Fprintf(&b, "\"t%d</w>\":%d", i, i)
	}
	fmt.Fprintf(&b, ",\"<|startoftext|>\":%d,\"<|endoftext|>\":%d}", n-2, n-1)
	return b.String()
}

func writeVocabDir(t *testing.T, dir string, n int) (string, string) {
	t.Helper()
	require.NoError(t, os.MkdirAll(dir, 0o755))
	v, m := filepath.Join(dir, "vocab.json"), filepath.Join(dir, "merges.txt")
	require.NoError(t, os.WriteFile(v, []byte(clipFullVocabJSON(n)), 0o644))
	require.NoError(t, os.WriteFile(m, []byte("#version: 0.2\nt 1</w>\n"), 0o644))
	return v, m
}

func TestCLIPVocabSearch_env(t *testing.T) {
	t.Run("overrides are kept", func(t *testing.T) {
		e := CLIPVocabSearch{Executable: "/x/y", WorkDir: "/w", SourceDir: "/s"}.env()
		assert.Equal(t, clipVocabEnv{exe: "/x/y", cwd: "/w", src: "/s"}, e)
	})
	t.Run("defaults come from the process", func(t *testing.T) {
		e := CLIPVocabSearch{}.env()
		assert.NotEmpty(t, e.cwd)
		assert.NotEmpty(t, e.exe)
		assert.True(t, strings.HasSuffix(filepath.ToSlash(e.src), "media/text"))
	})
}

func TestResolveCLIPVocabulary(t *testing.T) {
	t.Run("an explicit pair is returned", func(t *testing.T) {
		v, m := writeVocabDir(t, t.TempDir(), 50)
		gv, gm, err := ResolveCLIPVocabulary(CLIPVocabSearch{Vocab: v, Merges: m})
		require.NoError(t, err)
		assert.Equal(t, v, gv)
		assert.Equal(t, m, gm)
	})
	t.Run("nothing found names the searched locations", func(t *testing.T) {
		dir := t.TempDir()
		_, _, err := ResolveCLIPVocabulary(CLIPVocabSearch{Executable: filepath.Join(dir, "bin", "x"), WorkDir: dir, SourceDir: dir, ModelPath: filepath.Join(dir, "m.gguf")})
		require.Error(t, err)
		assert.ErrorContains(t, err, "no CLIP vocabulary found")
		assert.ErrorContains(t, err, filepath.Join(dir, ".cache", "openai_clip"))
	})
}

func Test_findCLIPVocabulary(t *testing.T) {
	empty := func(t *testing.T) clipVocabEnv {
		d := t.TempDir()
		return clipVocabEnv{exe: filepath.Join(d, "bin", "app"), cwd: filepath.Join(d, "cwd"), src: filepath.Join(d, "src")}
	}
	t.Run("explicit vocab wins over everything", func(t *testing.T) {
		env := empty(t)
		writeVocabDir(t, filepath.Join(env.cwd, ".cache", "openai_clip"), 50)
		v, m := writeVocabDir(t, t.TempDir(), 60)
		gv, gm, err := findCLIPVocabulary(CLIPVocabSearch{Vocab: v}, env)
		require.NoError(t, err)
		assert.Equal(t, v, gv)
		assert.Equal(t, m, gm)
	})
	t.Run("an explicit vocab that is missing is an error, not a fallback", func(t *testing.T) {
		env := empty(t)
		writeVocabDir(t, filepath.Join(env.cwd, ".cache", "openai_clip"), 50)
		_, _, err := findCLIPVocabulary(CLIPVocabSearch{Vocab: filepath.Join(env.cwd, "nope.json")}, env)
		assert.ErrorContains(t, err, "does not exist")
	})
	t.Run("explicit vocab without merges", func(t *testing.T) {
		d := t.TempDir()
		v := filepath.Join(d, "vocab.json")
		require.NoError(t, os.WriteFile(v, []byte("{}"), 0o644))
		_, _, err := findCLIPVocabulary(CLIPVocabSearch{Vocab: v}, empty(t))
		assert.ErrorContains(t, err, "merges")
	})
	t.Run("merges without vocab", func(t *testing.T) {
		_, _, err := findCLIPVocabulary(CLIPVocabSearch{Merges: "m.txt"}, empty(t))
		assert.ErrorContains(t, err, "without a vocabulary")
	})
	t.Run("next to the model", func(t *testing.T) {
		env := empty(t)
		dir := t.TempDir()
		v, _ := writeVocabDir(t, filepath.Join(dir, "tokenizer"), 50)
		got, _, err := findCLIPVocabulary(CLIPVocabSearch{ModelPath: filepath.Join(dir, "model.gguf")}, env)
		require.NoError(t, err)
		assert.Equal(t, v, got)
	})
	t.Run("diffusers layout: tokenizer next to the component directory", func(t *testing.T) {
		env := empty(t)
		dir := t.TempDir()
		v, _ := writeVocabDir(t, filepath.Join(dir, "tokenizer"), 50)
		require.NoError(t, os.MkdirAll(filepath.Join(dir, "unet"), 0o755))
		got, _, err := findCLIPVocabulary(CLIPVocabSearch{ModelPath: filepath.Join(dir, "unet")}, env)
		require.NoError(t, err)
		assert.Equal(t, filepath.Clean(v), filepath.Clean(got))
	})
	t.Run("well-known directory under the module root of the working directory", func(t *testing.T) {
		env := empty(t)
		root := t.TempDir()
		require.NoError(t, os.WriteFile(filepath.Join(root, "go.work"), []byte("go 1.26\n"), 0o644))
		v, _ := writeVocabDir(t, filepath.Join(root, "modelrunner", ".cache", "openai_clip"), 50)
		sub := filepath.Join(root, "some", "deep", "dir")
		require.NoError(t, os.MkdirAll(sub, 0o755))
		env.cwd = sub
		got, _, err := findCLIPVocabulary(CLIPVocabSearch{}, env)
		require.NoError(t, err)
		assert.Equal(t, filepath.Clean(v), filepath.Clean(got))
	})
	t.Run("well-known directory next to the executable", func(t *testing.T) {
		env := empty(t)
		v, _ := writeVocabDir(t, filepath.Join(filepath.Dir(env.exe), ".cache", "openai_clip"), 50)
		got, _, err := findCLIPVocabulary(CLIPVocabSearch{}, env)
		require.NoError(t, err)
		assert.Equal(t, filepath.Clean(v), filepath.Clean(got))
	})
	t.Run("a directory with only one of the two files is skipped", func(t *testing.T) {
		env := empty(t)
		half := filepath.Join(env.cwd, ".cache", "openai_clip")
		require.NoError(t, os.MkdirAll(half, 0o755))
		require.NoError(t, os.WriteFile(filepath.Join(half, "vocab.json"), []byte("{}"), 0o644))
		_, _, err := findCLIPVocabulary(CLIPVocabSearch{}, env)
		assert.ErrorContains(t, err, "no CLIP vocabulary found")
	})
}

func Test_moduleRoot(t *testing.T) {
	t.Run("go.work wins", func(t *testing.T) {
		root := t.TempDir()
		require.NoError(t, os.WriteFile(filepath.Join(root, "go.work"), nil, 0o644))
		sub := filepath.Join(root, "a", "b")
		require.NoError(t, os.MkdirAll(sub, 0o755))
		require.NoError(t, os.WriteFile(filepath.Join(root, "a", "go.mod"), nil, 0o644))
		assert.Equal(t, root, moduleRoot(sub))
	})
	t.Run("go.mod without a workspace", func(t *testing.T) {
		root := t.TempDir()
		require.NoError(t, os.WriteFile(filepath.Join(root, "go.mod"), nil, 0o644))
		assert.Equal(t, root, moduleRoot(filepath.Join(root, "x.exe")))
	})
	t.Run("none", func(t *testing.T) {
		assert.Equal(t, "", moduleRoot(filepath.Join(t.TempDir(), "x")))
	})
}

func Test_isFile(t *testing.T) {
	dir := t.TempDir()
	f := filepath.Join(dir, "f")
	require.NoError(t, os.WriteFile(f, nil, 0o644))
	assert.True(t, isFile(f))
	assert.False(t, isFile(dir))
	assert.False(t, isFile(filepath.Join(dir, "missing")))
}

func TestLoadCLIPTokenizer(t *testing.T) {
	t.Run("loads a full vocabulary", func(t *testing.T) {
		v, m := writeVocabDir(t, t.TempDir(), 49408)
		tok, err := LoadCLIPTokenizer(CLIPVocabSearch{Vocab: v, Merges: m})
		require.NoError(t, err)
		assert.Equal(t, 0, tok.Vocab()["t0</w>"])
	})
	t.Run("a missing vocabulary is a clear error", func(t *testing.T) {
		d := t.TempDir()
		tok, err := LoadCLIPTokenizer(CLIPVocabSearch{Executable: d, WorkDir: d, SourceDir: d})
		assert.Nil(t, tok)
		assert.ErrorContains(t, err, "no CLIP vocabulary found")
	})
}

func Test_loadCLIPTokenizerFiles(t *testing.T) {
	t.Run("a small vocabulary is rejected", func(t *testing.T) {
		v, m := writeVocabDir(t, t.TempDir(), 100)
		tok, err := loadCLIPTokenizerFiles(v, m)
		assert.Nil(t, tok)
		assert.ErrorContains(t, err, "49408-token")
	})
	t.Run("a missing merge list is rejected", func(t *testing.T) {
		d := t.TempDir()
		v := filepath.Join(d, "vocab.json")
		require.NoError(t, os.WriteFile(v, []byte(clipFullVocabJSON(49408)), 0o644))
		tok, err := loadCLIPTokenizerFiles(v, filepath.Join(d, "merges.txt"))
		assert.Nil(t, tok)
		assert.ErrorContains(t, err, "no merge rules")
	})
	t.Run("an unparsable vocabulary is rejected", func(t *testing.T) {
		d := t.TempDir()
		v := filepath.Join(d, "vocab.json")
		require.NoError(t, os.WriteFile(v, []byte("not json"), 0o644))
		_, err := loadCLIPTokenizerFiles(v, v)
		assert.Error(t, err)
	})
}

func TestCLIPTokenizer_SetPadToken(t *testing.T) {
	tok := newClipTestTokenizer()
	tok.SetPadToken(0)
	got := tok.Tokenize("hello")
	assert.Equal(t, 49406, got[0])
	assert.Equal(t, 0, got[len(got)-1])
}

func TestCLIPTokenizer_EndIndex(t *testing.T) {
	tok := newClipTestTokenizer()
	t.Run("pad equal to end", func(t *testing.T) {
		assert.Equal(t, 2, tok.EndIndex(tok.Tokenize("hello")))
	})
	t.Run("pad differs from end", func(t *testing.T) {
		tok.SetPadToken(0)
		assert.Equal(t, 3, tok.EndIndex(tok.Tokenize("hello world")))
	})
	t.Run("no end token", func(t *testing.T) {
		assert.Equal(t, 2, tok.EndIndex([]int{1, 2, 3}))
	})
}
