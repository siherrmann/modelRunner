package answerer

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/knowledge"
	"github.com/siherrmann/modelrunner/core/memory/headstore"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/modalities/llm/llmtest"
)

// emptyTemplate formats every prompt as the empty string (so the tokenizer gives no token).
type emptyTemplate struct{}

func (emptyTemplate) Name() string         { return "empty" }
func (emptyTemplate) Format(string) string { return "" }

// tinyModel writes the toy checkpoint of the llm tests (a few KiB, CPU platform) and returns its path.
func tinyModel(t *testing.T) string {
	t.Helper()
	path, _ := llmtest.WriteTinyFlintGGUF(t, 5)
	return path
}

// tinyRunner loads the toy checkpoint on the CPU platform; the runner is closed at the end of the test.
func tinyRunner(t *testing.T, path string) *llm.ModelRunner {
	t.Helper()
	mr, err := knowledge.OpenRunner(path, "cpu", 64<<20)
	require.NoError(t, err)
	t.Cleanup(func() { _ = mr.Close() })
	return mr
}

// tinyAnswerer is an Answerer on a borrowed toy runner.
func tinyAnswerer(t *testing.T, o Options) *Answerer {
	t.Helper()
	o.Runner = tinyRunner(t, tinyModel(t))
	a, err := Open(o)
	require.NoError(t, err)
	t.Cleanup(func() { _ = a.Close() })
	return a
}

// headDir writes a head store with live places for the toy model at path and returns its directory.
func headDir(t *testing.T, path string) string {
	t.Helper()
	mr := tinyRunner(t, path)
	sig, err := headstore.SigOfFile(path)
	require.NoError(t, err)
	dir := t.TempDir()
	st, err := headstore.Open(mr, headstore.Options{Dir: dir, ModelSig: sig})
	require.NoError(t, err)
	_, err = st.Sync(context.Background(), []headstore.Atom{
		{Hash: "t1", Text: "the quick brown fox jumps over the lazy dog and runs into the forest"},
		{Hash: "t2", Text: "pack my box with five dozen liquor jugs before the night falls again"},
	})
	require.NoError(t, err)
	require.NoError(t, st.Close())
	return dir
}

func TestOpen(t *testing.T) {
	t.Run("NeedsModelOrRunner", func(t *testing.T) {
		_, err := Open(Options{})
		require.Error(t, err)
	})
	t.Run("UnknownPlatform", func(t *testing.T) {
		_, err := Open(Options{Model: "m.gguf", Platform: "no-such-platform"})
		require.Error(t, err)
	})
	t.Run("OwnRunnerDefaultSlots", func(t *testing.T) {
		a, err := Open(Options{Model: tinyModel(t), Platform: "cpu", KVBudgetBytes: 64 << 20})
		require.NoError(t, err)
		assert.True(t, a.own)
		assert.Equal(t, 8, a.slots)
		assert.NotNil(t, a.tmpl)
		assert.Nil(t, a.head)
		assert.NoError(t, a.Close())
	})
	t.Run("BorrowedRunnerGivenSlots", func(t *testing.T) {
		mr := tinyRunner(t, tinyModel(t))
		a, err := Open(Options{Runner: mr, Slots: 2})
		require.NoError(t, err)
		assert.False(t, a.own)
		assert.Equal(t, 2, a.slots)
		assert.NoError(t, a.Close())
	})
	t.Run("EmptyHeadStore", func(t *testing.T) {
		a := tinyAnswerer(t, Options{MemHeadDir: t.TempDir()})
		assert.NotNil(t, a.head)
	})
	t.Run("BrokenHeadStoreOwnRunner", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.WriteFile(filepath.Join(dir, "atoms.json"), []byte("{"), 0o644))
		_, err := Open(Options{Model: tinyModel(t), Platform: "cpu", KVBudgetBytes: 64 << 20, MemHeadDir: dir})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "answerer: head store")
	})
	t.Run("BrokenHeadStoreBorrowedRunner", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.WriteFile(filepath.Join(dir, "atoms.json"), []byte("{"), 0o644))
		_, err := Open(Options{Runner: tinyRunner(t, tinyModel(t)), MemHeadDir: dir})
		require.Error(t, err)
	})
}

func TestAnswerer_Close(t *testing.T) {
	t.Run("OwnRunnerAndHead", func(t *testing.T) {
		path := tinyModel(t)
		a, err := Open(Options{Model: path, Platform: "cpu", KVBudgetBytes: 64 << 20, MemHeadDir: t.TempDir()})
		require.NoError(t, err)
		assert.NoError(t, a.Close())
	})
	t.Run("BorrowedRunnerStaysOpen", func(t *testing.T) {
		mr := tinyRunner(t, tinyModel(t))
		a, err := Open(Options{Runner: mr})
		require.NoError(t, err)
		require.NoError(t, a.Close())
		_, err = mr.Tokenizer.Encode("abc", true, false)
		assert.NoError(t, err)
	})
}

func TestAnswerer_Runner(t *testing.T) {
	t.Run("TheRunnerBehindTheAnswers", func(t *testing.T) {
		mr := tinyRunner(t, tinyModel(t))
		a, err := Open(Options{Runner: mr})
		require.NoError(t, err)
		defer a.Close()
		assert.Same(t, mr, a.Runner())
	})
}

func TestAnswerer_extras(t *testing.T) {
	t.Run("NoHead", func(t *testing.T) {
		x := tinyAnswerer(t, Options{}).extras()
		assert.Equal(t, int32(-1), int32(x.ImageTokenID))
		assert.Nil(t, x.MemHead)
	})
	t.Run("EmptyHead", func(t *testing.T) {
		x := tinyAnswerer(t, Options{MemHeadDir: t.TempDir()}).extras()
		assert.Nil(t, x.MemHead, "a store without live places is the model alone")
	})
	t.Run("LiveHead", func(t *testing.T) {
		path := tinyModel(t)
		dir := headDir(t, path)
		a, err := Open(Options{Runner: tinyRunner(t, path), MemHeadDir: dir})
		require.NoError(t, err)
		defer a.Close()
		assert.NotNil(t, a.extras().MemHead)
	})
}

func TestAnswerer_encode(t *testing.T) {
	t.Run("ChatTemplateApplied", func(t *testing.T) {
		a := tinyAnswerer(t, Options{})
		enc, err := a.encode("abc")
		require.NoError(t, err)
		want, err := a.mr.Tokenizer.Encode(a.tmpl.Format("abc"), true, true)
		require.NoError(t, err)
		assert.Equal(t, want, enc)
	})
	t.Run("EmptyPrompt", func(t *testing.T) {
		a := tinyAnswerer(t, Options{})
		a.tmpl = emptyTemplate{}
		_, err := a.encode("abc")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "empty prompt")
	})
}

func TestAnswerer_Generate(t *testing.T) {
	t.Run("NoPrompts", func(t *testing.T) {
		out, err := tinyAnswerer(t, Options{}).Generate(context.Background(), nil, 4)
		require.NoError(t, err)
		assert.Nil(t, out)
	})
	t.Run("OneAnswerPerPrompt", func(t *testing.T) {
		a := tinyAnswerer(t, Options{})
		out, err := a.Generate(context.Background(), []string{"abc def", "ghi jkl"}, 4)
		require.NoError(t, err)
		require.Len(t, out, 2)
		pre, dec := a.LastTokens()
		assert.Greater(t, pre, 0)
		assert.Greater(t, dec, 0)
	})
	t.Run("MorePromptsThanSlots", func(t *testing.T) {
		a := tinyAnswerer(t, Options{Slots: 1})
		out, err := a.Generate(context.Background(), []string{"abc", "def", "ghi"}, 3)
		require.NoError(t, err)
		assert.Len(t, out, 3)
	})
	t.Run("ReadsTheHead", func(t *testing.T) {
		path := tinyModel(t)
		dir := headDir(t, path)
		a, err := Open(Options{Runner: tinyRunner(t, path), MemHeadDir: dir})
		require.NoError(t, err)
		defer a.Close()
		out, err := a.Generate(context.Background(), []string{"the quick brown"}, 3)
		require.NoError(t, err)
		assert.Len(t, out, 1)
	})
	t.Run("EncodeError", func(t *testing.T) {
		a := tinyAnswerer(t, Options{})
		a.tmpl = emptyTemplate{}
		_, err := a.Generate(context.Background(), []string{"abc"}, 4)
		require.Error(t, err)
	})
}

func TestAnswerer_Stream(t *testing.T) {
	t.Run("HandsOverTheText", func(t *testing.T) {
		a := tinyAnswerer(t, Options{})
		var streamed strings.Builder
		one, err := a.Stream(context.Background(), "abc def", 4, func(s string) { streamed.WriteString(s) })
		require.NoError(t, err)
		assert.Equal(t, one, streamed.String())
		outs, err := a.Generate(context.Background(), []string{"abc def"}, 4)
		require.NoError(t, err)
		assert.Equal(t, outs[0], one, "Stream and Generate agree")
	})
	t.Run("NilCallback", func(t *testing.T) {
		_, err := tinyAnswerer(t, Options{}).Stream(context.Background(), "abc", 3, nil)
		require.NoError(t, err)
	})
	t.Run("EncodeError", func(t *testing.T) {
		a := tinyAnswerer(t, Options{})
		a.tmpl = emptyTemplate{}
		_, err := a.Stream(context.Background(), "abc", 4, nil)
		require.Error(t, err)
	})
	t.Run("CancelledContext", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := tinyAnswerer(t, Options{}).Stream(ctx, "abc", 4, nil)
		require.Error(t, err)
	})
}

func TestAnswerer_LastDurations(t *testing.T) {
	t.Run("FromLast", func(t *testing.T) {
		a := &Answerer{Last: Stats{PrefillDur: time.Second, DecodeDur: 2 * time.Second}}
		pre, dec := a.LastDurations()
		assert.Equal(t, time.Second, pre)
		assert.Equal(t, 2*time.Second, dec)
	})
	t.Run("AfterACall", func(t *testing.T) {
		a := tinyAnswerer(t, Options{})
		_, err := a.Generate(context.Background(), []string{"abc"}, 2)
		require.NoError(t, err)
		pre, dec := a.LastDurations()
		assert.Greater(t, int64(pre+dec), int64(0))
	})
}

func TestAnswerer_LastTokens(t *testing.T) {
	t.Run("FromLast", func(t *testing.T) {
		a := &Answerer{Last: Stats{PrefillTokens: 3, DecodeTokens: 4}}
		pre, dec := a.LastTokens()
		assert.Equal(t, 3, pre)
		assert.Equal(t, 4, dec)
	})
}

// Runs the SmolVLM text backbone of the repo cache on the CPU platform (CODER_E2E=1): the greedy answer to a context prompt names
// Paris; Generate (batch of two) and Stream agree.
func TestRealGenerateAndStream(t *testing.T) {
	if os.Getenv("CODER_E2E") != "1" {
		t.Skip("real checkpoint: set CODER_E2E=1")
	}
	model := filepath.Join("..", "..", "..", ".cache", "SmolVLM-256M-Instruct-Q8_0.gguf")
	if fi, err := os.Stat(model); err != nil || fi.Size() < 1<<20 {
		t.Skipf("%s not in .cache", model)
	}
	a, err := Open(Options{Model: model, Platform: "cpu", KVBudgetBytes: 1 << 30})
	require.NoError(t, err)
	defer a.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	prompt := "Answer the question using only the context below.\n\nContext:\n[1] geo.md:3\nParis is the capital of France.\n\nQuestion: What is the capital of France?\nAnswer:"
	outs, err := a.Generate(ctx, []string{prompt, prompt}, 16)
	require.NoError(t, err)
	require.Len(t, outs, 2)
	assert.Contains(t, strings.ToLower(outs[0]), "paris", outs[0])
	assert.Equal(t, outs[0], outs[1])
	var streamed strings.Builder
	one, err := a.Stream(ctx, prompt, 16, func(s string) { streamed.WriteString(s) })
	require.NoError(t, err)
	assert.Equal(t, outs[0], one)
	assert.Equal(t, one, streamed.String())
	pre, dec := a.LastTokens()
	assert.Greater(t, pre, 10)
	assert.Greater(t, dec, 0)
}
