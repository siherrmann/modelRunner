package brain

import (
	"context"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/modalities/llm/llmtest"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// The text reader on a tiny model (CPU platform): turns, persistence, restart, hot-window eviction, retrieval of a cold block,
// global ingest, isolation, exact deletion, and the directory guard against the other reader.

func tinyTextMemory(t *testing.T, plat gpuer.Platform, dir string, hot int) (*Endless, *llm.ModelRunner) {
	t.Helper()
	path, _ := llmtest.WriteTinyFlintGGUF(t, 5)
	mr := loadMultiLayer(t, path, llm.RunnerOptions{Platform: plat, KVQuant: "fp32", KVBudgetBytes: 64 << 20, KVCacheSeqs: 1, ContextLength: 1024})
	return openTinyText(t, mr, dir, hot), mr
}

func openTinyText(t *testing.T, mr *llm.ModelRunner, dir string, hot int) *Endless {
	t.Helper()
	cfg := DefaultEndlessConfig(dir)
	cfg.HotTokens, cfg.RecallText = hot, 2
	e, err := OpenEndlessText(mr, cfg)
	require.NoError(t, err)
	return e
}

func tinyWord(n int, seed int) string {
	const letters = "abcdefghijklmnopqrstuvwxyz"
	r := rand.New(rand.NewSource(int64(seed)*7919 + 1))
	var sb strings.Builder
	for i := 0; i < n; i++ {
		sb.WriteByte(letters[r.Intn(26)])
	}
	return sb.String()
}

func TestEndlessTextTinyTurnsRestartRetrieval(t *testing.T) {
	for _, plat := range llmtest.SupportedPlatforms(t) {
		t.Run(plat.String(), func(t *testing.T) { endlessTextTinyTurnsRestartRetrievalRun(t, plat) })
	}
}

func endlessTextTinyTurnsRestartRetrievalRun(t *testing.T, plat gpuer.Platform) {
	dir := t.TempDir()
	e, mr := tinyTextMemory(t, plat, dir, 60)
	require.Equal(t, ReaderText, e.Backend())
	ctx := context.Background()
	var turns [][2]string
	for i := 0; i < 24; i++ {
		turns = append(turns, [2]string{tinyWord(30, i), tinyWord(20, i+50)})
	}
	require.NoError(t, e.AppendTurns("alice", turns))
	require.Greater(t, e.StreamTokens(), 600)
	require.Equal(t, e.StreamTokens()/128, e.StoredBlocks(), "every complete block is stored")
	r, err := e.Chat(ctx, "alice", tinyWord(30, 3), ChatOptions{MaxTokens: 4})
	require.NoError(t, err)
	require.NotEmpty(t, r.Answer)
	require.True(t, r.Probed, "a question made of stored words retrieves")
	require.Greater(t, r.Prompt, 0)
	before, blocks := e.StreamTokens(), e.StoredBlocks()
	require.NoError(t, e.Close())

	// restart: the stream, the blocks and the hot start come back from disk
	e2 := openTinyText(t, mr, dir, 60)
	require.NoError(t, e2.Activate("alice"))
	require.Equal(t, before, e2.StreamTokens())
	require.Equal(t, blocks, e2.StoredBlocks())
	require.Equal(t, 25, len(e2.stm.Turns))
	require.Greater(t, e2.stm.HotStart, 0, "old turns left the hot window")
	// isolation: bob has no stream and no stored block
	rb, err := e2.Chat(ctx, "bob", tinyWord(30, 3), ChatOptions{MaxTokens: 2, Ephemeral: true})
	require.NoError(t, err)
	require.False(t, rb.Probed, "bob sees nothing of alice")
	// directory guard: a directory of the old format (no FORMAT file; here with the endless.json of the removed KV reader) is refused with a clear message
	legacy := t.TempDir()
	require.NoError(t, os.WriteFile(filepath.Join(legacy, "endless.json"), []byte(`{"Backend":"kv"}`), 0o644))
	_, err = OpenEndlessText(mr, DefaultEndlessConfig(legacy))
	require.ErrorIs(t, err, models.ErrFormat)
	require.Contains(t, err.Error(), "create a new directory and re-ingest")
	before2, _ := os.ReadDir(legacy)
	require.Len(t, before2, 1, "a refused directory is not modified")
	// exact deletion
	require.NoError(t, e2.DeleteConversation("alice"))
	require.NoError(t, e2.Activate("alice"))
	require.Equal(t, 0, e2.StreamTokens())
	require.Equal(t, 0, e2.StoredBlocks())
	require.NoError(t, e2.Close())
}

func TestEndlessTextTinyGlobalIngest(t *testing.T) {
	for _, plat := range llmtest.SupportedPlatforms(t) {
		t.Run(plat.String(), func(t *testing.T) { endlessTextTinyGlobalIngestRun(t, plat) })
	}
}

func endlessTextTinyGlobalIngestRun(t *testing.T, plat gpuer.Platform) {
	e, _ := tinyTextMemory(t, plat, t.TempDir(), 0)
	defer e.Close()
	docs := []models.Document{
		{ID: "docone", Version: 1, Text: strings.Repeat(tinyWord(40, 1), 12), Meta: map[string]string{"title": "docone"}},
		{ID: "doctwo", Version: 1, Text: strings.Repeat(tinyWord(40, 9), 12), Meta: map[string]string{"title": "doctwo"}},
	}
	st, err := e.IngestGlobal(context.Background(), docs)
	require.NoError(t, err)
	require.Equal(t, 2, st.Docs)
	require.Greater(t, st.NewBlocks, 2)
	r, err := e.Chat(context.Background(), "carol", tinyWord(40, 9), ChatOptions{MaxTokens: 2, Ephemeral: true})
	require.NoError(t, err)
	require.True(t, r.Probed)
	require.NotEmpty(t, e.last.Results)
	require.Equal(t, models.Global, e.last.Results[0].Kind)
}

// The Brain as a draft source: the stored stream is the index data; the continuation of a stored suffix is drafted, other users' streams are
// not, and greedy output with `brain` is identical to plain decoding.
func TestEndlessTextTinyBrainDraft(t *testing.T) {
	for _, plat := range llmtest.SupportedPlatforms(t) {
		t.Run(plat.String(), func(t *testing.T) { endlessTextTinyBrainDraftRun(t, plat) })
	}
}

func endlessTextTinyBrainDraftRun(t *testing.T, plat gpuer.Platform) {
	e, mr := tinyTextMemory(t, plat, t.TempDir(), 0)
	defer e.Close()
	require.NoError(t, e.EnableDrafting())
	a := tinyWord(40, 4)
	require.NoError(t, e.AppendTurns("alice", [][2]string{{a, a}, {tinyWord(30, 8), tinyWord(30, 9)}}))
	// context: the neutral rendering "User: <a>\nAssistant: " ends where the answer starts
	ctxToks, err := e.plainEnc("User: " + a[:20])
	require.NoError(t, err)
	tr, m := e.DraftMatch(ctxToks, 16)
	require.NotNil(t, tr)
	require.Greater(t, m, 2)
	chain := tr.Linear(6)
	require.NotEmpty(t, chain)
	want, err := e.plainEnc("User: " + a)
	require.NoError(t, err)
	require.Equal(t, want[len(ctxToks):len(ctxToks)+len(chain)], chain, "the stored continuation is drafted")
	// bob's stream does not feed alice's drafts
	require.NoError(t, e.AppendTurns("bob", [][2]string{{tinyWord(40, 11), tinyWord(40, 12)}}))
	ctxB, _ := e.plainEnc("User: " + a[:20])
	tb, _ := e.DraftMatch(ctxB, 16)
	if tb.Len() > 0 { // short suffixes of the shared "User: " frame may match bob's own stream, but never the continuation of alice's text
		require.NotEqual(t, chain, tb.Linear(6), "bob's drafts never come from alice's stream")
	}
	// lossless: brain == off
	prompt := llmtest.IDs(llmtest.Stream(40, 77))
	run := func(spec string) string {
		out, err := mr.GenerateBatched(context.Background(), [][]int32{prompt}, greedyCfg, 24, nil, nil, &llm.BatchedExtras{ImageTokenID: -1, Speculative: []string{spec}, DraftTokens: 8})
		require.NoError(t, err)
		return out[0]
	}
	require.Equal(t, run("off"), run("brain"))
}

func Test_tokenizerFingerprint(t *testing.T) {
	t.Run("is stable for one tokenizer and differs between two", func(t *testing.T) {
		a, err := tokenizerFingerprint(tinyFlint(t))
		require.NoError(t, err)
		b, err := tokenizerFingerprint(tinyFlint(t))
		require.NoError(t, err)
		assert.Equal(t, a, b)
		c, err := tokenizerFingerprint(&llm.ModelRunner{Tokenizer: newTokenizer(t, []string{"a", "b"})})
		require.NoError(t, err)
		assert.NotEqual(t, a, c)
	})
}

func TestOpenEndlessText(t *testing.T) {
	t.Run("needs a loaded model", func(t *testing.T) {
		for _, mr := range []*llm.ModelRunner{nil, {}} {
			_, err := OpenEndlessText(mr, DefaultEndlessConfig(t.TempDir()))
			assert.ErrorContains(t, err, "no model runner")
		}
	})
	t.Run("a directory of another tokenizer is refused", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, testScopeManager(t, dir).Close())
		_, err := OpenEndlessText(tinyFlint(t), DefaultEndlessConfig(dir))
		assert.Error(t, err)
	})
}

func TestEndless_AppendTurns(t *testing.T) {
	t.Run("a closed store is an error", func(t *testing.T) {
		e := openTinyText(t, tinyFlint(t), t.TempDir(), 0)
		require.NoError(t, e.Close())
		assert.Error(t, e.AppendTurns("alice", [][2]string{{"a", "b"}}))
	})
}
