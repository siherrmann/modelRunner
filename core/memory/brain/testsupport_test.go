package brain

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/memory/headstore"
	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
	"github.com/siherrmann/modelrunner/core/memory/worker"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/modalities/llm/llmtest"
)

// admin is the principal that may manage every group.
var admin = models.Principal{Roles: []string{models.RoleAdmin}}

// tinyFlint loads the toy Flint checkpoint on the CPU platform.
func tinyFlint(t *testing.T) *llm.ModelRunner {
	t.Helper()
	path, _ := llmtest.WriteTinyFlintGGUF(t, 5)
	return loadMultiLayer(t, path, llm.RunnerOptions{Platform: gpuer.PLATFORM_CPU, KVQuant: "fp32", KVBudgetBytes: 64 << 20, KVCacheSeqs: 1, ContextLength: 1024})
}

// tinyMemory is an open memory of the toy model that is closed with the test.
func tinyMemory(t *testing.T) *Endless {
	t.Helper()
	e := openTinyText(t, tinyFlint(t), t.TempDir(), 0)
	t.Cleanup(func() { _ = e.Close() })
	return e
}

// createCrew makes the group "crew" with bob as its writer.
func createCrew(t *testing.T, e *Endless) {
	t.Helper()
	require.NoError(t, e.Manager().CreatePrincipal(admin, "crew", "boss"))
	require.NoError(t, e.Manager().CreateMember(admin, "crew", "bob", models.MemberWriter, true))
}

// writtenHead is the directory of a closed head store that holds one atom.
func writtenHead(t *testing.T, mr *llm.ModelRunner) string {
	t.Helper()
	dir := t.TempDir()
	s, err := headstore.Open(mr, headstore.Options{Dir: dir, ModelSig: "tiny"})
	require.NoError(t, err)
	_, err = s.Sync(context.Background(), []headstore.Atom{{Hash: "a", Text: "abcdefghijklmnopqrst"}})
	require.NoError(t, err)
	require.NoError(t, s.Close())
	return dir
}

// brokenHead is a directory whose head table cannot be read.
func brokenHead(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	writeText(t, dir, "atoms.json", "{broken")
	return dir
}

// writeText writes one file into dir.
func writeText(t *testing.T, dir, name, text string) {
	t.Helper()
	require.NoError(t, os.WriteFile(filepath.Join(dir, name), []byte(text), 0o600))
}

// newTokenizer is a tokenizer over the given vocabulary.
func newTokenizer(t *testing.T, vocab []string) *text.BPETokenizer {
	t.Helper()
	tok := &text.BPETokenizer{}
	require.NoError(t, tok.InitFromGGUF(vocab, make([]float32, len(vocab)), nil, "gpt2"))
	return tok
}

// emptyRegistry is an adapter registry without a checkpoint.
func emptyRegistry(t *testing.T) *worker.AdapterRegistry {
	t.Helper()
	return worker.NewAdapterRegistry(t.TempDir())
}

// crewAdmin opens the administration of a directory whose group "crew" holds blocks that bob wrote; it returns their number.
func crewAdmin(t *testing.T) (*EndlessAdmin, int64) {
	t.Helper()
	dir := t.TempDir()
	e := openTinyText(t, tinyFlint(t), dir, 0)
	createCrew(t, e)
	_, err := e.IngestPrincipal(context.Background(), "bob", "crew", []models.Document{{ID: "doc", Version: 1, Text: strings.Repeat(tinyWord(40, 31), 10)}})
	require.NoError(t, err)
	require.NoError(t, e.AppendTurns("alice", [][2]string{{strings.Repeat(tinyWord(40, 1), 10), tinyWord(40, 2)}}))
	require.NoError(t, e.Close())
	a, err := OpenEndlessAdmin(dir)
	require.NoError(t, err)
	t.Cleanup(func() { _ = a.Close() })
	st, err := a.PrincipalStats("group:crew")
	require.NoError(t, err)
	require.Positive(t, st.Blocks)
	return a, st.Blocks
}

// crashRollback runs run and lets the rollback in it die at the given stage.
func crashRollback(t *testing.T, stage string, run func() error) {
	t.Helper()
	store.RollbackHook = func(s string) error {
		if s == stage {
			return errors.New("injected crash")
		}
		return nil
	}
	defer func() { store.RollbackHook = nil }()
	require.ErrorContains(t, run(), "injected crash")
}
