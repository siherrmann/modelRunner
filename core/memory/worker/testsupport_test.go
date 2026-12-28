package worker

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// teamEnv is a real manager with the group "team": boss administers it, alice and mallory write into it, bob writes but forbids training.
type teamEnv struct {
	dir string
	mgr *store.Manager
}

func newTeamEnv(t *testing.T) *teamEnv {
	t.Helper()
	dir := t.TempDir()
	mgr, err := store.OpenManager(dir, store.Config{Tokenizer: "worker-test", Dim: 64})
	require.NoError(t, err)
	t.Cleanup(func() { _ = mgr.Close() })
	root := models.Principal{Roles: []string{models.RoleAdmin}}
	require.NoError(t, mgr.CreatePrincipal(root, "team", "boss"))
	for user, train := range map[string]bool{"alice": true, "mallory": true, "bob": false} {
		require.NoError(t, mgr.CreateMember(root, "team", user, models.MemberWriter, train))
	}
	return &teamEnv{dir: dir, mgr: mgr}
}

// write stores one block of 40 tokens first, first+1, ... as user in target ("" = the own store) and returns its ref.
func (e *teamEnv) write(t *testing.T, user, target string, first int32) models.Ref {
	t.Helper()
	c, err := e.mgr.Context(models.Principal{User: user})
	require.NoError(t, err)
	b := &models.Block{}
	for i := int32(0); i < 40; i++ {
		b.Tokens = append(b.Tokens, first+i)
	}
	ref, _, err := c.AddTo(target, b, models.SourceMeta{Source: fmt.Sprintf("%s-%d", user, first), Version: 1})
	require.NoError(t, err)
	return ref
}

// monitorDir is the existing monitor directory of a principal.
func (e *teamEnv) monitorDir(t *testing.T, pid string) string {
	t.Helper()
	d, err := MonitorDir(e.mgr, pid)
	require.NoError(t, err)
	require.NoError(t, os.MkdirAll(d, 0o750))
	return d
}

func (e *teamEnv) epoch(t *testing.T, pid string) uint64 {
	t.Helper()
	sc, err := e.mgr.PrincipalScope(pid)
	require.NoError(t, err)
	return sc.WriteEpoch()
}

// decodeWords is the detokenizer of the tests: token 7 is the word "w7".
func decodeWords(toks []int32) (string, error) {
	ws := make([]string, len(toks))
	for i, x := range toks {
		ws[i] = fmt.Sprintf("w%d", x)
	}
	return strings.Join(ws, " "), nil
}

// fileAt creates a plain file at the path (it stands in the way of a directory that is needed there) and returns the path.
func fileAt(t *testing.T, elem ...string) string {
	t.Helper()
	p := filepath.Join(elem...)
	require.NoError(t, os.MkdirAll(filepath.Dir(p), 0o750))
	require.NoError(t, os.WriteFile(p, []byte("x"), 0o600))
	return p
}

// dirAt creates a directory at the path (it stands in the way of a file that is needed there).
func dirAt(t *testing.T, elem ...string) {
	t.Helper()
	require.NoError(t, os.MkdirAll(filepath.Join(elem...), 0o750))
}

// frozenOf is a frozen cloze set with one item per unit.
func frozenOf(t *testing.T, epoch uint64, units ...uint64) *FrozenSet {
	t.Helper()
	var us []PrincipalUnit
	for _, u := range units {
		us = append(us, PrincipalUnit{Ref: u, Epoch: epoch, Train: true, Text: strings.Repeat(fmt.Sprintf("word%d ", u), 30)})
	}
	f := BuildFrozen("group:team", us, epoch, ClozeConfig{})
	require.Len(t, f.Items, len(units))
	return f
}

// toolSetOf is a frozen tool task set with one task per source block.
func toolSetOf(t *testing.T, epoch uint64, sources ...uint64) *TaskSet {
	t.Helper()
	var ts []Trace
	for _, s := range sources {
		ts = append(ts, Trace{Seq: s, Epoch: epoch, Task: fmt.Sprintf("task %d", s), Call: fmt.Sprintf("run %d", s), Class: models.ClassOK, Refs: []uint64{s}})
	}
	set := BuildToolTasks("group:team", ts, epoch, 10, 1)
	require.Len(t, set.Items, len(sources))
	return set
}
