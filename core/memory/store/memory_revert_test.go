package store

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

// sideRefs lists the refs of a titles file and the texts of a summaries file in dir.
func sideRefs(t *testing.T, dir, prefix string) (titles []uint64, sums []string) {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(dir, prefix+"titles.jsonl"))
	require.NoError(t, err)
	for _, ln := range splitLines(b) {
		var r titleRec
		require.NoError(t, json.Unmarshal(ln, &r))
		titles = append(titles, r.Ref)
	}
	b, err = os.ReadFile(filepath.Join(dir, prefix+"summaries.jsonl"))
	require.NoError(t, err)
	for _, ln := range splitLines(b) {
		var r models.SummaryRec
		require.NoError(t, json.Unmarshal(ln, &r))
		sums = append(sums, r.Text)
	}
	return titles, sums
}

func Test_refsOf(t *testing.T) {
	removed := map[models.Ref]bool{5: true}
	t.Run("one member was removed", func(t *testing.T) { assert.True(t, refsOf([]uint64{1, 5}, removed)) })
	t.Run("no member was removed", func(t *testing.T) { assert.False(t, refsOf([]uint64{1, 2}, removed)) })
}

func Test_cleanRefFiles(t *testing.T) {
	t.Run("records of removed blocks go, the others and unreadable lines stay", func(t *testing.T) {
		dir := t.TempDir()
		jsonLines(t, filepath.Join(dir, "p-titles.jsonl"), titleRec{Ref: 1, Title: "a"}, titleRec{Ref: 5, Title: "b"})
		jsonLines(t, filepath.Join(dir, "p-summaries.jsonl"), models.SummaryRec{Text: "keep", Members: []uint64{1}}, models.SummaryRec{Text: "go", Members: []uint64{1, 5}})
		require.NoError(t, cleanRefFiles(dir, "p-", map[models.Ref]bool{5: true}))
		titles, sums := sideRefs(t, dir, "p-")
		assert.Equal(t, []uint64{1}, titles)
		assert.Equal(t, []string{"keep"}, sums)
	})
	t.Run("no files", func(t *testing.T) { assert.NoError(t, cleanRefFiles(t.TempDir(), "", nil)) })
	t.Run("a directory in place of the file", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.Mkdir(filepath.Join(dir, "summaries.jsonl"), 0o750))
		assert.Error(t, cleanRefFiles(dir, "", nil))
	})
}

func TestManager_revertDerived(t *testing.T) {
	root := models.Principal{Roles: []string{models.RoleAdmin}}
	yes := func(models.PromotionRequest) bool { return true }
	t.Run("a person: stream, side files and outcome log are cut, promoted copies lose their records everywhere", func(t *testing.T) {
		m, dir := open(t, testCfg())
		require.NoError(t, m.CreatePrincipal(root, "pub", "alice"))
		require.NoError(t, m.CreatePrincipal(root, "other", "alice"))
		ms := NewMemories(m, dir, structText)
		require.NoError(t, ms.OpenGlobalIndex())
		c := contextOf(t, m, "alice", "pub", "other")
		s, marks, refs := chatStream(t, c, 3)
		for _, to := range []string{"global", "pub", "other"} {
			_, err := c.Promote(refs[2:], to, yes)
			require.NoError(t, err)
		}
		copyIn := func(sc *Scope) uint64 { return uint64(sc.allRefs()[0]) }
		pubScope, err := m.PrincipalScope("pub")
		require.NoError(t, err)
		pubDir, err := m.PrincipalDir("pub")
		require.NoError(t, err)
		udir := UserStateDir(dir, "alice")
		logs := map[string]*Memory{"global": {Kind: models.Global, Dir: dir}, "pub": {Kind: models.Group, Dir: pubDir}, "alice": {Kind: models.User, Dir: udir}}
		record := func(who string, r uint64) {
			jsonLines(t, logs[who].File("titles.jsonl"), titleRec{Ref: r, Title: "x"}, titleRec{Ref: 7, Title: "stays"})
			jsonLines(t, logs[who].File("summaries.jsonl"), models.SummaryRec{Text: "of the copy", Members: []uint64{r}}, models.SummaryRec{Text: "stays", Members: []uint64{7}})
			for _, ref := range []uint64{r, 7} {
				_, err := logs[who].OutcomeLog().Append(models.Outcome{Kind: models.OutcomeRecall, Epoch: 1, Refs: []uint64{ref}})
				require.NoError(t, err)
			}
		}
		record("global", copyIn(m.Global()))
		record("pub", copyIn(pubScope))
		record("alice", uint64(refs[2]))

		var done []string
		m.SetRollbackStages(models.RollbackStage{Name: "derived", Run: func(p *models.RollbackPlan) error {
			return ms.Maintenance().Revert(p, func(pid string) { done = append(done, pid) })
		}})
		plan, err := m.CreateRollback(models.Principal{User: "alice"}, models.RollbackSpec{Principal: "user:alice", ToEpoch: marks[1], HasEpoch: true})
		require.NoError(t, err)
		assert.Equal(t, 3, plan.Promoted)
		assert.Equal(t, []string{"user:alice"}, done)

		var back Stream
		require.NoError(t, back.Load(c.UserScope()))
		assert.Equal(t, s.Turns[:2], back.Turns)
		assert.Equal(t, refs[:2], back.RefList())
		for who, pm := range logs {
			prefix := ""
			if who == "global" {
				prefix = "global-"
			}
			titles, sums := sideRefs(t, pm.Dir, prefix)
			assert.Equal(t, []uint64{7}, titles, who)
			assert.Equal(t, []string{"stays"}, sums, who)
			all := pm.OutcomeLog().All()
			require.Len(t, all, 1, who)
			assert.Equal(t, []uint64{7}, all[0].Refs, who)
			if who != "global" { // the structure of the global memory is loaded, it is reset by the next learning step or attach
				assert.FileExists(t, pm.File("learn-reset"), who)
			}
		}
	})
	t.Run("a bad principal id", func(t *testing.T) {
		m, dir := open(t, testCfg())
		assert.ErrorIs(t, m.revertDerived(dir, &models.RollbackPlan{PID: "nobody"}, nil, nil), models.ErrBadID)
	})
	t.Run("an error of the rebuild stops the stage", func(t *testing.T) {
		m, dir := open(t, testCfg())
		boom := errors.New("boom")
		called := false
		err := m.revertDerived(dir, &models.RollbackPlan{PID: "group:x"}, func() error { return boom }, func(string) { called = true })
		assert.ErrorIs(t, err, boom)
		assert.False(t, called)
	})
}

func Test_filterJSONL(t *testing.T) {
	write := func(t *testing.T, s string) string {
		p := filepath.Join(t.TempDir(), "f.jsonl")
		require.NoError(t, os.WriteFile(p, []byte(s), 0o600))
		return p
	}
	t.Run("the removed lines are counted, empty lines go with a rewrite", func(t *testing.T) {
		p := write(t, "a\n\nb\na")
		n, err := filterJSONL(p, func(l []byte) bool { return string(l) != "b" })
		require.NoError(t, err)
		assert.Equal(t, 1, n)
		b, err := os.ReadFile(p)
		require.NoError(t, err)
		assert.Equal(t, "a\na\n", string(b))
	})
	t.Run("a file without removed lines is not touched", func(t *testing.T) {
		p := write(t, "a\n\nb")
		n, err := filterJSONL(p, func([]byte) bool { return true })
		require.NoError(t, err)
		assert.Zero(t, n)
		b, err := os.ReadFile(p)
		require.NoError(t, err)
		assert.Equal(t, "a\n\nb", string(b))
	})
	t.Run("a missing file", func(t *testing.T) {
		n, err := filterJSONL(filepath.Join(t.TempDir(), "none"), nil)
		assert.NoError(t, err)
		assert.Zero(t, n)
	})
	t.Run("a directory", func(t *testing.T) {
		_, err := filterJSONL(t.TempDir(), nil)
		assert.Error(t, err)
	})
}
