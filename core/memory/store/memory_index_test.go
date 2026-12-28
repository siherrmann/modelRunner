package store

import (
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

// The stream of a person lives in its memory directory as stream events of the content WAL (memory_stream.go); the side files (usage, summaries,
// learned, titles) keep their names and line formats.

func TestStreamEventsRoundTrip(t *testing.T) {
	cfg := testCfg()
	m, dir := open(t, cfg)
	ctx, err := m.Context(models.Principal{User: "u1"})
	require.NoError(t, err)
	sc := ctx.UserScope()
	var s Stream
	require.NoError(t, s.Load(sc))
	require.Zero(t, s.Blocks())
	s.Log = append(s.Log, 1, 2, 3, 4)
	require.NoError(t, s.AppendTurn(Turn{U: "q", A: "a", Off: 0, N: 7}))
	s.HotStart = 1
	require.NoError(t, s.Persist())
	ok, err := s.AddRef(1, 99)
	require.False(t, ok, "only the next ordinal is accepted")
	require.Error(t, err)
	// a sealed block of the stream comes back as the block ref of ordinal 0
	refs, err := sc.AppendStream([]*models.Block{mkBlock(nil, 0, 4, 1)})
	require.NoError(t, err)
	ok, err = s.AddRef(0, refs[0])
	require.True(t, ok)
	require.NoError(t, err)
	// a crash (no close): the reopened store replays the stream events from the WAL
	crash(m)
	m2, err := OpenManager(dir, cfg)
	require.NoError(t, err)
	defer m2.Close()
	ctx2, err := m2.Context(models.Principal{User: "u1"})
	require.NoError(t, err)
	var s2 Stream
	require.NoError(t, s2.Load(ctx2.UserScope()))
	require.Equal(t, s.Log, s2.Log)
	require.Equal(t, s.Turns, s2.Turns)
	require.Equal(t, 1, s2.HotStart)
	o, found := s2.Ord(refs[0])
	require.True(t, found)
	require.Equal(t, 0, o)
	// after a clean close the events come from the sealed run
	require.NoError(t, m2.Close())
	m3, err := OpenManager(dir, cfg)
	require.NoError(t, err)
	defer m3.Close()
	ctx3, _ := m3.Context(models.Principal{User: "u1"})
	var s3 Stream
	require.NoError(t, s3.Load(ctx3.UserScope()))
	require.Equal(t, s.Log, s3.Log)
	require.Equal(t, s.Turns, s3.Turns)
}

func TestSideFileNames(t *testing.T) {
	dir := t.TempDir()
	g := &Memory{Kind: models.Global, Dir: dir}
	u := &Memory{Kind: models.User, Dir: dir}
	require.Equal(t, filepath.Join(dir, "global-outcomes"), g.OutcomeLog().dir)
	require.Equal(t, filepath.Join(dir, "outcomes"), u.OutcomeLog().dir)
	require.Equal(t, filepath.Join(dir, "global-titles.jsonl"), g.File("titles.jsonl"))
}

func Test_newIndex(t *testing.T) {
	t.Run("the scan policy of the configuration, else the default", func(t *testing.T) {
		c := newIndex(&Config{ScanAll: 3, LinkPages: 5}, 16).bi.M.cfg
		assert.Equal(t, 3, c.ScanAll)
		assert.Equal(t, 5, c.LinkPages)
		assert.Equal(t, DefaultStructConfig().QueryPages, c.QueryPages)
		assert.Equal(t, 7, newIndex(&Config{QueryPages: 7}, 16).bi.M.cfg.QueryPages)
	})
}

func TestMemory_Owns(t *testing.T) {
	t.Run("results of the same kind, for a group of the same group", func(t *testing.T) {
		g := &Memory{Kind: models.Group, PID: "group:a"}
		assert.True(t, g.Owns(models.Result{Kind: models.Group, Principal: "group:a"}))
		assert.False(t, g.Owns(models.Result{Kind: models.Group, Principal: "group:b"}))
		assert.False(t, g.Owns(models.Result{Kind: models.User}))
		assert.True(t, (&Memory{Kind: models.Global}).Owns(models.Result{Kind: models.Global}))
	})
}

func TestMemories_DropPerson(t *testing.T) {
	t.Run("the index goes, the memory stays", func(t *testing.T) {
		m, dir := open(t, testCfg())
		ms := NewMemories(m, dir, structText)
		sc := contextOf(t, m, "alice").UserScope()
		pm, err := ms.AttachPerson("alice", sc, true)
		require.NoError(t, err)
		require.True(t, pm.HasIndex())
		ms.DropPerson("alice")
		ms.DropPerson("nobody")
		assert.False(t, pm.HasIndex())
		assert.Same(t, pm, ms.Person("alice"))
	})
}

func TestMemories_memoryOf(t *testing.T) {
	t.Run("global, person and unknown scopes", func(t *testing.T) {
		m, dir := open(t, testCfg())
		ms := NewMemories(m, dir, structText)
		sc := contextOf(t, m, "alice").UserScope()
		assert.Nil(t, ms.memoryOf(sc))
		pm, err := ms.AttachPerson("alice", sc, false)
		require.NoError(t, err)
		assert.Same(t, pm, ms.memoryOf(sc))
		assert.Same(t, ms.Global(), ms.memoryOf(m.Global()))
	})
}

func TestMemories_refeed(t *testing.T) {
	e := twoTopicEnv(t)
	sc := e.m.Global()
	t.Run("a block that is gone is an error", func(t *testing.T) {
		assert.Error(t, e.ms.refeed(map[*Scope][]models.Ref{sc: {models.RefOf(0, 9999)}}))
	})
	t.Run("a scope without a memory is skipped", func(t *testing.T) {
		assert.NoError(t, e.ms.refeed(map[*Scope][]models.Ref{contextOf(t, e.m, "alice").UserScope(): {1}}))
	})
}
