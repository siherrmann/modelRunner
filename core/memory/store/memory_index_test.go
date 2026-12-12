package store

import (
	"path/filepath"
	"testing"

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
