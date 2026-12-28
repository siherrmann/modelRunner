package worker

import (
	"errors"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// goldenOf reads the golden log of a principal.
func goldenOf(t *testing.T, e *teamEnv, pid string) []GoldenEntry {
	t.Helper()
	l, err := OpenGoldenLog(e.monitorDir(t, pid))
	require.NoError(t, err)
	es, err := l.All()
	require.NoError(t, err)
	return es
}

func TestMonitorDir(t *testing.T) {
	e := newTeamEnv(t)
	t.Run("lies in the state directory of the principal", func(t *testing.T) {
		state, err := e.mgr.PrincipalDir("user:alice")
		require.NoError(t, err)
		d, err := MonitorDir(e.mgr, "user:alice")
		require.NoError(t, err)
		assert.Equal(t, filepath.Join(state, "monitor"), d)
	})
	t.Run("a bare name is a group", func(t *testing.T) {
		bare, err := MonitorDir(e.mgr, "team")
		require.NoError(t, err)
		full, err := MonitorDir(e.mgr, "group:team")
		require.NoError(t, err)
		assert.Equal(t, full, bare)
	})
	t.Run("an invalid id is refused", func(t *testing.T) {
		_, err := MonitorDir(e.mgr, "user:")
		assert.ErrorIs(t, err, models.ErrBadID)
	})
}

func TestExchangeLog_Remember(t *testing.T) {
	e := newTeamEnv(t)
	t.Run("only the newest exchange waits for a verdict", func(t *testing.T) {
		l := &ExchangeLog{Mgr: e.mgr}
		l.Remember("alice", "first?", "one", "", nil, nil)
		l.Remember("alice", "second?", "two", "", nil, nil)
		require.NoError(t, l.Mark("alice", VerdictGood, 1))
		es := goldenOf(t, e, "user:alice")
		require.Len(t, es, 1)
		assert.Equal(t, "second?", es[0].Q)
	})
	t.Run("the notes are copied", func(t *testing.T) {
		l := &ExchangeLog{Mgr: e.mgr}
		notes := []models.Note{{Text: "as presented"}}
		l.Remember("mallory", "q", "a", "", notes, nil)
		notes[0].Text = "changed by the next turn"
		require.NoError(t, l.Mark("mallory", VerdictGood, 1))
		es := goldenOf(t, e, "user:mallory")
		require.Len(t, es, 1)
		assert.Equal(t, []string{"as presented"}, es[0].Excerpts)
	})
}

func TestExchangeLog_Reset(t *testing.T) {
	e := newTeamEnv(t)
	t.Run("a forgotten exchange cannot be rated", func(t *testing.T) {
		l := &ExchangeLog{Mgr: e.mgr}
		l.Remember("alice", "q", "a", "", nil, nil)
		l.Reset()
		assert.Error(t, l.Mark("alice", VerdictGood, 1))
		assert.Empty(t, goldenOf(t, e, "user:alice"))
	})
}

func TestExchangeLog_ResolveImplicit(t *testing.T) {
	for name, tc := range map[string]struct {
		user, next string
		want       []Verdict
	}{
		"a follow-up question is a weak acceptance":   {"alice", "And who leads the project?", []Verdict{VerdictImplicitGood}},
		"a correction is a weak rejection":            {"alice", "No, that is wrong", []Verdict{VerdictImplicitBad}},
		"an empty message says nothing":               {"alice", "  ", nil},
		"the message of another user says nothing":    {"bob", "And who leads the project?", nil},
		"an exchange is resolved by one message only": {"alice", "Thanks for the answer", []Verdict{VerdictImplicitGood}},
	} {
		t.Run(name, func(t *testing.T) {
			e := newTeamEnv(t)
			l := &ExchangeLog{Mgr: e.mgr}
			l.Remember("alice", "What is the budget code?", "KV-1", "v1", nil, nil)
			l.ResolveImplicit(tc.user, tc.next, 5)
			l.ResolveImplicit(tc.user, tc.next, 5)
			var got []Verdict
			for _, en := range goldenOf(t, e, "user:alice") {
				got = append(got, en.Verdict)
				assert.Equal(t, uint32(5), en.Member)
			}
			assert.Equal(t, tc.want, got)
		})
	}
	t.Run("an explicit verdict is not overruled", func(t *testing.T) {
		e := newTeamEnv(t)
		l := &ExchangeLog{Mgr: e.mgr}
		l.Remember("alice", "q", "a", "", nil, nil)
		require.NoError(t, l.Mark("alice", VerdictBad, 1))
		l.ResolveImplicit("alice", "And who leads the project?", 1)
		es := goldenOf(t, e, "user:alice")
		require.Len(t, es, 1)
		assert.Equal(t, VerdictBad, es[0].Verdict)
	})
}

func TestExchangeLog_Mark(t *testing.T) {
	e := newTeamEnv(t)
	l := &ExchangeLog{Mgr: e.mgr}
	t.Run("without an exchange there is nothing to rate", func(t *testing.T) {
		assert.ErrorContains(t, l.Mark("alice", VerdictGood, 1), "no exchange")
	})
	t.Run("another user cannot rate the exchange", func(t *testing.T) {
		l.Remember("alice", "q", "a", "", nil, nil)
		assert.ErrorContains(t, l.Mark("bob", VerdictBad, 2), "no exchange")
		assert.False(t, l.last.Marked, "alice's own verdict still counts")
		assert.Empty(t, goldenOf(t, e, "user:alice"))
		assert.Empty(t, goldenOf(t, e, "user:bob"))
	})
	t.Run("the verdict is logged with member, stack and write epoch", func(t *testing.T) {
		e.write(t, "alice", "", 100)
		l.Remember("alice", "q", "a", "v7", nil, nil)
		require.NoError(t, l.Mark("alice", VerdictGood, 3))
		es := goldenOf(t, e, "user:alice")
		require.Len(t, es, 1)
		assert.Equal(t, GoldenEntry{Seq: 1, T: es[0].T, Member: 3, Epoch: e.epoch(t, "user:alice"), Q: "q", A: "a", Verdict: VerdictGood, Stack: "v7"}, es[0])
		assert.NotZero(t, es[0].Epoch)
	})
}

func TestExchangeLog_log(t *testing.T) {
	notes := []models.Note{{Text: "global", Role: models.NoteExcerpt, Value: 0.5}, {Text: "of the team", Principal: "group:team", Role: models.NoteExcerpt, Value: 0.7},
		{Text: "private", Principal: "user:alice", Role: models.NoteCards}, {Text: "of others", Principal: "group:other"}}
	t.Run("a group sees only global excerpts and its own", func(t *testing.T) {
		e := newTeamEnv(t)
		l := &ExchangeLog{Mgr: e.mgr}
		require.NoError(t, l.log(&exchange{Q: "q", A: "a", Notes: notes, User: "alice", ShareTo: []string{"team"}}, VerdictGood, 1))
		own := goldenOf(t, e, "user:alice")
		require.Len(t, own, 1)
		assert.Equal(t, []string{"global", "of the team", "private", "of others"}, own[0].Excerpts)
		shared := goldenOf(t, e, "group:team")
		require.Len(t, shared, 1)
		assert.Equal(t, []string{"global", "of the team"}, shared[0].Excerpts)
		assert.Equal(t, []string{models.NoteExcerpt, models.NoteExcerpt}, shared[0].ExRole)
		assert.Equal(t, []float64{0.5, 0.7}, shared[0].ExValue)
	})
	t.Run("an unknown group is reported and the other logs are written", func(t *testing.T) {
		e := newTeamEnv(t)
		l := &ExchangeLog{Mgr: e.mgr}
		err := l.log(&exchange{Q: "q", A: "a", User: "alice", ShareTo: []string{"nobody", "team"}}, VerdictGood, 1)
		assert.ErrorIs(t, err, models.ErrNoPrincipal)
		assert.Len(t, goldenOf(t, e, "user:alice"), 1)
		assert.Len(t, goldenOf(t, e, "group:team"), 1)
	})
	t.Run("a log that cannot be opened is an error", func(t *testing.T) {
		e := newTeamEnv(t)
		d, err := e.mgr.PrincipalDir("group:team")
		require.NoError(t, err)
		fileAt(t, d, "monitor")
		l := &ExchangeLog{Mgr: e.mgr}
		assert.Error(t, l.log(&exchange{Q: "q", A: "a", User: "alice", ShareTo: []string{"team"}}, VerdictGood, 1))
	})
}

func TestExchangeLog_RecordGroundedness(t *testing.T) {
	notes := []models.Note{{Text: "The project lead of Zorblax is Ingrid Voss."}}
	records := func(t *testing.T, e *teamEnv, user string) []MetricRecord {
		t.Helper()
		ms, err := OpenMonitorStore(e.monitorDir(t, store.PersonID(user)))
		require.NoError(t, err)
		rs, err := ms.Records()
		require.NoError(t, err)
		return rs
	}
	t.Run("claims and supported claims are recorded for the user", func(t *testing.T) {
		e := newTeamEnv(t)
		e.write(t, "alice", "", 100)
		l := &ExchangeLog{Mgr: e.mgr}
		l.RecordGroundedness("alice", "Ask Ingrid Voss or Hannah Brecht.", "v2", notes)
		rs := records(t, e, "alice")
		require.Len(t, rs, 1)
		assert.Equal(t, "ground", rs[0].Kind)
		assert.Equal(t, "v2", rs[0].Version)
		assert.Equal(t, e.epoch(t, "user:alice"), rs[0].Epoch)
		want := CheckAnswer("Ask Ingrid Voss or Hannah Brecht.", []string{notes[0].Text}, nil)
		assert.Equal(t, map[string]float64{"claims": float64(want.N), "supported": float64(want.Supported)}, rs[0].Metrics)
		assert.Less(t, rs[0].Metrics["supported"], rs[0].Metrics["claims"])
	})
	t.Run("an answer without excerpts is not measured", func(t *testing.T) {
		e := newTeamEnv(t)
		l := &ExchangeLog{Mgr: e.mgr}
		l.RecordGroundedness("alice", "Ingrid Voss", "", nil)
		assert.Empty(t, records(t, e, "alice"))
	})
	t.Run("an anonymous or invalid user leaves no directory behind", func(t *testing.T) {
		e := newTeamEnv(t)
		l := &ExchangeLog{Mgr: e.mgr}
		before, err := filepath.Glob(filepath.Join(e.dir, "pstate", "*"))
		require.NoError(t, err)
		l.RecordGroundedness("", "Ingrid Voss", "", notes)
		l.RecordGroundedness("a/../b", "Ingrid Voss", "", notes)
		after, err := filepath.Glob(filepath.Join(e.dir, "pstate", "*"))
		require.NoError(t, err)
		assert.Equal(t, before, after)
	})
	t.Run("an unusable monitor directory does not reach the turn", func(t *testing.T) {
		e := newTeamEnv(t)
		d, err := e.mgr.PrincipalDir("user:alice")
		require.NoError(t, err)
		fileAt(t, d, "monitor")
		assert.NotPanics(t, func() { (&ExchangeLog{Mgr: e.mgr}).RecordGroundedness("alice", "Ingrid Voss", "", notes) })
	})
}

func TestPrincipalUnits(t *testing.T) {
	e := newTeamEnv(t)
	a := e.write(t, "alice", "team", 100)
	b := e.write(t, "bob", "team", 200)
	c := e.write(t, "alice", "team", 300)
	t.Run("text, writer, epoch and training flag of every live unit", func(t *testing.T) {
		us, err := PrincipalUnits(e.mgr, "team", decodeWords)
		require.NoError(t, err)
		require.Len(t, us, 3)
		var refs []uint64
		for _, u := range us {
			refs = append(refs, u.Ref)
		}
		assert.Equal(t, []uint64{uint64(a), uint64(b), uint64(c)}, refs, "in the order they were written")
		assert.Equal(t, e.mgr.MemberID("alice"), us[0].Member)
		assert.Equal(t, e.mgr.MemberID("bob"), us[1].Member)
		assert.Equal(t, []bool{true, false, true}, []bool{us[0].Train, us[1].Train, us[2].Train}, "bob does not allow training")
		assert.Less(t, us[0].Epoch, us[1].Epoch)
		assert.Contains(t, us[2].Text, "w300 w301")
	})
	t.Run("a unit that cannot be decoded is left out", func(t *testing.T) {
		us, err := PrincipalUnits(e.mgr, "team", func(toks []int32) (string, error) {
			if toks[0] == 200 {
				return "", errors.New("bad token")
			}
			return decodeWords(toks)
		})
		require.NoError(t, err)
		assert.Len(t, us, 2)
	})
	t.Run("a unit of the system counts as trainable", func(t *testing.T) {
		sc, err := e.mgr.PrincipalScope("user:carol")
		require.ErrorIs(t, err, models.ErrNoPrincipal)
		require.Nil(t, sc)
		_, err = e.mgr.EnsurePerson("carol")
		require.NoError(t, err)
		sc, err = e.mgr.PrincipalScope("user:carol")
		require.NoError(t, err)
		_, _, err = sc.Add(&models.Block{Tokens: []int32{1, 2, 3}}, models.SourceMeta{Source: "sys", Version: 1})
		require.NoError(t, err)
		us, err := PrincipalUnits(e.mgr, "user:carol", decodeWords)
		require.NoError(t, err)
		require.Len(t, us, 1)
		assert.Zero(t, us[0].Member)
		assert.True(t, us[0].Train)
	})
	t.Run("an unknown principal is an error", func(t *testing.T) {
		_, err := PrincipalUnits(e.mgr, "nobody", decodeWords)
		assert.ErrorIs(t, err, models.ErrNoPrincipal)
	})
}
