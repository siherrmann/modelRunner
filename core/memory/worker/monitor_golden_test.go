package worker

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestVerdict_Explicit(t *testing.T) {
	t.Run("only what the user said", func(t *testing.T) {
		assert.True(t, VerdictGood.Explicit())
		assert.True(t, VerdictBad.Explicit())
		assert.False(t, VerdictImplicitGood.Explicit())
		assert.False(t, VerdictImplicitBad.Explicit())
	})
}

func TestVerdict_Accepted(t *testing.T) {
	t.Run("good and implicit good", func(t *testing.T) {
		assert.True(t, VerdictGood.Accepted())
		assert.True(t, VerdictImplicitGood.Accepted())
		assert.False(t, VerdictBad.Accepted())
		assert.False(t, VerdictImplicitBad.Accepted())
	})
}

func TestOpenGoldenLog(t *testing.T) {
	t.Run("reopen keeps the entries and continues", func(t *testing.T) {
		_, dir := goldenSix(t)
		l2, err := OpenGoldenLog(dir)
		require.NoError(t, err)
		es, _ := l2.All()
		require.Len(t, es, 6)
		require.EqualValues(t, 6, es[5].Seq)
		e, err := l2.Append(GoldenEntry{Q: "x", Verdict: VerdictGood})
		require.NoError(t, err)
		assert.EqualValues(t, 7, e.Seq)
		assert.NotZero(t, e.T)
	})
	t.Run("directory cannot be made", func(t *testing.T) {
		f := filepath.Join(t.TempDir(), "file")
		require.NoError(t, os.WriteFile(f, nil, 0o644))
		_, err := OpenGoldenLog(f)
		assert.Error(t, err)
	})
}

func TestGoldenLog_readLocked(t *testing.T) {
	t.Run("broken lines are skipped", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "g.jsonl")
		require.NoError(t, os.WriteFile(p, []byte("{\"seq\":1}\n{broken\n{\"q\":\"no seq\"}\n{\"seq\":2}\n"), 0o644))
		es, err := (&GoldenLog{path: p}).readLocked()
		require.NoError(t, err)
		require.Len(t, es, 2)
	})
}

func TestGoldenLog_Append(t *testing.T) {
	t.Run("assigns rising numbers, keeps a given time", func(t *testing.T) {
		l, err := OpenGoldenLog(t.TempDir())
		require.NoError(t, err)
		a, err := l.Append(GoldenEntry{T: 5})
		require.NoError(t, err)
		b, err := l.Append(GoldenEntry{})
		require.NoError(t, err)
		assert.EqualValues(t, 5, a.T)
		assert.Equal(t, a.Seq+1, b.Seq)
	})
}

func TestGoldenLog_All(t *testing.T) {
	t.Run("in order", func(t *testing.T) {
		l, _ := goldenSix(t)
		es, err := l.All()
		require.NoError(t, err)
		require.Len(t, es, 6)
		assert.Equal(t, "q0", es[0].Q)
		assert.Equal(t, "q5", es[5].Q)
	})
}

func TestGoldenLog_Accepted(t *testing.T) {
	l, _ := goldenSix(t)
	t.Run("explicit only", func(t *testing.T) {
		acc, _ := l.Accepted(false)
		require.Len(t, acc, 3)
	})
	t.Run("with implicit", func(t *testing.T) {
		acc, _ := l.Accepted(true)
		require.Len(t, acc, 4)
	})
}

func TestGoldenLog_Remove(t *testing.T) {
	t.Run("by epoch and by member; numbers continue", func(t *testing.T) {
		l, _ := goldenSix(t)
		n, err := l.Remove(func(e GoldenEntry) bool { return e.Epoch > 30 })
		require.NoError(t, err)
		require.Equal(t, 3, n)
		n, err = l.Remove(func(e GoldenEntry) bool { return e.Member == 1 })
		require.NoError(t, err)
		require.Equal(t, 2, n, "remove by member")
		e, _ := l.Append(GoldenEntry{Q: "x", Verdict: VerdictGood})
		require.EqualValues(t, 7, e.Seq, "seq continues after removal")
		n, err = l.Remove(func(GoldenEntry) bool { return false })
		require.NoError(t, err)
		assert.Zero(t, n)
	})
}

func TestImplicitVerdict(t *testing.T) {
	const q = "What is the budget code?"
	for _, c := range []struct {
		name, next string
		want       Verdict
		ok         bool
	}{
		{"correction", "No, that is wrong", VerdictImplicitBad, true},
		{"german correction", "falsch", VerdictImplicitBad, true},
		{"bare no", "No", VerdictImplicitBad, true},
		{"repetition", "What is the budget code", VerdictImplicitBad, true},
		{"follow-up", "Thanks. And who leads the project?", VerdictImplicitGood, true},
		{"word starting with no", "Now tell me more", VerdictImplicitGood, true},
		{"empty", "  ", "", false},
	} {
		t.Run(c.name, func(t *testing.T) {
			v, ok := ImplicitVerdict(q, c.next)
			assert.Equal(t, c.ok, ok)
			assert.Equal(t, c.want, v)
		})
	}
}

func TestSimilarity(t *testing.T) {
	for _, c := range []struct {
		name, a, b string
		want       float64
	}{
		{"same words", "A b c", "c, b, a", 1},
		{"disjoint", "a b", "c d", 0},
		{"half", "a b", "a c", 0.5},
		{"both empty", "", "!", 1},
		{"one empty", "", "a", 0},
	} {
		t.Run(c.name, func(t *testing.T) { assert.InDelta(t, c.want, Similarity(c.a, c.b), 1e-9) })
	}
}

func TestAgree(t *testing.T) {
	t.Run("similar enough", func(t *testing.T) {
		require.True(t, Agree("The code is KV-77421.", "the code is kv 77421", 0.8))
		require.False(t, Agree("It is 5.", "The code is KV-77421.", 0.8))
	})
	t.Run("fuzzy 0 needs equality", func(t *testing.T) {
		assert.True(t, Agree("A, b!", "a b", 0))
		assert.False(t, Agree("a b c", "a b", 0))
	})
	t.Run("empty accepted answer", func(t *testing.T) {
		assert.True(t, Agree(" ", "", 0.5))
		assert.False(t, Agree("x", "", 0.5))
	})
}

func TestFeedback(t *testing.T) {
	t.Run("counts, rates and stacks", func(t *testing.T) {
		l, _ := goldenSix(t)
		es, _ := l.All()
		fb := Feedback(es, 0.95)
		require.False(t, fb.Good != 3 || fb.Bad != 2 || fb.ImplicitGood != 1, "%+v", fb)
		assert.InDelta(t, 0.6, fb.ExplicitRate, 1e-9)
		assert.Less(t, fb.ExplicitLo, 0.6)
		assert.Greater(t, fb.ExplicitHi, 0.6)
		assert.InDelta(t, 4.0/6, fb.AllRate, 1e-9)
		assert.InDelta(t, 2.0/3, fb.FirstHalfRate, 1e-9)
		assert.InDelta(t, 2.0/3, fb.SecondHalfRat, 1e-9)
		assert.Equal(t, [2]int{4, 6}, fb.ByStack["s1"])
	})
	t.Run("empty log", func(t *testing.T) {
		fb := Feedback(nil, 0.95)
		assert.Zero(t, fb.N)
		assert.Zero(t, fb.AllRate)
	})
}

// goldenSix is a log of six entries of two members: four accepted (one of them only implicitly), two bad.
func goldenSix(t *testing.T) (*GoldenLog, string) {
	t.Helper()
	dir := t.TempDir()
	l, err := OpenGoldenLog(dir)
	require.NoError(t, err)
	for i := 0; i < 6; i++ {
		v := VerdictGood
		if i%3 == 2 {
			v = VerdictBad
		}
		if i == 4 {
			v = VerdictImplicitGood
		}
		_, err := l.Append(GoldenEntry{Member: uint32(1 + i%2), Epoch: uint64(10 * (i + 1)), Q: fmt.Sprint("q", i), A: "a", Verdict: v, Stack: "s1"})
		require.NoError(t, err)
	}
	return l, dir
}
