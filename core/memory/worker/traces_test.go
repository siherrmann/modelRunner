package worker

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// tracePool is a pool over an outcome log with one verified call.
func tracePool(t *testing.T) *TracePool {
	t.Helper()
	ol := (&store.Memory{Kind: models.User, Dir: t.TempDir()}).OutcomeLog()
	t.Cleanup(func() { _ = ol.Close() })
	_, err := ol.CreateOutcome("task", "run", models.ClassOK, nil, 1)
	require.NoError(t, err)
	return &TracePool{Dir: filepath.Join(t.TempDir(), "monitor"), Log: ol}
}

func TestTracePool_Refresh(t *testing.T) {
	t.Run("a directory that cannot be created is an error", func(t *testing.T) {
		p := tracePool(t)
		fileAt(t, p.Dir)
		_, _, err := p.Refresh()
		assert.Error(t, err)
	})
	for name, file := range map[string]string{"traces": "traces.jsonl", "state": "traces.json"} {
		t.Run("a failed write of the "+name+" does not lose the records", func(t *testing.T) {
			p := tracePool(t)
			dirAt(t, p.Dir, file)
			_, _, err := p.Refresh()
			require.Error(t, err)
			require.NoError(t, os.Remove(filepath.Join(p.Dir, file)))
			n, _, err := p.Refresh()
			require.NoError(t, err)
			assert.Equal(t, 1, n, "the watermark did not move")
			ts, err := p.Traces()
			require.NoError(t, err)
			require.NotEmpty(t, ts)
			assert.Equal(t, "run", ts[0].Call)
		})
	}
}

func TestTracePool_Traces(t *testing.T) {
	t.Run("no pool yet", func(t *testing.T) {
		ts, err := (&TracePool{Dir: t.TempDir()}).Traces()
		require.NoError(t, err)
		assert.Empty(t, ts)
	})
	t.Run("the last judgement counts and torn or stray lines are skipped", func(t *testing.T) {
		p := &TracePool{Dir: t.TempDir()}
		require.NoError(t, os.WriteFile(p.path(), []byte(`{"trace":{"seq":1,"task":"a","call":"x"}}
{"trace":{"seq
{"judge":-1,"of":1}
{"judge":1,"of":99}
{"judge":1,"of":1}
`), 0o600))
		ts, err := p.Traces()
		require.NoError(t, err)
		require.Len(t, ts, 1)
		assert.True(t, ts[0].Good)
		assert.False(t, ts[0].Bad)
	})
}

func TestSelectTraces(t *testing.T) {
	ok := func(seq uint64, task, call string, good bool) Trace {
		return Trace{Seq: seq, Task: task, Call: call, Class: models.ClassOK, Good: good}
	}
	calls := func(ts []Trace) (out []string) {
		for _, x := range ts {
			out = append(out, x.Call)
		}
		return
	}
	t.Run("the user's good ones first, then the newest, in log order", func(t *testing.T) {
		ts := []Trace{ok(1, "a", "a1", true), ok(2, "b", "b1", false), ok(3, "c", "c1", false), ok(4, "d", "d1", false)}
		assert.Equal(t, []string{"a1", "d1"}, calls(SelectTraces(ts, SelectOpts{MaxTraces: 2})))
	})
	t.Run("a task keeps its newest calls, each once", func(t *testing.T) {
		ts := []Trace{ok(1, "a", "one", false), ok(2, "a", "two", false), ok(3, "A ", "two", false), ok(4, "a", "three", false), ok(5, "a", "four", false)}
		assert.Equal(t, []string{"two", "three", "four"}, calls(SelectTraces(ts, SelectOpts{})))
		assert.Equal(t, []string{"four"}, calls(SelectTraces(ts, SelectOpts{PerTask: 1})))
	})
}
