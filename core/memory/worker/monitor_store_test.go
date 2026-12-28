package worker

import (
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/core/learn/gate"
)

func TestOpenMonitorStore(t *testing.T) {
	t.Run("creates the directory", func(t *testing.T) {
		d := filepath.Join(t.TempDir(), "a", "b")
		_, err := OpenMonitorStore(d)
		require.NoError(t, err)
		assert.DirExists(t, d)
	})
	t.Run("a file in the way is an error", func(t *testing.T) {
		_, err := OpenMonitorStore(fileAt(t, t.TempDir(), "x"))
		assert.Error(t, err)
	})
}

func TestMonitorStore_Append(t *testing.T) {
	t.Run("sets the time when it is missing", func(t *testing.T) {
		s := &MonitorStore{Dir: t.TempDir()}
		require.NoError(t, s.Append(MetricRecord{Kind: "gate"}))
		require.NoError(t, s.Append(MetricRecord{Kind: "gate", T: 5}))
		rs, err := s.Records()
		require.NoError(t, err)
		require.Len(t, rs, 2)
		assert.NotZero(t, rs[0].T)
		assert.Equal(t, int64(5), rs[1].T)
	})
	t.Run("a value that json cannot hold is refused", func(t *testing.T) {
		s := &MonitorStore{Dir: t.TempDir()}
		assert.Error(t, s.Append(MetricRecord{Metrics: map[string]float64{"cloze": math.NaN()}}))
		rs, err := s.Records()
		require.NoError(t, err)
		assert.Empty(t, rs)
	})
	t.Run("a missing directory is an error", func(t *testing.T) {
		assert.Error(t, (&MonitorStore{Dir: filepath.Join(t.TempDir(), "gone")}).Append(MetricRecord{}))
	})
}

func TestMonitorStore_Records(t *testing.T) {
	t.Run("no series yet", func(t *testing.T) {
		rs, err := (&MonitorStore{Dir: t.TempDir()}).Records()
		require.NoError(t, err)
		assert.Empty(t, rs)
	})
	t.Run("a torn line is skipped", func(t *testing.T) {
		s := &MonitorStore{Dir: t.TempDir()}
		require.NoError(t, os.WriteFile(s.metricsPath(), []byte("{\"epoch\":1}\n{\"epo\n{\"epoch\":3}\n"), 0o600))
		rs, err := s.Records()
		require.NoError(t, err)
		require.Len(t, rs, 2)
		assert.Equal(t, []uint64{1, 3}, []uint64{rs[0].Epoch, rs[1].Epoch})
	})
	t.Run("an unreadable series is an error", func(t *testing.T) {
		s := &MonitorStore{Dir: t.TempDir()}
		dirAt(t, s.metricsPath())
		_, err := s.Records()
		assert.Error(t, err)
	})
}

func TestMonitorStore_DropRecordsAfter(t *testing.T) {
	t.Run("nothing beyond the epoch leaves the file alone", func(t *testing.T) {
		s := &MonitorStore{Dir: t.TempDir()}
		require.NoError(t, s.Append(MetricRecord{Epoch: 5}))
		before, err := os.ReadFile(s.metricsPath())
		require.NoError(t, err)
		n, err := s.DropRecordsAfter(5)
		require.NoError(t, err)
		assert.Zero(t, n)
		after, err := os.ReadFile(s.metricsPath())
		require.NoError(t, err)
		assert.Equal(t, before, after)
	})
	t.Run("a rewrite that fails keeps the series", func(t *testing.T) {
		s := &MonitorStore{Dir: t.TempDir()}
		require.NoError(t, s.Append(MetricRecord{Epoch: 5}))
		dirAt(t, s.metricsPath()+".tmp")
		_, err := s.DropRecordsAfter(1)
		assert.Error(t, err)
		rs, err := s.Records()
		require.NoError(t, err)
		assert.Len(t, rs, 1)
	})
	t.Run("an unreadable series is an error", func(t *testing.T) {
		s := &MonitorStore{Dir: t.TempDir()}
		dirAt(t, s.metricsPath())
		_, err := s.DropRecordsAfter(1)
		assert.Error(t, err)
	})
}

func TestMonitorStore_scorePath(t *testing.T) {
	s := &MonitorStore{Dir: "d"}
	t.Run("no version is the base", func(t *testing.T) {
		assert.Equal(t, filepath.Join("d", "scores", "f", "base.json"), s.scorePath("f", ""))
	})
	t.Run("separators of a version do not leave the directory", func(t *testing.T) {
		assert.Equal(t, filepath.Join("d", "scores", "f", "a_b_c.json"), s.scorePath("f", "a:b/c"))
	})
}

func TestMonitorStore_PutScores(t *testing.T) {
	c := gate.ClozeScores{Loss: []float64{1}}
	t.Run("a file in place of the directory is an error", func(t *testing.T) {
		s := &MonitorStore{Dir: t.TempDir()}
		fileAt(t, s.Dir, "scores")
		assert.Error(t, s.PutScores("f", "v", c))
	})
	t.Run("a failed write leaves no scores", func(t *testing.T) {
		s := &MonitorStore{Dir: t.TempDir()}
		dirAt(t, s.scorePath("f", "v")+".tmp")
		assert.Error(t, s.PutScores("f", "v", c))
		_, ok := s.GetScores("f", "v")
		assert.False(t, ok)
	})
}

func TestMonitorStore_GetScores(t *testing.T) {
	t.Run("damaged scores count as absent", func(t *testing.T) {
		s := &MonitorStore{Dir: t.TempDir()}
		fileAt(t, s.scorePath("f", "v"))
		_, ok := s.GetScores("f", "v")
		assert.False(t, ok)
	})
}

func TestMonitorStore_DropScoresExcept(t *testing.T) {
	t.Run("only the scores of the kept sets survive", func(t *testing.T) {
		s := &MonitorStore{Dir: t.TempDir()}
		for _, f := range []string{"a", "b", "c"} {
			require.NoError(t, s.PutScores(f, "", gate.ClozeScores{Loss: []float64{1}}))
		}
		s.DropScoresExcept(map[string]bool{"b": true})
		var kept []string
		for _, f := range []string{"a", "b", "c"} {
			if _, ok := s.GetScores(f, ""); ok {
				kept = append(kept, f)
			}
		}
		assert.Equal(t, []string{"b"}, kept)
	})
}

func TestMonitorStore_GetAnchor(t *testing.T) {
	for name, content := range map[string]string{"damaged": "{", "without a version": `{"epoch":3}`} {
		t.Run("an anchor file "+name+" is no anchor", func(t *testing.T) {
			s := &MonitorStore{Dir: t.TempDir()}
			require.NoError(t, os.WriteFile(s.anchorPath(), []byte(content), 0o600))
			assert.Nil(t, s.GetAnchor())
		})
	}
}

func TestMonitorStore_ClearAnchor(t *testing.T) {
	t.Run("clearing twice is no error", func(t *testing.T) {
		s := &MonitorStore{Dir: t.TempDir()}
		require.NoError(t, s.SetAnchor(Anchor{Version: "v"}))
		require.NoError(t, s.ClearAnchor())
		assert.NoError(t, s.ClearAnchor())
		assert.Nil(t, s.GetAnchor())
	})
}
