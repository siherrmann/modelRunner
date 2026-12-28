package worker

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/siherrmann/gpuer/core/learn/gate"
)

// store.go: the monitor store of one principal (a directory inside the principal's state directory): the metric time series, the
// per-item score cache of adapter versions on frozen sets (so an anchor is scored once, not at every gate run) and the anchor.

// MetricRecord is one monitor run (a line of metrics.jsonl).
type MetricRecord struct {
	T       int64              `json:"t"`
	Version string             `json:"version"` // adapter checkpoint id the stack was measured with ("" = no principal adapter)
	Epoch   uint64             `json:"epoch"`   // write epoch of the principal's store at measurement time
	Frozen  string             `json:"frozen,omitempty"`
	Kind    string             `json:"kind"` // "monitor" | "gate"
	Metrics map[string]float64 `json:"metrics"`
	Note    string             `json:"note,omitempty"`
}

// MonitorStore is dir/ of a principal's monitor data.
type MonitorStore struct{ Dir string }

// OpenMonitorStore opens (creating) the store.
func OpenMonitorStore(dir string) (*MonitorStore, error) {
	if err := os.MkdirAll(dir, 0o750); err != nil {
		return nil, err
	}
	return &MonitorStore{Dir: dir}, nil
}

func (s *MonitorStore) metricsPath() string { return filepath.Join(s.Dir, "metrics.jsonl") }

// Append adds a record.
func (s *MonitorStore) Append(r MetricRecord) error {
	if r.T == 0 {
		r.T = time.Now().UnixMilli()
	}
	b, err := json.Marshal(r)
	if err != nil {
		return err
	}
	f, err := os.OpenFile(s.metricsPath(), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600)
	if err != nil {
		return err
	}
	defer f.Close()
	_, err = f.Write(append(b, '\n'))
	return err
}

// Records returns the series, oldest first.
func (s *MonitorStore) Records() ([]MetricRecord, error) {
	f, err := os.Open(s.metricsPath())
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	defer f.Close()
	var out []MetricRecord
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<24)
	for sc.Scan() {
		var r MetricRecord
		if json.Unmarshal(sc.Bytes(), &r) == nil {
			out = append(out, r)
		}
	}
	return out, sc.Err()
}

// DropRecordsAfter removes records measured beyond a write epoch (rollback).
func (s *MonitorStore) DropRecordsAfter(epoch uint64) (int, error) {
	rs, err := s.Records()
	if err != nil {
		return 0, err
	}
	var sb strings.Builder
	n := 0
	for _, r := range rs {
		if r.Epoch > epoch {
			n++
			continue
		}
		b, _ := json.Marshal(r)
		sb.Write(b)
		sb.WriteByte('\n')
	}
	if n == 0 {
		return 0, nil
	}
	tmp := s.metricsPath() + ".tmp"
	if err := os.WriteFile(tmp, []byte(sb.String()), 0o600); err != nil {
		return 0, err
	}
	return n, os.Rename(tmp, s.metricsPath())
}

func (s *MonitorStore) scorePath(frozen, version string) string {
	if version == "" {
		version = "base"
	}
	return filepath.Join(s.Dir, "scores", frozen, strings.NewReplacer(":", "_", "/", "_").Replace(version)+".json")
}

// PutScores caches the scores of a version on a frozen set (version "" = no principal adapter / the base stack).
func (s *MonitorStore) PutScores(frozen, version string, c gate.ClozeScores) error {
	p := s.scorePath(frozen, version)
	if err := os.MkdirAll(filepath.Dir(p), 0o750); err != nil {
		return err
	}
	b, _ := json.Marshal(c)
	tmp := p + ".tmp"
	if err := os.WriteFile(tmp, b, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, p)
}

// GetScores reads cached scores (ok=false when absent).
func (s *MonitorStore) GetScores(frozen, version string) (gate.ClozeScores, bool) {
	b, err := os.ReadFile(s.scorePath(frozen, version))
	if err != nil {
		return gate.ClozeScores{}, false
	}
	var c gate.ClozeScores
	return c, json.Unmarshal(b, &c) == nil
}

// DropScoresExcept removes cached scores of frozen sets other than the given ones.
func (s *MonitorStore) DropScoresExcept(keep map[string]bool) {
	ents, _ := os.ReadDir(filepath.Join(s.Dir, "scores"))
	for _, e := range ents {
		if !keep[e.Name()] {
			_ = os.RemoveAll(filepath.Join(s.Dir, "scores", e.Name()))
		}
	}
}

// Anchor is the first approved version of a principal's adapter: cumulative drift is measured against it.
type Anchor struct {
	Version string `json:"version"`
	Epoch   uint64 `json:"epoch"`
	T       int64  `json:"t"`
	Frozen  string `json:"frozen,omitempty"`
}

func (s *MonitorStore) anchorPath() string { return filepath.Join(s.Dir, "anchor.json") }

// GetAnchor returns the anchor (nil when none was approved yet).
func (s *MonitorStore) GetAnchor() *Anchor {
	b, err := os.ReadFile(s.anchorPath())
	if err != nil {
		return nil
	}
	var a Anchor
	if json.Unmarshal(b, &a) != nil || a.Version == "" {
		return nil
	}
	return &a
}

// SetAnchor records the first approved version. It refuses to replace an existing anchor (the anchor is the FIRST approved version;
// only ClearAnchor, used when the principal's whole adapter history is invalidated by a rollback, removes it).
func (s *MonitorStore) SetAnchor(a Anchor) error {
	if s.GetAnchor() != nil {
		return fmt.Errorf("monitor: anchor already set")
	}
	a.T = time.Now().UnixMilli()
	b, _ := json.Marshal(a)
	return os.WriteFile(s.anchorPath(), b, 0o600)
}

// ClearAnchor forgets the anchor.
func (s *MonitorStore) ClearAnchor() error {
	err := os.Remove(s.anchorPath())
	if os.IsNotExist(err) {
		return nil
	}
	return err
}
