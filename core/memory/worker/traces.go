package worker

import (
	"bufio"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// traces.go (W6, P5b): the tool traces of a principal, taken from its outcome log, and the rejection-sampling selection of the ones that may be trained on.
//
// A TracePool is an incremental copy of the TOOL and JUDGE records of the log, kept in the principal's monitor directory (traces.jsonl + traces.json). A
// refresh reads only the records after the training watermark (store.WatermarkTraining), so the cost per cycle is O(new records) -- never a rescan of the
// log. When a rollback rewrote the log (new generation) the pool is rebuilt from the surviving log. A judgement ("/good", "/bad") is a line of its own and
// is applied when the pool is read; it refers to a record by Seq (0 = the newest earlier record of the log).

// Trace is one tool outcome with the user's verdicts applied.
type Trace struct {
	Seq    uint64              `json:"seq"`
	T      int64               `json:"t"`
	Epoch  uint64              `json:"epoch,omitempty"`
	Member uint32              `json:"member,omitempty"`
	Task   string              `json:"task"`
	Call   string              `json:"call"`
	Class  models.OutcomeClass `json:"class"`
	Refs   []uint64            `json:"refs,omitempty"`
	Good   bool                `json:"good,omitempty"` // judged good by the user
	Bad    bool                `json:"bad,omitempty"`  // judged bad by the user
}

// TaskID is the stable id of a task (its normalised wording).
func TaskID(task string) string {
	return Hash16(strings.Join(strings.Fields(strings.ToLower(task)), " "))
}

type poolLine struct {
	Trace *Trace `json:"trace,omitempty"`
	Judge int8   `json:"judge,omitempty"`
	Of    uint64 `json:"of,omitempty"`
}

type poolState struct {
	LastSeq uint64 `json:"lastSeq"` // the newest record of the log that the pool has seen (the target of a judgement with Of 0)
}

// TracePool is the incremental trace copy of one principal.
type TracePool struct {
	Dir string // the principal's monitor directory
	Log *store.OutcomeLog
}

func (p *TracePool) path() string  { return filepath.Join(p.Dir, "traces.jsonl") }
func (p *TracePool) spath() string { return filepath.Join(p.Dir, "traces.json") }

func (p *TracePool) state() poolState {
	var s poolState
	if b, err := os.ReadFile(p.spath()); err == nil {
		_ = json.Unmarshal(b, &s)
	}
	return s
}

// Refresh reads the records after the training watermark into the pool and advances the watermark. It returns how many tool traces were added and whether
// the pool had to be rebuilt (the log was rewritten by a rollback).
func (p *TracePool) Refresh() (added int, rebuilt bool, err error) {
	if err = os.MkdirAll(p.Dir, 0o750); err != nil {
		return
	}
	mark := p.Log.Watermark(store.WatermarkTraining)
	st := p.state()
	if mark != (store.OutcomeMark{}) && mark.Gen != p.Log.Generation() { // the log was rewritten: what the pool holds describes records that may be gone
		st = poolState{}
		_ = os.Remove(p.path())
		rebuilt = true
	}
	var lines []poolLine
	next, _, err := p.Log.Scan(mark, func(r models.Outcome) bool {
		switch r.Kind {
		case models.OutcomeTool:
			lines = append(lines, poolLine{Trace: &Trace{Seq: r.Seq, T: r.T, Epoch: r.Epoch, Member: r.Member, Task: r.Task, Call: r.Call, Class: r.Class, Refs: r.Refs}})
			added++
		case models.OutcomeJudge:
			of := r.Of
			if of == 0 {
				of = st.LastSeq
			}
			lines = append(lines, poolLine{Judge: r.Judge, Of: of})
		}
		st.LastSeq = r.Seq
		return true
	})
	if err != nil {
		return
	}
	if len(lines) > 0 {
		f, ferr := os.OpenFile(p.path(), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600)
		if ferr != nil {
			return added, rebuilt, ferr
		}
		w := bufio.NewWriter(f)
		for _, l := range lines {
			b, _ := json.Marshal(l)
			_, _ = w.Write(append(b, '\n')) // Flush returns the first error
		}
		if err = errors.Join(w.Flush(), f.Close()); err != nil {
			return
		}
	}
	b, _ := json.Marshal(st)
	if err = os.WriteFile(p.spath(), b, 0o600); err != nil {
		return
	}
	err = p.Log.SetWatermark(store.WatermarkTraining, next)
	return
}

// Traces returns the pool with the judgements applied, oldest first.
func (p *TracePool) Traces() ([]Trace, error) {
	f, err := os.Open(p.path())
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	defer f.Close()
	var out []Trace
	idx := map[uint64]int{}
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<24)
	for sc.Scan() {
		var l poolLine
		if json.Unmarshal(sc.Bytes(), &l) != nil {
			continue
		}
		switch {
		case l.Trace != nil:
			idx[l.Trace.Seq] = len(out)
			out = append(out, *l.Trace)
		case l.Judge != 0:
			if i, ok := idx[l.Of]; ok {
				if l.Judge > 0 {
					out[i].Good, out[i].Bad = true, false
				} else {
					out[i].Bad, out[i].Good = true, false
				}
			}
		}
	}
	return out, sc.Err()
}

// SelectOpts controls the rejection sampling.
type SelectOpts struct {
	Exclude    map[string]bool // task ids that must not be trained on (the frozen task sets are held out)
	MaxTraces  int             // newest first (0 = 400)
	PerTask    int             // distinct verified calls kept per task (0 = 3)
	Contribute func(member uint32) bool
}

// SelectTraces is rejection sampling: only VERIFIED successes (class ok) that the user did not judge bad are kept, one line per distinct (task, call), the
// user's /good first, then the newest; tasks of the excluded set and records of contributors who may not be trained on are dropped. Hard failures are
// never examples of what to do.
func SelectTraces(ts []Trace, o SelectOpts) []Trace {
	if o.MaxTraces <= 0 {
		o.MaxTraces = 400
	}
	if o.PerTask <= 0 {
		o.PerTask = 3
	}
	var ok []Trace
	for _, t := range ts {
		if !t.Class.Success() || t.Bad || t.Task == "" || t.Call == "" || o.Exclude[TaskID(t.Task)] {
			continue
		}
		if o.Contribute != nil && !o.Contribute(t.Member) {
			continue
		}
		ok = append(ok, t)
	}
	sort.SliceStable(ok, func(i, j int) bool {
		if ok[i].Good != ok[j].Good {
			return ok[i].Good
		}
		return ok[i].Seq > ok[j].Seq
	})
	seen := map[string]bool{}
	perTask := map[string]int{}
	var out []Trace
	for _, t := range ok {
		key := TaskID(t.Task) + "\x00" + t.Call
		tid := TaskID(t.Task)
		if seen[key] || perTask[tid] >= o.PerTask {
			continue
		}
		seen[key] = true
		perTask[tid]++
		out = append(out, t)
		if len(out) >= o.MaxTraces {
			break
		}
	}
	sort.SliceStable(out, func(i, j int) bool { return out[i].Seq < out[j].Seq })
	return out
}
