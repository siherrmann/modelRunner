package worker

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

// tasks.go (W6, P5b): the FROZEN TASK SETS of the real-data monitors, next to the frozen cloze set of monitor_frozen.go. All of them are cut from what the
// user really did, are immutable (hash verified at every load, a new set only through an explicit Freeze) and are held out from training:
//
//	M1  tools      tasks from the outcome log whose tool call was VERIFIED (class ok): the candidate is asked the task again and solves it when it produces
//	               one of the calls that were verified for that task. Superiority term (task gain) and, by the call grammar, the schema guard (M5).
//	M6  overview   questions about the user's own project (the R2 question set, regenerated from the project: the truth lives in the harness, not here):
//	               solved when the answer contains every required string. Superiority term for the overview adapter.
//
// M2 (the user's accepted answers) is the golden log of monitor_golden.go, M3 groundedness monitor_groundedness.go, M4 the frozen cloze set. The gate
// (cycle.go) turns the per-item results of all of them into terms.

// TaskKind names a task set.
type TaskKind string

const (
	TaskTools    TaskKind = "tools"    // M1
	TaskOverview TaskKind = "overview" // M6
)

// TaskItem is one frozen task.
type TaskItem struct {
	ID      string   `json:"id"`                // TaskID(Task)
	Task    string   `json:"task"`              // the task as the user worded it
	Accept  []string `json:"accept"`            // tools: the verified calls (normalised), any one solves the task; overview: strings the answer must contain
	Sources []uint64 `json:"sources,omitempty"` // blocks the verified calls were based on (a set that contains a removed block is dropped by a rollback)
	Seq     uint64   `json:"seq,omitempty"`     // the outcome record the item was cut from
}

// TaskSet is a frozen set of tasks.
type TaskSet struct {
	ID        string     `json:"id"`
	Kind      TaskKind   `json:"kind"`
	Principal string     `json:"principal"`
	Epoch     uint64     `json:"epoch"` // records written at or before this epoch were eligible
	Created   int64      `json:"created"`
	Items     []TaskItem `json:"items"`
	Hash      string     `json:"hash"`
}

// ErrTaskSetFrozen is returned when a task set would be overwritten.
var ErrTaskSetFrozen = errors.New("monitor: frozen task set exists and is immutable")

func tasksHash(kind TaskKind, items []TaskItem) string {
	h := sha256.New()
	fmt.Fprintf(h, "%s\x02", kind)
	for _, it := range items {
		fmt.Fprintf(h, "%s\x00%s\x00%s\x01", it.ID, it.Task, strings.Join(it.Accept, "\x03"))
	}
	return hex.EncodeToString(h.Sum(nil)[:16])
}

func (s *TaskSet) seal() *TaskSet {
	s.Hash = tasksHash(s.Kind, s.Items)
	s.ID = fmt.Sprintf("%s-e%d-%s", s.Kind, s.Epoch, s.Hash[:8])
	return s
}

// BuildToolTasks freezes up to max tasks of the verified tool traces written at or before epoch: per task the distinct verified calls are the accepted
// answers. The choice is deterministic for a seed (hash order), so the same log gives the same set.
func BuildToolTasks(principal string, ts []Trace, epoch uint64, max int, seed int64) *TaskSet {
	if max <= 0 {
		max = 100
	}
	type agg struct {
		item TaskItem
		seen map[string]bool
	}
	by := map[string]*agg{}
	for _, t := range ts {
		if !t.Class.Success() || t.Bad || t.Task == "" || t.Call == "" || (epoch > 0 && t.Epoch > epoch) {
			continue
		}
		id := TaskID(t.Task)
		a := by[id]
		if a == nil {
			a = &agg{item: TaskItem{ID: id, Task: strings.TrimSpace(t.Task), Seq: t.Seq}, seen: map[string]bool{}}
			by[id] = a
		}
		c := models.NormalizeCall(t.Call)
		if !a.seen[c] {
			a.seen[c] = true
			a.item.Accept = append(a.item.Accept, c)
		}
		a.item.Sources = append(a.item.Sources, t.Refs...)
	}
	type keyed struct {
		key  string
		item TaskItem
	}
	var ks []keyed
	for id, a := range by {
		sort.Strings(a.item.Accept)
		a.item.Sources = dedupe(a.item.Sources)
		h := sha256.Sum256([]byte(fmt.Sprintf("%d:%s", seed, id)))
		ks = append(ks, keyed{hex.EncodeToString(h[:8]), a.item})
	}
	sort.Slice(ks, func(i, j int) bool { return ks[i].key < ks[j].key })
	if len(ks) > max {
		ks = ks[:max]
	}
	s := &TaskSet{Kind: TaskTools, Principal: principal, Epoch: epoch, Created: time.Now().UnixMilli()}
	for _, k := range ks {
		s.Items = append(s.Items, k.item)
	}
	return s.seal()
}

// NewOverviewTasks freezes overview questions (each item: the question and the strings a correct answer contains).
func NewOverviewTasks(principal string, epoch uint64, items []TaskItem) *TaskSet {
	s := &TaskSet{Kind: TaskOverview, Principal: principal, Epoch: epoch, Created: time.Now().UnixMilli()}
	for _, it := range items {
		if it.Task == "" || len(it.Accept) == 0 {
			continue
		}
		if it.ID == "" {
			it.ID = TaskID(it.Task)
		}
		s.Items = append(s.Items, it)
	}
	return s.seal()
}

func dedupe(x []uint64) []uint64 {
	seen := map[uint64]bool{}
	var out []uint64
	for _, v := range x {
		if !seen[v] {
			seen[v] = true
			out = append(out, v)
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i] < out[j] })
	return out
}

// TaskIDs is the set of task ids (they must be held out from training).
func (s *TaskSet) TaskIDs() map[string]bool {
	m := map[string]bool{}
	for _, it := range s.Items {
		m[it.ID] = true
	}
	return m
}

// ExtractCall takes the tool call out of a model answer: code fences and a shell prompt are stripped and the first non-empty line is the call.
func ExtractCall(answer string) string {
	s := strings.TrimSpace(answer)
	if strings.HasPrefix(s, "```") {
		s = strings.TrimPrefix(s, "```")
		if i := strings.IndexByte(s, '\n'); i >= 0 { // the first line of a fence is its language tag
			s = s[i+1:]
		}
	}
	for _, ln := range strings.Split(s, "\n") {
		ln = strings.TrimSpace(strings.Trim(strings.TrimSpace(ln), "`"))
		if ln != "" {
			return models.NormalizeCall(ln)
		}
	}
	return ""
}

// Solved judges an answer to the item: a tool task is solved by one of the verified calls; an overview task by an answer that contains every required
// string (case and white space ignored).
func (s *TaskSet) Solved(it TaskItem, answer string) bool {
	switch s.Kind {
	case TaskTools:
		c := ExtractCall(answer)
		for _, a := range it.Accept {
			if c == a {
				return true
			}
		}
		return false
	case TaskOverview:
		got := strings.Join(strings.Fields(strings.ToLower(answer)), " ")
		for _, a := range it.Accept {
			if !strings.Contains(got, strings.Join(strings.Fields(strings.ToLower(a)), " ")) {
				return false
			}
		}
		return len(it.Accept) > 0
	}
	return false
}

func tasksDir(dir string) string { return filepath.Join(dir, "tasks") }

// Save writes the set under dir/tasks/<id>.json (atomic, read-only); an existing id fails with ErrTaskSetFrozen.
func (s *TaskSet) Save(dir string) error {
	if len(s.Items) == 0 {
		return fmt.Errorf("monitor: frozen task set has no items")
	}
	if err := os.MkdirAll(tasksDir(dir), 0o750); err != nil {
		return err
	}
	p := filepath.Join(tasksDir(dir), s.ID+".json")
	if _, err := os.Stat(p); err == nil {
		return ErrTaskSetFrozen
	}
	b, err := json.Marshal(s)
	if err != nil {
		return err
	}
	tmp := p + ".tmp"
	if err := os.WriteFile(tmp, b, 0o400); err != nil {
		return err
	}
	return os.Rename(tmp, p)
}

// LoadTaskSet reads a task set and verifies its hash (a modified set is refused).
func LoadTaskSet(dir, id string) (*TaskSet, error) {
	b, err := os.ReadFile(filepath.Join(tasksDir(dir), id+".json")) // #nosec G304 -- a file of the memory directory the caller opened
	if err != nil {
		return nil, err
	}
	var s TaskSet
	if err := json.Unmarshal(b, &s); err != nil {
		return nil, err
	}
	if tasksHash(s.Kind, s.Items) != s.Hash {
		return nil, fmt.Errorf("monitor: task set %s was modified (hash mismatch)", id)
	}
	return &s, nil
}

// TaskSetIDs lists the saved sets of a kind, oldest first.
func TaskSetIDs(dir string, kind TaskKind) []string {
	ents, _ := os.ReadDir(tasksDir(dir))
	type e struct {
		id string
		t  time.Time
	}
	var es []e
	for _, d := range ents {
		if n, ok := strings.CutSuffix(d.Name(), ".json"); ok && strings.HasPrefix(n, string(kind)+"-") {
			info, _ := d.Info()
			t := time.Time{}
			if info != nil {
				t = info.ModTime()
			}
			es = append(es, e{n, t})
		}
	}
	sort.Slice(es, func(i, j int) bool { return es[i].t.Before(es[j].t) || es[i].t.Equal(es[j].t) && es[i].id < es[j].id })
	out := make([]string, len(es))
	for i, x := range es {
		out[i] = x.id
	}
	return out
}

// LatestTaskSet loads the newest saved set of a kind (nil, nil when there is none).
func LatestTaskSet(dir string, kind TaskKind) (*TaskSet, error) {
	ids := TaskSetIDs(dir, kind)
	if len(ids) == 0 {
		return nil, nil
	}
	return LoadTaskSet(dir, ids[len(ids)-1])
}

func removeTaskSet(dir, id string) error {
	p := filepath.Join(tasksDir(dir), id+".json")
	_ = os.Chmod(p, 0o600)
	if err := os.Remove(p); err != nil && !os.IsNotExist(err) {
		return err
	}
	return nil
}

// DropTaskSetsAfter removes the task sets cut from epochs after epoch (rollback). It returns the removed ids.
func DropTaskSetsAfter(dir string, epoch uint64) ([]string, error) {
	var gone []string
	for _, kind := range []TaskKind{TaskTools, TaskOverview} {
		for _, id := range TaskSetIDs(dir, kind) {
			s, err := LoadTaskSet(dir, id)
			if err != nil {
				return gone, err
			}
			if s.Epoch > epoch {
				if err := removeTaskSet(dir, id); err != nil {
					return gone, err
				}
				gone = append(gone, id)
			}
		}
	}
	return gone, nil
}

// DropTaskSetsWith removes the task sets that contain an item based on a removed block (rollback by contributor or time).
func DropTaskSetsWith(dir string, removed map[models.Ref]bool) ([]string, error) {
	var gone []string
	for _, kind := range []TaskKind{TaskTools, TaskOverview} {
		for _, id := range TaskSetIDs(dir, kind) {
			s, err := LoadTaskSet(dir, id)
			if err != nil {
				continue
			}
			hit := false
			for _, it := range s.Items {
				for _, r := range it.Sources {
					if removed[models.Ref(r)] {
						hit = true
					}
				}
			}
			if hit {
				if err := removeTaskSet(dir, id); err != nil {
					return gone, err
				}
				gone = append(gone, id)
			}
		}
	}
	return gone, nil
}
