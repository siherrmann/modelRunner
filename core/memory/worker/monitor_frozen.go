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
)

// frozen.go: the FROZEN REFERENCE SET of the cloze monitor. A snapshot (by write epoch) of real units of a principal's content, cut into
// (prefix, masked continuation) items. It is immutable once frozen: the file carries a hash of its items that is verified at every
// load, saving over an existing id fails, and a new snapshot only comes into being through an explicit Freeze call (a new id). The units
// of a reference set are held out from training, so the cloze score measures what the adapter does to real text it has not been
// trained on (an adapter that learned the principal's domain predicts it better; one that drifted or forgot predicts it worse).

// PrincipalUnit is one real unit of a principal's content as the engine hands it over.
type PrincipalUnit struct {
	Ref    uint64 // scope.Ref of the block
	Epoch  uint64 // write epoch at which the unit was written
	Member uint32 // compact id of the writer
	Text   string // decoded text of the unit
	Train  bool   // the writer's contributions may be used for training (member flag)
}

// ClozeItem is one masked real unit: the model reads Prefix and must reproduce Target.
type ClozeItem struct {
	Unit   uint64 `json:"unit"`
	Prefix string `json:"prefix"`
	Target string `json:"target"`
}

// FrozenSet is a frozen reference set.
type FrozenSet struct {
	ID        string      `json:"id"`
	Principal string      `json:"principal"`
	Epoch     uint64      `json:"epoch"` // units written at or before this epoch were eligible
	Created   int64       `json:"created"`
	Seed      int64       `json:"seed"`
	Items     []ClozeItem `json:"items"`
	Hash      string      `json:"hash"`
}

// ErrFrozen is returned when a frozen set would be overwritten.
var ErrFrozen = errors.New("monitor: frozen reference set exists and is immutable")

func itemsHash(items []ClozeItem) string {
	h := sha256.New()
	for _, it := range items {
		fmt.Fprintf(h, "%d\x00%s\x00%s\x01", it.Unit, it.Prefix, it.Target)
	}
	return hex.EncodeToString(h.Sum(nil)[:16])
}

// ClozeConfig controls how units become items.
type ClozeConfig struct {
	MaxItems    int // items in the set (default 96)
	MinWords    int // units with fewer words are skipped (default 24)
	TargetWords int // words masked at the end of a unit (default 14; at most half of the unit)
	Seed        int64
}

func (c *ClozeConfig) fill() {
	if c.MaxItems <= 0 {
		c.MaxItems = 96
	}
	if c.MinWords <= 0 {
		c.MinWords = 24
	}
	if c.TargetWords <= 0 {
		c.TargetWords = 14
	}
}

// UserAuthored returns the spans of a stored exchange text that the USER wrote ("User: ...\nAssistant: ..." stream rendering): the
// assistant's own words are model output and make a poor reference for judging a model. Text without role markers (documents) is one
// span.
func UserAuthored(text string) []string {
	if !strings.Contains(text, "User: ") && !strings.Contains(text, "Assistant: ") {
		return []string{text}
	}
	var out []string
	rest := text
	for {
		i := strings.Index(rest, "User: ")
		if i < 0 {
			break
		}
		rest = rest[i+len("User: "):]
		j := strings.Index(rest, "\nAssistant: ")
		if j < 0 {
			out = append(out, rest)
			break
		}
		out = append(out, rest[:j])
		rest = rest[j+len("\nAssistant: "):]
	}
	return out
}

// BuildFrozen cuts a deterministic sample of items from the units written at or before epoch (by members whose contributions may be
// used: Train) and freezes them under a content-derived id. It does not write anything; call Save.
func BuildFrozen(principal string, units []PrincipalUnit, epoch uint64, cfg ClozeConfig) *FrozenSet {
	cfg.fill()
	type cand struct {
		key  string
		item ClozeItem
	}
	var cs []cand
	for _, u := range units {
		if u.Epoch > epoch || !u.Train {
			continue
		}
		for si, span := range UserAuthored(u.Text) {
			words := strings.Fields(span)
			if len(words) < cfg.MinWords {
				continue
			}
			k := min(cfg.TargetWords, len(words)/2)
			cut := len(words) - k
			prefix := strings.Join(words[:cut], " ")
			target := " " + strings.Join(words[cut:], " ")
			h := sha256.Sum256([]byte(fmt.Sprintf("%d:%d:%d:%s", cfg.Seed, u.Ref, si, prefix)))
			cs = append(cs, cand{hex.EncodeToString(h[:8]), ClozeItem{Unit: u.Ref, Prefix: prefix, Target: target}})
		}
	}
	sort.Slice(cs, func(i, j int) bool { return cs[i].key < cs[j].key })
	if len(cs) > cfg.MaxItems {
		cs = cs[:cfg.MaxItems]
	}
	fs := &FrozenSet{Principal: principal, Epoch: epoch, Created: time.Now().UnixMilli(), Seed: cfg.Seed}
	for _, c := range cs {
		fs.Items = append(fs.Items, c.item)
	}
	fs.Hash = itemsHash(fs.Items)
	fs.ID = fmt.Sprintf("e%d-%s", epoch, fs.Hash[:8])
	return fs
}

// UnitSet is the set of unit refs of the frozen set (they must be held out from training).
func (f *FrozenSet) UnitSet() map[uint64]bool {
	m := map[uint64]bool{}
	for _, it := range f.Items {
		m[it.Unit] = true
	}
	return m
}

func frozenDir(dir string) string { return filepath.Join(dir, "frozen") }

// Save writes the set under dir/frozen/<id>.json. It fails with ErrFrozen if the id exists (immutability); the file is written
// atomically and made read-only.
func (f *FrozenSet) Save(dir string) error {
	if len(f.Items) == 0 {
		return fmt.Errorf("monitor: frozen set has no items")
	}
	if err := os.MkdirAll(frozenDir(dir), 0o750); err != nil {
		return err
	}
	p := filepath.Join(frozenDir(dir), f.ID+".json")
	if _, err := os.Stat(p); err == nil {
		return ErrFrozen
	}
	b, err := json.Marshal(f)
	if err != nil {
		return err
	}
	tmp := p + ".tmp"
	if err := os.WriteFile(tmp, b, 0o400); err != nil {
		return err
	}
	return os.Rename(tmp, p)
}

// LoadFrozen reads a frozen set and verifies its hash (a modified set is refused).
func LoadFrozen(dir, id string) (*FrozenSet, error) {
	b, err := os.ReadFile(filepath.Join(frozenDir(dir), id+".json")) // #nosec G304 -- a file of the memory directory the caller opened
	if err != nil {
		return nil, err
	}
	var f FrozenSet
	if err := json.Unmarshal(b, &f); err != nil {
		return nil, err
	}
	if itemsHash(f.Items) != f.Hash {
		return nil, fmt.Errorf("monitor: frozen set %s was modified (hash mismatch)", id)
	}
	return &f, nil
}

// FrozenIDs lists the saved sets, oldest first.
func FrozenIDs(dir string) []string {
	ents, _ := os.ReadDir(frozenDir(dir))
	type e struct {
		id string
		t  time.Time
	}
	var es []e
	for _, d := range ents {
		if n, ok := strings.CutSuffix(d.Name(), ".json"); ok {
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

// LatestFrozen loads the newest saved set (nil, nil when there is none).
func LatestFrozen(dir string) (*FrozenSet, error) {
	ids := FrozenIDs(dir)
	if len(ids) == 0 {
		return nil, nil
	}
	return LoadFrozen(dir, ids[len(ids)-1])
}

// DropFrozenAfter removes frozen sets built from epochs after epoch (rollback: a reference set containing units that no longer exist
// must not outlive them). It returns the removed ids.
func DropFrozenAfter(dir string, epoch uint64) ([]string, error) {
	var gone []string
	for _, id := range FrozenIDs(dir) {
		f, err := LoadFrozen(dir, id)
		if err != nil {
			return gone, err
		}
		if f.Epoch > epoch {
			p := filepath.Join(frozenDir(dir), id+".json")
			_ = os.Chmod(p, 0o600)
			if err := os.Remove(p); err != nil {
				return gone, err
			}
			gone = append(gone, id)
		}
	}
	return gone, nil
}

// DropFrozenWith removes one frozen set (rollback: it contains a unit that was removed).
func DropFrozenWith(dir, id string) (bool, error) {
	p := filepath.Join(frozenDir(dir), id+".json")
	_ = os.Chmod(p, 0o600)
	err := os.Remove(p)
	if os.IsNotExist(err) {
		return false, nil
	}
	return err == nil, err
}
