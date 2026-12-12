package store

import (
	"os"
	"sync"
	"sync/atomic"

	"github.com/siherrmann/gpuer/core/graph/affinity"
	"github.com/siherrmann/gpuer/core/vec"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

// memory_index.go (W2.5, W3.5): the per-principal memory state that lived in core/memory/brain until W2.5. One Memory = one principal (the global scope, a person, a
// group) = ONE pair Scope + index, plus the side files of that principal (titles/summaries: memory_sidefiles.go, the outcome log: outcomes.go, learning from it: learn.go, the endless stream:
// memory_stream.go). The emergent structure it owns is the Structure (structure.go).

// index is the structure index of one principal: a blockIndex (emergent memory over the principal's blocks) behind its own mutex. It was the
// brain's structSide / groupSide. Since W2.6 it is reachable only through the three access types of memory_access.go (Writer, Snapshot,
// Maintenance); nothing outside the package sees it.
type index struct {
	mu  sync.Mutex
	bi  *blockIndex
	st  *structState // the persistence of this index (struct.go); nil for a RAM-only index
	rec recorder
	// maint counts the Maintenance writes (Learn, AddSummary, RunSummaries) since the index exists; a Snapshot remembers the value it was
	// taken at (design R4: a snapshot must not be held across Maintenance writes of the same memory).
	maint atomic.Uint64
	// comb is the channel combiner learned from use (learn.go); nil until the first learning step or a restored affinity.bin.
	comb *affinity.Combiner
}

// recorder remembers what the index changed since its last persisted delta (struct_mem.go takeDelta).
type recorder struct {
	feeds     []feedRec
	vocabFrom int
	unitsFrom int
	last      structCounters
	purges    []purgeRec
}

// lockW takes the locks of a structure WRITE: the content store's writer lock first, then the index lock (the order every writer uses; readers take the
// index lock only). The seal runs under the writer lock and may read the index state freely.
func (x *index) lockW() {
	if x.st != nil {
		x.st.cs.wmu.Lock()
	}
	x.mu.Lock()
}

func (x *index) unlockW() {
	x.mu.Unlock()
	if x.st != nil {
		x.st.cs.wmu.Unlock()
	}
}

// newIndex creates an empty structure index (hash embedder of dimension dim; the scan policy of the manager configuration).
func newIndex(cfg *Config, dim int) *index {
	sc := DefaultStructConfig()
	if cfg != nil {
		if cfg.ScanAll > 0 {
			sc.ScanAll = cfg.ScanAll
		}
		if cfg.QueryPages > 0 {
			sc.QueryPages = cfg.QueryPages
		}
		if cfg.LinkPages > 0 {
			sc.LinkPages = cfg.LinkPages
		}
	}
	return &index{bi: newBlockIndex(NewStructure(vec.NewHashEmbedder(dim), sc))}
}

// NewRAMMemory is a Memory without Scope and files: an in-RAM structure index over the given Structure (evaluation tools and tests that feed text
// blocks directly). Writer, Snapshot and Maintenance work as for a stored principal; the Scope reads of a Snapshot are empty.
func NewRAMMemory(m *Structure) *Memory {
	return &Memory{Kind: models.User, idx: &index{bi: newBlockIndex(m)}}
}

// Memory is the state of one principal above its Scope: the structure index (behind Writer/Snapshot/Maintenance) and (below) the side files.
type Memory struct {
	PID   string      // "" = the global scope
	Kind  models.Kind // Global, User (a person's personal principal) or Group
	Scope *Scope
	idx   *index // the structure index; nil = structure off (reach it through Writer / Snapshot / Maintenance, memory_access.go)
	Dir   string // directory of the side files (global: the root, with the "global-" file prefix)
	// Stream is the endless conversation stream of a person (nil for the global scope and groups).
	Stream *Stream

	ms     *Memories  // the set this memory belongs to (nil for NewRAMMemory)
	wlease sync.Mutex // the Writer lease (memory_access.go)
	cards  cardState  // the source cards of the principal (cards.go)
}

// Owns reports whether a retrieval result belongs to this principal.
func (pm *Memory) Owns(r models.Result) bool { return pm.owns(r) }

// owns reports whether a retrieval result belongs to this principal.
func (pm *Memory) owns(r models.Result) bool {
	if r.Kind != pm.Kind {
		return false
	}
	return pm.Kind != models.Group || r.Principal == pm.PID
}

// Memories is the set of Memory objects of one Manager: the global one, one per person and one per group, each created once per
// process.
type Memories struct {
	mgr  *Manager
	root string
	// Text renders block tokens as the text fed to the structure index (the brain's tokenizer decode; "" on error).
	Text   func([]int32) string
	Titles *TitleBook // document titles of the global and group blocks

	mu      sync.Mutex
	global  *Memory
	persons map[string]*Memory
	groups  map[string]*Memory
}

// NewMemories creates the set for a manager rooted at root.
func NewMemories(mgr *Manager, root string, text func([]int32) string) *Memories {
	return &Memories{mgr: mgr, root: root, Text: text, Titles: newTitleBook(), persons: map[string]*Memory{}, groups: map[string]*Memory{}}
}

// Global is the memory of the global scope.
func (ms *Memories) Global() *Memory {
	ms.mu.Lock()
	defer ms.mu.Unlock()
	if ms.global == nil {
		ms.global = &Memory{Kind: models.Global, Scope: ms.mgr.Global(), Dir: ms.root, ms: ms}
	}
	return ms.global
}

// Person is the memory of a user's personal principal (the Scope is attached at activation).
func (ms *Memories) Person(user string) *Memory {
	ms.mu.Lock()
	defer ms.mu.Unlock()
	pm, ok := ms.persons[user]
	if !ok {
		pm = &Memory{PID: PersonID(user), Kind: models.User, Dir: UserStateDir(ms.root, user), Stream: &Stream{}, ms: ms}
		_ = os.MkdirAll(pm.Dir, 0o755) // the side files (summaries, titles) and the outcome log live here
		ms.persons[user] = pm
	}
	return pm
}

// CachedGroup is the memory of a group principal built earlier by the caller (nil if none).
func (ms *Memories) CachedGroup(pid string) *Memory {
	ms.mu.Lock()
	defer ms.mu.Unlock()
	return ms.groups[pid]
}

// PutGroup registers a group memory built by the caller.
func (ms *Memories) PutGroup(pm *Memory) {
	ms.mu.Lock()
	ms.groups[pm.PID] = pm
	ms.mu.Unlock()
}

// DropGroup forgets the cached memory of a principal's structure (after a rollback or deletion it is rebuilt from the store).
func (ms *Memories) DropGroup(pid string) {
	ms.mu.Lock()
	delete(ms.groups, pid)
	ms.mu.Unlock()
}

// DropPerson forgets the structure index of a person (rebuilt from the lexicon at the next activation).
func (ms *Memories) DropPerson(user string) {
	ms.mu.Lock()
	if pm, ok := ms.persons[user]; ok {
		pm.idx = nil
	}
	ms.mu.Unlock()
}

// memoryOf returns the cached Memory that owns the scope (nil if none is loaded).
func (ms *Memories) memoryOf(sc *Scope) *Memory {
	ms.mu.Lock()
	defer ms.mu.Unlock()
	if ms.global != nil && ms.global.Scope == sc {
		return ms.global
	}
	for _, pm := range ms.persons {
		if pm.Scope == sc {
			return pm
		}
	}
	for _, pm := range ms.groups {
		if pm.Scope == sc {
			return pm
		}
	}
	return nil
}

// refeed gives the live blocks whose units a revert purged to the structure again (they get fresh units). A scope without a loaded Memory is skipped: its
// next attach feeds whatever the structure does not hold.
func (ms *Memories) refeed(refs map[*Scope][]models.Ref) error {
	for sc, rs := range refs {
		pm := ms.memoryOf(sc)
		if pm == nil || pm.idx == nil || len(rs) == 0 {
			continue
		}
		var rerr error
		if err := pm.feed(ms, 0, len(rs), func(i int) (models.Ref, []int32) {
			b, err := sc.ReadBlock(rs[i])
			if err != nil {
				rerr = err
				return rs[i], nil
			}
			return rs[i], b.Tokens
		}); err != nil {
			return err
		}
		if rerr != nil {
			return rerr
		}
	}
	return nil
}
