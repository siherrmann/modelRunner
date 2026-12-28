package store

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"

	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// memory_sidefiles.go (W2.5 b): the three side files of a principal that the brain wrote next to its data -- titles (the document a block
// belongs to, plus the structure line it sits under), summaries (the units Idle wrote) and learned (the feedback events that shaped the structure
// edges). Names and formats are unchanged: JSON lines in the principal's side directory, with the prefix "global-" for the global scope
// (`global-titles.jsonl`, `global-summaries.jsonl`, `global-learned.jsonl`).

// File is the path of a side file of the principal (name without the global prefix: "titles.jsonl", "summaries.jsonl", "learned.jsonl", "usage.jsonl").
func (pm *Memory) File(name string) string {
	if pm.Kind == models.Global {
		name = "global-" + name
	}
	return filepath.Join(pm.Dir, name)
}

// ---- titles ----

type titleRec struct {
	Ref   uint64 `json:"r"`
	Title string `json:"t"`
	Ctx   string `json:"c,omitempty"`
}

// TitleBook maps blocks of the global scope and of the groups to the title of their document and the structure line they sit under. It is
// shared by all Memory objects of a Memories set (refs are unique across scopes).
//
// W3.5: the book is an index over the titles files, not a copy of them. Per titles file it keeps the sorted refs and the byte offset of their line (12-16 bytes
// per block instead of two Go maps of strings, ~130 bytes per block); Title/Of read the one line they need (a title is looked up for the few blocks a
// question retrieves). A file that was rewritten behind the book's back (a revert filters it) is detected by the ref in the line read and re-indexed.
type TitleBook struct {
	mu    sync.Mutex
	files map[string]*titleFile
}

// titleFile is the index of one titles file: runs of consecutive refs whose lines follow each other in the file (a document's blocks are written together),
// so a document costs one 24-byte run instead of an index entry per block.
type titleFile struct {
	path   string
	runs   []titleRun // ascending by ref
	endOff int64      // byte offset behind the last line (where the next appended line starts)
}

// titleRun says: the lines of the refs ref, ref+1, ... ref+n-1 are the n lines that start at byte offset off.
type titleRun struct {
	ref uint64
	n   uint32
	off int64
}

// maxTitleRun bounds the lines a lookup has to skip inside a run.
const maxTitleRun = 64

func newTitleBook() *TitleBook { return &TitleBook{files: map[string]*titleFile{}} }

// find returns the index of the run holding ref and the position of its line inside the run.
func (f *titleFile) find(ref uint64) (run, k int, ok bool) {
	i := sort.Search(len(f.runs), func(i int) bool { return f.runs[i].ref > ref }) - 1
	if i < 0 || ref >= f.runs[i].ref+uint64(f.runs[i].n) {
		return 0, 0, false
	}
	return i, intconv.To[int](ref - f.runs[i].ref), true
}

// scan builds the index of the file (one sequential read; only the ref of every line is parsed).
func (f *titleFile) scan() {
	f.runs, f.endOff = nil, 0
	fh, err := os.Open(f.path)
	if err != nil {
		return
	}
	defer fh.Close()
	r := bufio.NewReaderSize(fh, 1<<20)
	var off int64
	type line struct {
		ref uint64
		off int64
	}
	var loose []line // lines that did not fit the run before them (out of order)
	sorted := true
	var prevEnd int64 = -1
	for {
		b, err := r.ReadBytes('\n')
		if len(b) > 0 {
			if ref, ok := lineRef(b); ok {
				n := len(f.runs)
				switch {
				case n > 0 && f.runs[n-1].ref+uint64(f.runs[n-1].n) == ref && prevEnd == off && f.runs[n-1].n < maxTitleRun:
					f.runs[n-1].n++
				case n > 0 && f.runs[n-1].ref+uint64(f.runs[n-1].n) > ref:
					sorted = false
					loose = append(loose, line{ref, off})
				default:
					f.runs = append(f.runs, titleRun{ref, 1, off})
				}
			}
			off += int64(len(b))
			prevEnd = off
		}
		if err != nil {
			break
		}
	}
	f.runs = append([]titleRun(nil), f.runs...)
	f.endOff = off
	if !sorted { // a file written by concurrent producers: single-line runs for the stragglers, ordered by ref (the first line of a ref wins)
		for _, l := range loose {
			f.runs = append(f.runs, titleRun{l.ref, 1, l.off})
		}
		sort.SliceStable(f.runs, func(a, b int) bool { return f.runs[a].ref < f.runs[b].ref })
		k := 0
		for _, ru := range f.runs {
			if k > 0 && f.runs[k-1].ref+uint64(f.runs[k-1].n) > ru.ref { // overlaps the run before: keep the earlier one
				continue
			}
			f.runs[k] = ru
			k++
		}
		f.runs = f.runs[:k]
	}
}

// lineRef parses the ref of a titles line ({"r":123,...}) without decoding the JSON.
func lineRef(line []byte) (uint64, bool) {
	const pre = `{"r":`
	if len(line) < len(pre)+1 || string(line[:len(pre)]) != pre {
		var r titleRec
		if json.Unmarshal(line, &r) != nil {
			return 0, false
		}
		return r.Ref, true
	}
	var v uint64
	i := len(pre)
	for ; i < len(line) && line[i] >= '0' && line[i] <= '9'; i++ {
		v = v*10 + uint64(line[i]-'0')
	}
	return v, i > len(pre)
}

// read returns the record of ref from its line; ok is false if the line is not there (the file changed).
func (f *titleFile) read(ref uint64) (titleRec, bool) {
	i, k, ok := f.find(ref)
	if !ok {
		return titleRec{}, false
	}
	fh, err := os.Open(f.path)
	if err != nil {
		return titleRec{}, false
	}
	defer fh.Close()
	off := f.runs[i].off
	buf := make([]byte, 8192)
	for {
		n, _ := fh.ReadAt(buf, off)
		chunk := buf[:n]
		// skip k lines, then take the next one
		pos := 0
		for ; k > 0; k-- {
			j := bytes.IndexByte(chunk[pos:], '\n')
			if j < 0 {
				break
			}
			pos += j + 1
		}
		if k > 0 { // the chunk ends inside the lines to skip: continue behind it
			if n < len(buf) {
				return titleRec{}, false
			}
			if pos == 0 { // all of it lies inside one line
				pos = n
			}
			off += int64(pos)
			continue
		}
		j := bytes.IndexByte(chunk[pos:], '\n')
		if j < 0 {
			if n == len(buf) && len(buf) < 1<<20 { // a long line: read again with a larger buffer
				buf = make([]byte, 2*len(buf))
				off += int64(pos)
				continue
			}
			j = len(chunk) - pos
		}
		var r titleRec
		if json.Unmarshal(chunk[pos:pos+j], &r) != nil || r.Ref != ref {
			return titleRec{}, false
		}
		return r, true
	}
}

// lookup finds the record of a ref in any file (re-indexing a file whose line moved).
func (t *TitleBook) lookup(ref models.Ref) (titleRec, bool) {
	t.mu.Lock()
	defer t.mu.Unlock()
	for _, f := range t.files {
		if _, _, ok := f.find(uint64(ref)); !ok {
			continue
		}
		if r, ok := f.read(uint64(ref)); ok {
			return r, true
		}
		f.scan() // rewritten behind our back
		if r, ok := f.read(uint64(ref)); ok {
			return r, true
		}
	}
	return titleRec{}, false
}

// Title is the document title of a block ("" = none).
func (t *TitleBook) Title(ref models.Ref) string {
	r, _ := t.lookup(ref)
	return r.Title
}

// Of returns the document title and the structure line of a block.
func (t *TitleBook) Of(ref models.Ref) (title, ctx string) {
	r, _ := t.lookup(ref)
	return r.Title, r.Ctx
}

// has reports whether any file has a line for the ref.
func (t *TitleBook) has(ref models.Ref) bool {
	for _, f := range t.files {
		if _, _, ok := f.find(uint64(ref)); ok {
			return true
		}
	}
	return false
}

// load indexes a titles file; reset drops what was known before (the global file is read once at open, group files are added).
func (t *TitleBook) load(path string, reset bool) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if reset {
		t.files = map[string]*titleFile{}
	}
	f := &titleFile{path: path}
	f.scan()
	t.files[path] = f
}

// add records the line just appended at offset off to the titles file path.
func (t *TitleBook) add(path string, ref uint64, off int64, size int64) {
	f := t.files[path]
	if f == nil {
		f = &titleFile{path: path}
		t.files[path] = f
	}
	if n := len(f.runs); n > 0 {
		last := &f.runs[n-1]
		if last.ref+uint64(last.n) == ref && last.n < maxTitleRun && f.endOff == off {
			last.n++
			f.endOff = off + size
			return
		}
		if last.ref+uint64(last.n) > ref { // out of order: a single-line run in its place
			i := sort.Search(len(f.runs), func(i int) bool { return f.runs[i].ref > ref })
			f.runs = append(f.runs, titleRun{})
			copy(f.runs[i+1:], f.runs[i:])
			f.runs[i] = titleRun{ref, 1, off}
			f.endOff = off + size
			return
		}
	}
	f.runs = append(f.runs, titleRun{ref, 1, off})
	f.endOff = off + size
}

// NoteTitles records the document titles of the blocks of a document in the principal's titles file (a block that has a title keeps it).
func (ms *Memories) NoteTitles(pm *Memory, doc models.Document, refs []models.Ref, blocks []*models.Block) {
	title := doc.Meta["title"]
	if title == "" {
		title = doc.ID
	}
	path := pm.File("titles.jsonl")
	f, err := os.OpenFile(path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600) // #nosec G304 -- a file of the memory directory the caller opened
	if err != nil {
		return
	}
	defer f.Close()
	// the structure line a block sits under: the last unindented line of the text before it (the `func` line of the function whose body the
	// block continues, the heading of a section) -- found from indentation alone, no parser
	texts := make([]string, len(refs))
	for i := range refs {
		if i < len(blocks) {
			texts[i] = ms.Text(blocks[i].Tokens)
		}
	}
	tops := enclosingTops(texts)
	ctxOf := func(r models.Ref) string {
		for i, x := range refs {
			if x == r {
				return tops[i]
			}
		}
		return ""
	}
	t := ms.Titles
	t.mu.Lock()
	defer t.mu.Unlock()
	off := int64(0)
	if st, err := f.Stat(); err == nil {
		off = st.Size()
	}
	for _, r := range refs {
		if t.has(r) {
			continue
		}
		ctx := ctxOf(r)
		b, _ := json.Marshal(titleRec{uint64(r), title, ctx})
		b = append(b, '\n')
		if _, err := f.Write(b); err != nil {
			return
		}
		t.add(path, uint64(r), off, int64(len(b)))
		off += int64(len(b))
	}
}

// enclosingTops gives, for every block text of a document in order, the structure line the block sits under: the last "top line" that
// starts before the block. A top line is found from layout alone: an unindented line (6..160 characters) that is followed by an indented
// line (the head of a function, of a block, of a list) or that stands alone between blank lines without a closing period (the heading of a section).
func enclosingTops(texts []string) []string {
	var all strings.Builder
	starts := make([]int, len(texts))
	for i, t := range texts {
		starts[i] = all.Len()
		all.WriteString(t)
	}
	lines := strings.Split(all.String(), "\n")
	type top struct {
		off  int
		text string
	}
	var tops []top
	off := 0
	for i, ln := range lines {
		t := strings.TrimRight(ln, " \t\r")
		if len(t) >= 6 && len(t) <= 160 && t[0] != ' ' && t[0] != '\t' {
			indentedNext := i+1 < len(lines) && len(lines[i+1]) > 0 && (lines[i+1][0] == ' ' || lines[i+1][0] == '\t')
			prevBlank := i == 0 || strings.TrimSpace(lines[i-1]) == ""
			nextBlank := i+1 < len(lines) && strings.TrimSpace(lines[i+1]) == ""
			if indentedNext || prevBlank && nextBlank && len(t) <= 100 && !strings.HasSuffix(t, ".") {
				tops = append(tops, top{off, t})
			}
		}
		off += len(ln) + 1
	}
	out := make([]string, len(texts))
	k := 0
	for i := range texts {
		for k < len(tops) && tops[k].off < starts[i] {
			k++
		}
		if k > 0 {
			out[i] = tops[k-1].text
		}
	}
	return out
}

// ---- summaries ----

// AppendSummaries appends summary units to the principal's summaries file.
func (pm *Memory) AppendSummaries(recs []models.SummaryRec) error {
	f, err := os.OpenFile(pm.File("summaries.jsonl"), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600)
	if err != nil {
		return err
	}
	defer f.Close()
	for _, r := range recs {
		b, _ := json.Marshal(r)
		if _, err := f.Write(append(b, '\n')); err != nil {
			return err
		}
	}
	return nil
}

func (pm *Memory) loadSummaries() {
	f, err := os.Open(pm.File("summaries.jsonl"))
	if err != nil {
		return
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	mt := pm.Maintenance()
	settled := false
	for sc.Scan() {
		var r models.SummaryRec
		if json.Unmarshal(sc.Bytes(), &r) == nil && r.Text != "" {
			if !settled { // the former AddSummary settled the index before the first stored summary (and only then); now the snapshot does
				pm.Snapshot(SnapOpts{Settle: true}).Close()
				settled = true
			}
			mt.AddSummary(r)
		}
	}
}

// RunSummaries asks the structure index for up to max new summaries (the summariser runs under the index lock), then calls between (may be
// nil; the brain re-activates the active user there) and appends the records to the summaries file. It returns the records and the first error
// (a failed run or a failed append).
func (pm *Memory) RunSummaries(s Summarizer, max int, between func()) ([]models.SummaryRec, error) {
	pm.Snapshot(SnapOpts{Settle: true}).Close() // settle once, then the worker edit (the snapshot is closed before the Maintenance write, design R4)
	recs, err := pm.Maintenance().RunSummaries(s, max)
	if between != nil {
		between()
	}
	if len(recs) > 0 {
		if aerr := pm.AppendSummaries(recs); aerr != nil && err == nil {
			err = aerr
		}
	}
	return recs, err
}

// ---- building the index of a principal ----

// feed gives n blocks (get(i) = ref, tokens) to the structure index in stream order. The structure delta is committed whenever the blocks fed since the last
// commit reach models.WALMaxBatchTokens tokens (one WAL record of at most ~1024 tokens of text, as the content batches).
func (pm *Memory) feed(ms *Memories, member uint32, n int, get func(i int) (models.Ref, []int32)) error {
	w := pm.AcquireWriter()
	defer w.Close()
	b := w.Begin(member)
	pending := 0
	for i := 0; i < n; i++ {
		ref, toks := get(i)
		b.Block(ref, ms.Text(toks))
		pending += len(toks)
		if pending >= models.WALMaxBatchTokens {
			pending = 0
			if _, err := b.Commit(); err != nil {
				return err
			}
			b = w.Begin(member)
		}
	}
	_, err := b.Commit()
	return err
}

// fill brings the structure index of the principal up to date: the blocks it has not seen (all of them for a structure that was never built, only the
// ones committed after the last persisted delta otherwise) are fed. A structure that was built before (loaded) already contains its summaries and its
// learned edges; a fresh one replays the summaries and starts the learning again (the worker re-learns from the outcome log).
func (pm *Memory) fill(ms *Memories, loaded bool) error {
	x := pm.idx
	var missing []models.Ref
	x.mu.Lock()
	last := x.bi.lastKey
	lo := models.BlockID(1) // blocks arrive in key order: what lies above the highest fed key is missing; below it only a window is checked (concurrent producers)
	if last > 0 && models.Ref(last).Block() > 256 {
		lo = models.Ref(last).Block() - 256
	}
	for _, r := range pm.Scope.refsFrom(lo) {
		if uint64(r) > last || !x.bi.M.hasBlock(uint64(r)) {
			missing = append(missing, r)
		}
	}
	x.mu.Unlock()
	var rerr error
	if err := pm.feed(ms, 0, len(missing), func(i int) (models.Ref, []int32) {
		b, err := pm.Scope.ReadBlock(missing[i])
		if err != nil {
			rerr = err
			return missing[i], nil
		}
		return missing[i], b.Tokens
	}); err != nil {
		return err
	}
	if rerr != nil {
		return rerr
	}
	if !loaded {
		pm.loadSummaries()
		pm.dropLearning() // a structure that was built anew has no use edges: the worker re-learns them from the outcome log
	} else {
		pm.loadLearning()
	}
	return nil
}

func (pm *Memory) hookIngest(ms *Memories) {
	pm.Scope.IngestHook = func(doc models.Document, refs []models.Ref, blocks []*models.Block) {
		_ = pm.feed(ms, 0, len(refs), func(i int) (models.Ref, []int32) { return refs[i], blocks[i].Tokens })
		ms.NoteTitles(pm, doc, refs, blocks)
		pm.noteCard(doc, blocks)
	}
}

// OpenGlobalIndex attaches the structure index of the global scope (once): the persisted structure is loaded, blocks it has not seen are fed, titles are
// loaded and the ingest hook that keeps the index and the titles current is registered.
func (ms *Memories) OpenGlobalIndex() error {
	gm := ms.Global()
	if gm.idx != nil {
		return nil
	}
	x, loaded, err := gm.Scope.structIndex()
	if err != nil {
		return err
	}
	gm.idx = x
	ms.Titles.load(gm.File("titles.jsonl"), true)
	if err := gm.fill(ms, loaded); err != nil {
		return err
	}
	gm.hookIngest(ms)
	return nil
}

// AttachPerson binds the personal principal of user to its scope and, when withIndex, attaches its structure index if it has none yet. The index of a
// user outlives suspension (until DropPerson).
func (ms *Memories) AttachPerson(user string, sc *Scope, withIndex bool) (*Memory, error) {
	pm := ms.Person(user)
	if pm.Scope != sc { // the scope was closed (idle eviction) and opened again: its structure index is the new scope's
		pm.idx = nil
	}
	pm.Scope = sc
	if sc != nil && sc.IngestHook == nil { // documents the person ingests get a card (the structure index of a person is fed from its stream)
		sc.IngestHook = func(doc models.Document, _ []models.Ref, blocks []*models.Block) { pm.noteCard(doc, blocks) }
	}
	if withIndex && pm.idx == nil && sc != nil {
		x, loaded, err := sc.structIndex()
		if err != nil {
			return pm, err
		}
		pm.idx = x
		if err := pm.fill(ms, loaded); err != nil {
			return pm, err
		}
	}
	return pm, nil
}

// Group returns the memory of a group the context may read (ACL checked by ScopeOf); the first call attaches its structure index from the group's store and
// registers its ingest hook.
func (ms *Memories) Group(c *Context, pid string) (*Memory, error) {
	sc, err := c.ScopeOf(pid) // before the cache: another member may have opened the group
	if err != nil {
		return nil, err
	}
	if g := ms.CachedGroup(pid); g != nil {
		return g, nil
	}
	dir, err := ms.mgr.PrincipalDir(pid)
	if err != nil {
		return nil, err
	}
	x, loaded, err := sc.structIndex()
	if err != nil {
		return nil, err
	}
	g := &Memory{PID: pid, Kind: models.Group, Dir: dir, Scope: sc, idx: x, ms: ms}
	ms.Titles.load(g.File("titles.jsonl"), false)
	if err := g.fill(ms, loaded); err != nil {
		return nil, err
	}
	g.hookIngest(ms)
	ms.PutGroup(g)
	return g, nil
}

// UserStateDir is the directory of the side files of a user's personal principal (stream, refs, turns, summaries, learned, usage).
func UserStateDir(root, user string) string {
	h := sha256.Sum256([]byte(user))
	return filepath.Join(root, "state", hex.EncodeToString(h[:8]))
}
