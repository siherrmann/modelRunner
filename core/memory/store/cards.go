package store

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"hash/crc32"
	"io"
	"math"
	"os"
	"sort"
	"strings"
	"sync"

	"github.com/siherrmann/modelrunner/core/intconv"
)

// cards.go (W9): the source cards -- the persistent, incremental aggregates behind the overview questions ("how many files are in D", "which directories
// does D refer to", "which document has the title T", "where is X defined"). A card is the head of ONE ingested source (a document, a file): its size in
// bytes / lines / tokens, its first lines (the title index), the path-like strings its text names (the mention graph between sources) and a table of its
// salient words with their counts (the term statistics, hashed). All of it is derived from the text and the source id (the provenance given at ingest) by
// one generic scan: there is no parser, no tag and no file-name rule in it, the same code serves code, documents and notes.
//
// Persistence: an append-only file of crc-framed records (cards.dat / global-cards.dat), written by the ingest hook next to the titles file. A record that
// a crash tore is skipped by the loader (every record starts with a sync marker). The newest card of a name wins; a card of a source that is no longer
// live (forgotten, rolled back) is ignored by the queries, which take a liveness oracle of the content store. The file is read only when the first overview
// question arrives (nothing of it is resident after Open: the heap per token of the open store is unchanged).
//
// The index (CardIndex) is a superset of the live sources and filters by liveness at query time, like the postings of the lexical store: forgetting needs no
// rebuild. Its memory is O(sources x salient words), resident from the first question on; paging the term table by the LSM runs is the next lever for very
// large source counts (see baseline/W9-report.md).

const (
	cardMaxHead  = 3       // first non-empty lines kept as the title index
	cardMaxAlone = 4       // lines standing alone between blank lines near the top, kept as well
	cardHeadScan = 80      // lines at the top of a text that are looked at for the title index
	cardHeadLen  = 160     // bytes per head line
	cardMaxRefs  = 128     // distinct path-like strings per source
	cardMaxRun   = 200     // bytes of a path-like string
	cardMaxTerms = 256     // salient words per source
	cardMinTerm  = 6       // bytes of a salient word
	cardMaxScan  = 4 << 20 // bytes of a text that are scanned for names and words
)

// SourceCard is the head of one source.
type SourceCard struct {
	Name    string // the source id (document id / path)
	Version uint32
	Bytes   int64 // size of the text (0 = unknown)
	Lines   int64
	Tokens  int64 // tokens of the stored blocks of the document
	TimeMs  int64 // write time (unix ms)
	Head    []string
	Refs    []CardRef
	Terms   []CardTerm
}

// CardRef is a path-like string of the text with the number of times it occurs.
type CardRef struct {
	Run string
	N   uint16
}

// CardTerm is a salient word (FNV-32a of its bytes) with its count in the source and how often it stands behind a qualifier ("x.Name": a use of something
// that lives elsewhere; the occurrences without qualifier are where a name is declared and used at home).
type CardTerm struct {
	H  uint32
	TF uint8
	Q  uint8
	L  uint8 // how often it is the first word of a line (after comment / list / heading marks): a declaration with its doc comment, an entry of a list
}

// TermHash is the key of a word in the term tables of the cards.
func TermHash(w string) uint32 {
	h := uint32(2166136261)
	for i := 0; i < len(w); i++ {
		h ^= uint32(w[i])
		h *= 16777619
	}
	return h
}

func isWordByte(c byte) bool {
	return c == '_' || c >= '0' && c <= '9' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= 0x80
}

func isRunByte(c byte) bool { return isWordByte(c) || c == '/' || c == '.' || c == '-' }

// ExtractCard derives the card of a text by one scan: counters, head lines, path-like runs, salient words.
func ExtractCard(name string, version uint32, text string, tokens, timeMs int64) *SourceCard {
	c := &SourceCard{Name: name, Version: version, Bytes: int64(len(text)), Tokens: tokens, TimeMs: timeMs}
	c.Lines = int64(strings.Count(text, "\n"))
	if len(text) > 0 && text[len(text)-1] != '\n' {
		c.Lines++
	}
	c.Head = headLines(text)
	if len(text) > cardMaxScan { // a huge text: its names and words are taken from the first part (the counters above are exact)
		text = cutRunes(text, cardMaxScan)
	}
	refs := map[string]uint16{}
	tf := map[string][3]uint16{} // total, qualified, first word of a line
	lineStart := true
	for i := 0; i < len(text); {
		if !isRunByte(text[i]) {
			if c := text[i]; c == '\n' {
				lineStart = true
			} else if !isLeadJunk(c) {
				lineStart = false
			}
			i++
			continue
		}
		j := i
		for j < len(text) && isRunByte(text[j]) {
			j++
		}
		raw := text[i:j]
		run := strings.Trim(raw, "./-")
		i = j
		if run == "" {
			continue
		}
		initial := lineStart
		lineStart = false
		if r := refOf(raw, run); r != "" && refs[r] < math.MaxUint16 {
			refs[r]++
		}
		for w := 0; w < len(run); {
			if !isWordByte(run[w]) {
				w++
				continue
			}
			e := w
			for e < len(run) && isWordByte(run[e]) {
				e++
			}
			if e-w >= cardMinTerm && !allDigits(run[w:e]) {
				k := run[w:e]
				v := tf[k]
				if v[0] < math.MaxUint8 {
					v[0]++
					if w > 0 && run[w-1] == '.' {
						v[1]++
					}
					if w == 0 && initial {
						v[2]++
					}
				}
				tf[k] = v
			}
			w = e
		}
	}
	type rc struct {
		run string
		n   uint16
	}
	rs := make([]rc, 0, len(refs))
	for r, n := range refs {
		rs = append(rs, rc{r, n})
	}
	sort.Slice(rs, func(i, j int) bool {
		if ci, cj := refClass(rs[i].run), refClass(rs[j].run); ci != cj {
			return ci < cj
		}
		if rs[i].n != rs[j].n {
			return rs[i].n > rs[j].n
		}
		if len(rs[i].run) != len(rs[j].run) {
			return len(rs[i].run) > len(rs[j].run)
		}
		return rs[i].run < rs[j].run
	})
	if len(rs) > cardMaxRefs {
		rs = rs[:cardMaxRefs]
	}
	for _, r := range rs {
		c.Refs = append(c.Refs, CardRef{r.run, r.n})
	}
	// salient words: identifier-like and long words first (they name things), then by count
	type tc struct {
		w   string
		n   [3]uint16
		pri int
	}
	ts := make([]tc, 0, len(tf))
	for w, n := range tf {
		ts = append(ts, tc{w, n, termPriority(w)})
	}
	sort.Slice(ts, func(i, j int) bool {
		if ts[i].pri != ts[j].pri {
			return ts[i].pri > ts[j].pri
		}
		if ts[i].n[0] != ts[j].n[0] {
			return ts[i].n[0] > ts[j].n[0]
		}
		return ts[i].w < ts[j].w
	})
	if len(ts) > cardMaxTerms {
		ts = ts[:cardMaxTerms]
	}
	for _, t := range ts {
		c.Terms = append(c.Terms, CardTerm{TermHash(t.w), intconv.Wrap[uint8](t.n[0]), intconv.Wrap[uint8](t.n[1]), intconv.Wrap[uint8](t.n[2])})
	}
	sort.Slice(c.Terms, func(i, j int) bool { return c.Terms[i].H < c.Terms[j].H })
	return c
}

// termPriority ranks a word for the (capped) term table: a name made of several parts (an inner capital, an underscore, a digit) or a long word names something;
// short plain words are what every text has.
func termPriority(w string) int {
	p := 0
	for i := 1; i < len(w); i++ {
		c := w[i]
		if c >= 'A' && c <= 'Z' || c == '_' || c >= '0' && c <= '9' {
			p = 2
			break
		}
	}
	if len(w) >= 9 {
		p++
	}
	return p
}

// isLeadJunk: bytes that may stand in front of the first word of a line without making it a later word (indentation, comment marks, list and heading marks).
func isLeadJunk(c byte) bool {
	switch c {
	case ' ', '\t', '\r', '/', '*', '#', '>', '-', '+', '`', '|', '.':
		return true
	}
	return false
}

func allDigits(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return false
		}
	}
	return true
}

// refOf returns the reference a run of the text makes, "" when it makes none: a path ("a/b/c", "../b/c"), a dotted name ("a.b.c", "..b.c": a module path, a relative
// import). run is raw without the dots, slashes and dashes around it.
func refOf(raw, run string) string {
	if len(run) > cardMaxRun {
		return ""
	}
	lead := ""
	if raw[0] == '.' { // a relative reference keeps the dots in front of it
		k := 0
		for strings.HasPrefix(raw[k:], "../") || strings.HasPrefix(raw[k:], "./") {
			if strings.HasPrefix(raw[k:], "../") {
				k += 3
			} else {
				k += 2
			}
		}
		if k == 0 { // dotted form: ".name", "..name"
			for k < len(raw) && raw[k] == '.' {
				k++
			}
			if k >= 3 { // an ellipsis
				return ""
			}
		}
		lead = raw[:k]
	}
	if strings.IndexByte(run, '/') > 0 {
		if !goodRun(run) {
			return ""
		}
		return lead + run
	}
	segs := strings.Split(run, ".")
	if len(segs) < 2 {
		return ""
	}
	for _, sg := range segs {
		if len(sg) == 0 || !(sg[0] >= 'a' && sg[0] <= 'z' || sg[0] >= 'A' && sg[0] <= 'Z' || sg[0] == '_') {
			return ""
		}
	}
	if lead == "" && len(segs[0]) < 2 {
		return ""
	}
	return lead + run
}

// refClass orders the references of a card when there are more than it keeps: paths first, then relative dotted names, then dotted names of three or more parts, then
// the two-part ones ("pkg.Name": a call far more often than a module).
func refClass(r string) int {
	switch {
	case strings.IndexByte(r, '/') > 0:
		return 0
	case r[0] == '.':
		return 1
	case strings.Count(r, ".") >= 2:
		return 2
	}
	return 3
}

// goodRun: a path-like run has no empty segment and at least one segment with a letter.
func goodRun(run string) bool {
	letters := false
	n := 0
	for _, seg := range strings.Split(run, "/") {
		if seg == "" {
			return false
		}
		n++
		for i := 0; i < len(seg); i++ {
			if c := seg[i]; c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= 0x80 {
				letters = true
				break
			}
		}
	}
	return n >= 2 && letters
}

func cutRunes(s string, n int) string {
	if len(s) <= n {
		return s
	}
	for n > 0 && s[n]&0xC0 == 0x80 { // do not cut inside a UTF-8 sequence
		n--
	}
	return s[:n]
}

// ---- the file ----

var cardSync = [4]byte{0xC4, 0xA5, 0x1D, 0x9E}

// encodeCard serialises a card as one record: sync marker, length, payload, crc32 of the payload.
func encodeCard(c *SourceCard) []byte {
	var p []byte
	u := func(v uint64) { p = binary.AppendUvarint(p, v) }
	s := func(v string) { u(uint64(len(v))); p = append(p, v...) }
	s(c.Name)
	u(uint64(c.Version))
	u(intconv.Wrap[uint64](c.Bytes))
	u(intconv.Wrap[uint64](c.Lines))
	u(intconv.Wrap[uint64](c.Tokens))
	u(intconv.Wrap[uint64](c.TimeMs))
	u(uint64(len(c.Head)))
	for _, h := range c.Head {
		s(h)
	}
	u(uint64(len(c.Refs)))
	for _, r := range c.Refs {
		s(r.Run)
		u(uint64(r.N))
	}
	u(uint64(len(c.Terms)))
	var prev uint32
	for _, t := range c.Terms { // sorted by hash: delta coded
		u(uint64(t.H - prev))
		prev = t.H
		p = append(p, t.TF, t.Q, t.L)
	}
	out := make([]byte, 0, len(p)+12)
	out = append(out, cardSync[:]...)
	out = binary.AppendUvarint(out, uint64(len(p)))
	out = append(out, p...)
	return binary.LittleEndian.AppendUint32(out, crc32.ChecksumIEEE(p))
}

func decodeCard(p []byte) (*SourceCard, bool) {
	ok := true
	u := func() uint64 {
		v, n := binary.Uvarint(p)
		if n <= 0 {
			ok = false
			return 0
		}
		p = p[n:]
		return v
	}
	upTo := func(limit uint64) uint64 {
		v := u()
		if v > limit {
			ok = false
			return 0
		}
		return v
	}
	count := func() int { return intconv.To[int](upTo(uint64(len(p)))) } // of strings, bytes or entries: each takes at least a byte
	s := func() string {
		n := count()
		if !ok || n > len(p) {
			ok = false
			return ""
		}
		v := string(p[:n])
		p = p[n:]
		return v
	}
	c := &SourceCard{}
	c.Name = s()
	c.Version = intconv.To[uint32](upTo(math.MaxUint32))
	c.Bytes = intconv.Wrap[int64](u())
	c.Lines = intconv.Wrap[int64](u())
	c.Tokens = intconv.Wrap[int64](u())
	c.TimeMs = intconv.Wrap[int64](u())
	for n := count(); ok && n > 0; n-- {
		c.Head = append(c.Head, s())
	}
	for n := count(); ok && n > 0; n-- {
		r := s()
		c.Refs = append(c.Refs, CardRef{r, intconv.To[uint16](upTo(math.MaxUint16))})
	}
	var prev uint32
	for n := count(); ok && n > 0; n-- {
		prev += intconv.To[uint32](upTo(math.MaxUint32))
		if len(p) < 3 {
			ok = false
			break
		}
		c.Terms = append(c.Terms, CardTerm{prev, p[0], p[1], p[2]})
		p = p[3:]
	}
	return c, ok && c.Name != ""
}

// readCards calls f for every intact record of the file, skipping torn ones.
func readCards(path string, f func(*SourceCard)) error {
	fh, err := os.Open(path) // #nosec G304 -- a file of the memory directory the caller opened
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return err
	}
	defer fh.Close()
	r := bufio.NewReaderSize(fh, 1<<20)
	for {
		// find the next sync marker
		var win [4]byte
		for win != cardSync {
			b, err := r.ReadByte()
			if err != nil {
				return nil
			}
			copy(win[:], win[1:])
			win[3] = b
		}
		ln, err := binary.ReadUvarint(r)
		if err != nil || ln > 1<<24 {
			continue // torn: look for the next marker behind this one
		}
		buf := make([]byte, ln+4)
		if _, err := io.ReadFull(r, buf); err != nil {
			return nil
		}
		if crc32.ChecksumIEEE(buf[:ln]) != binary.LittleEndian.Uint32(buf[ln:]) {
			// the marker was inside a torn record's payload or the record is damaged: resume the search behind the marker we took
			r = bufio.NewReaderSize(io.MultiReader(bytes.NewReader(buf), r), 1<<20)
			continue
		}
		if c, ok := decodeCard(buf[:ln]); ok {
			f(c)
		}
	}
}

// ---- the index ----

type cardDir struct {
	children []string // direct sub-directories
	srcs     []int32  // direct sources (superset: replaced and forgotten ones are filtered by liveness)
}

type cardPost struct {
	src int32
	gen uint32
	tf  uint8
	q   uint8
	l   uint8
}

// CardIndex is the aggregate index over the cards of one scope: provenance tree, mention graph, title index, term statistics.
type CardIndex struct {
	mu     sync.RWMutex
	srcs   []*SourceCard
	gen    []uint32
	byName map[string]int32
	dirs   map[string]*cardDir
	keys   map[string][]string // suffix key (>= 2 path elements) of a directory path -> directories
	base   map[string][]int32  // lower-case base name -> sources
	post   map[uint32][]cardPost
	head   map[string][]int32 // lower-case word of a head line -> sources
	sym    *SymbolIndex       // W17: optional language-aware side table (cards_symbols.go), nil = off
}

// NewCardIndex creates an empty index.
func NewCardIndex() *CardIndex {
	return &CardIndex{byName: map[string]int32{}, dirs: map[string]*cardDir{"": {}}, keys: map[string][]string{}, base: map[string][]int32{},
		post: map[uint32][]cardPost{}, head: map[string][]int32{}}
}

// Len is the number of sources with a card.
func (x *CardIndex) Len() int {
	x.mu.RLock()
	defer x.mu.RUnlock()
	return len(x.byName)
}

func splitName(name string) (dir, base string) {
	if i := strings.LastIndexByte(name, '/'); i >= 0 {
		return name[:i], name[i+1:]
	}
	return "", name
}

// Add installs a card (the newest card of a name replaces the older one).
func (x *CardIndex) Add(c *SourceCard) {
	x.mu.Lock()
	defer x.mu.Unlock()
	id, replaced := x.byName[c.Name]
	if replaced {
		x.srcs[id] = c
		x.gen[id]++
	} else {
		id = intconv.To[int32](len(x.srcs))
		x.srcs = append(x.srcs, c)
		x.gen = append(x.gen, 0)
		x.byName[c.Name] = id
		dir, base := splitName(c.Name)
		d := x.dir(dir)
		d.srcs = append(d.srcs, id)
		lb := strings.ToLower(base)
		x.base[lb] = append(x.base[lb], id)
	}
	for _, t := range c.Terms {
		x.post[t.H] = append(x.post[t.H], cardPost{id, x.gen[id], t.TF, t.Q, t.L})
	}
	seen := map[string]bool{}
	for _, h := range c.Head {
		for _, w := range lowerWords(h) {
			if !seen[w] {
				seen[w] = true
				x.head[w] = append(x.head[w], id)
			}
		}
	}
}

// dir returns the node of a directory path, creating it and its ancestors.
func (x *CardIndex) dir(p string) *cardDir {
	if d, ok := x.dirs[p]; ok {
		return d
	}
	d := &cardDir{}
	x.dirs[p] = d
	parent, _ := splitName(p)
	pd := x.dir(parent)
	pd.children = append(pd.children, p)
	segs := strings.Split(p, "/")
	for k := 2; k <= len(segs); k++ {
		key := strings.Join(segs[len(segs)-k:], "/")
		x.keys[key] = append(x.keys[key], p)
	}
	return d
}

func (x *CardIndex) liveSrc(id int32, live func(string) bool) bool {
	return live == nil || live(x.srcs[id].Name)
}

func lowerWords(s string) []string {
	var out []string
	for i := 0; i < len(s); {
		if !isWordByte(s[i]) {
			i++
			continue
		}
		j := i
		for j < len(s) && isWordByte(s[j]) {
			j++
		}
		if j-i >= 2 {
			out = append(out, strings.ToLower(s[i:j]))
		}
		i = j
	}
	return out
}

// ---- queries ----

// DirInfo is the card of a directory: what is DIRECTLY in it, and the totals of its subtree.
type DirInfo struct {
	Path     string
	Files    []string       // names of the live sources directly in the directory (base names), sorted
	Exts     map[string]int // by extension (".go"; "" = none) of the direct files
	Tokens   int64          // of the direct files
	Bytes    int64
	Lines    int64
	FirstMs  int64 // write times of the direct files (0 = unknown)
	LastMs   int64
	SubDirs  []DirBrief // direct sub-directories with live sources below them
	Subtree  int        // live sources in the subtree (including the direct ones)
	SubTok   int64
	Dominant string // the extension most direct files have
}

// DirBrief is a sub-directory with the number of live sources in its subtree.
type DirBrief struct {
	Path  string
	Files int
}

func extOf(base string) string {
	if i := strings.LastIndexByte(base, '.'); i > 0 {
		return base[i:]
	}
	return ""
}

// subtree counts the live sources and tokens below p (including p).
func (x *CardIndex) subtree(p string, live func(string) bool) (n int, tok int64) {
	d := x.dirs[p]
	if d == nil {
		return 0, 0
	}
	for _, id := range d.srcs {
		if x.liveSrc(id, live) {
			n++
			tok += x.srcs[id].Tokens
		}
	}
	for _, ch := range d.children {
		a, b := x.subtree(ch, live)
		n, tok = n+a, tok+b
	}
	return
}

// Dir answers "what is in directory p" from the cards: exact counts of the live sources.
func (x *CardIndex) Dir(p string, live func(string) bool) (DirInfo, bool) {
	x.mu.RLock()
	defer x.mu.RUnlock()
	d := x.dirs[p]
	if d == nil {
		return DirInfo{}, false
	}
	in := DirInfo{Path: p, Exts: map[string]int{}}
	for _, id := range d.srcs {
		if !x.liveSrc(id, live) {
			continue
		}
		c := x.srcs[id]
		_, base := splitName(c.Name)
		in.Files = append(in.Files, base)
		in.Exts[extOf(base)]++
		in.Tokens += c.Tokens
		in.Bytes += c.Bytes
		in.Lines += c.Lines
		if c.TimeMs > 0 {
			if in.FirstMs == 0 || c.TimeMs < in.FirstMs {
				in.FirstMs = c.TimeMs
			}
			in.LastMs = max(in.LastMs, c.TimeMs)
		}
	}
	sort.Strings(in.Files)
	best := 0
	for e, n := range in.Exts {
		if n > best || n == best && e < in.Dominant {
			in.Dominant, best = e, n
		}
	}
	for _, ch := range d.children {
		if n, _ := x.subtree(ch, live); n > 0 {
			in.SubDirs = append(in.SubDirs, DirBrief{ch, n})
		}
	}
	sort.Slice(in.SubDirs, func(i, j int) bool { return in.SubDirs[i].Path < in.SubDirs[j].Path })
	in.Subtree, in.SubTok = x.subtree(p, live)
	return in, len(in.Files) > 0 || len(in.SubDirs) > 0
}

// ResolveDir maps a path-like string to the ONE directory it names: the exact path, or the path with a prefix cut off at an element boundary when only that
// directory ends with it (longest form first). Ambiguous or unknown strings resolve to nothing.
func (x *CardIndex) ResolveDir(ref string) (string, bool) {
	x.mu.RLock()
	defer x.mu.RUnlock()
	return x.resolveDir(strings.Trim(ref, "./-"))
}

func (x *CardIndex) resolveDir(ref string) (string, bool) {
	if ref == "" {
		return "", false
	}
	d, _, ok := x.resolveDirLen(strings.Split(ref, "/"))
	return d, ok
}

// resolveDirLen resolves path elements to the one directory they name and says how many of the trailing elements named it.
func (x *CardIndex) resolveDirLen(segs []string) (d string, k int, ok bool) {
	for k := min(len(segs), 8); k >= 1; k-- {
		key := strings.Join(segs[len(segs)-k:], "/")
		if k == 1 {
			// one element names a directory only as a top-level directory of its own
			if root := x.dirs[""]; root != nil && containsStr(root.children, key) {
				return key, 1, true
			}
			break
		}
		if ds := x.keys[key]; len(ds) == 1 {
			return ds[0], k, true
		} else if len(ds) > 1 {
			return "", 0, false // the longest form that names a directory is ambiguous
		}
	}
	return "", 0, false
}

// ResolveSource returns the live sources a string names: the exact id, or a base name / path suffix.
func (x *CardIndex) ResolveSource(ref string, live func(string) bool) []string {
	x.mu.RLock()
	defer x.mu.RUnlock()
	ref = strings.Trim(ref, "./-\"'`")
	if ref == "" {
		return nil
	}
	var out []string
	if id, ok := x.byName[ref]; ok && x.liveSrc(id, live) {
		return []string{ref}
	}
	_, b := splitName(ref)
	for _, id := range x.base[strings.ToLower(b)] {
		n := x.srcs[id].Name
		if (n == ref || strings.HasSuffix(n, "/"+ref) || strings.EqualFold(n, ref)) && x.liveSrc(id, live) {
			out = append(out, n)
		}
	}
	sort.Strings(out)
	return out
}

// Named returns the live sources whose base name contains stem (case-insensitive), sorted by name.
func (x *CardIndex) Named(stem string, live func(string) bool, limit int) []string {
	x.mu.RLock()
	defer x.mu.RUnlock()
	stem = strings.ToLower(stem)
	var out []string
	for b, ids := range x.base {
		if !strings.Contains(b, stem) {
			continue
		}
		for _, id := range ids {
			if x.liveSrc(id, live) {
				out = append(out, x.srcs[id].Name)
			}
		}
	}
	sort.Strings(out)
	if limit > 0 && len(out) > limit {
		out = out[:limit]
	}
	return out
}

// DirRefCount says: N sources of the asking directory name the directory Dir (Mentions times in all).
type DirRefCount struct {
	Dir       string
	Files     int  // sources that name it
	Mentions  int  // times it is named
	Qualified int  // sources that name it with more path in front than the directory has ("host/owner/dir": a reference by identity, not a prose mention)
	Stored    bool // the directory holds stored sources (false: inferred from the top-level directory the reference starts at)
}

// Out aggregates the mention graph of directory p's subtree: which other directories its sources name (path-like strings that resolve to ONE directory),
// most files first. Only the dominant kind of source (the extension most of the subtree's sources have) speaks for the directory: prose that happens to name
// a path is noise next to the code that uses it. Directories that contain p or are inside it are not counted as other directories.
func (x *CardIndex) Out(p string, live func(string) bool) []DirRefCount {
	x.mu.RLock()
	defer x.mu.RUnlock()
	var ids []int32
	var walk func(q string)
	walk = func(q string) {
		d := x.dirs[q]
		if d == nil {
			return
		}
		for _, id := range d.srcs {
			if x.liveSrc(id, live) {
				ids = append(ids, id)
			}
		}
		for _, ch := range d.children {
			walk(ch)
		}
	}
	walk(p)
	hist := map[string]int{}
	for _, id := range ids {
		_, b := splitName(x.srcs[id].Name)
		hist[extOf(b)]++
	}
	dom, best := "", 0
	for e, n := range hist {
		if n > best || n == best && e < dom {
			dom, best = e, n
		}
	}
	files := map[string]int{}
	qfiles := map[string]int{}
	ments := map[string]int{}
	for _, id := range ids {
		_, b := splitName(x.srcs[id].Name)
		if extOf(b) != dom {
			continue
		}
		seen := map[string]bool{}
		qseen := map[string]bool{}
		for _, r := range x.srcs[id].Refs {
			d, qual, ok := x.refDir(x.srcs[id].Name, r.Run)
			if !ok || d == p || strings.HasPrefix(d, p+"/") || strings.HasPrefix(p, d+"/") || d == "" {
				continue
			}
			ments[d] += int(r.N)
			if !seen[d] {
				seen[d] = true
				files[d]++
			}
			if qual && !qseen[d] {
				qseen[d] = true
				qfiles[d]++
			}
		}
	}
	out := make([]DirRefCount, 0, len(files))
	for d, n := range files {
		_, stored := x.dirs[d]
		out = append(out, DirRefCount{d, n, ments[d], qfiles[d], stored})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Qualified != out[j].Qualified {
			return out[i].Qualified > out[j].Qualified
		}
		if out[i].Files != out[j].Files {
			return out[i].Files > out[j].Files
		}
		if out[i].Mentions != out[j].Mentions {
			return out[i].Mentions > out[j].Mentions
		}
		return out[i].Dir < out[j].Dir
	})
	return out
}

// refDir resolves a reference of the source src to the directory it names. qual reports that the reference has more elements in front of the directory than the
// directory's own path (a qualified reference: "github.com/o/proj/dir" for the directory "proj/dir"). A reference that names no stored directory but starts at
// (or contains) the name of a stored top-level directory is read as a path below it (the project's own directories that were not stored); an element that names a
// source of the directory reached so far (a module: "core.worker" for core/worker.py) ends the path there. Relative references ("../model/x", "..model.x") start at
// the directory of src.
func (x *CardIndex) refDir(src, run string) (d string, qual, ok bool) {
	if run == "" {
		return "", false, false
	}
	if run[0] == '.' {
		dir, _ := splitName(src)
		d, ok := x.resolveRel(dir, run)
		return d, true, ok // a relative import is a reference by identity
	}
	var segs []string
	if strings.Contains(run, "/") {
		segs = strings.Split(run, "/")
	} else {
		segs = strings.Split(run, ".")
	}
	if d, k, ok := x.resolveDirLen(segs); ok {
		return d, len(segs) > k, true
	}
	for i, s := range segs {
		if s == "" {
			return "", false, false
		}
		if root := x.dirs[""]; root != nil && containsStr(root.children, s) {
			d, ok := x.descend(s, segs[i+1:])
			return d, i > 0, ok
		}
	}
	for drop := 1; drop <= 2 && len(segs)-drop >= 2; drop++ { // the last elements name a file or a symbol
		sub := segs[:len(segs)-drop]
		if d, k, ok := x.resolveDirLen(sub); ok {
			return d, len(sub) > k, true
		}
	}
	return "", false, false
}

// resolveRel resolves a relative reference of a source in directory dir.
func (x *CardIndex) resolveRel(dir, run string) (string, bool) {
	var segs []string
	up := 0
	if strings.Contains(run, "/") {
		for _, s := range strings.Split(run, "/") {
			switch s {
			case "..":
				up++
			case ".", "":
			default:
				segs = append(segs, s)
			}
		}
	} else {
		n := 0
		for n < len(run) && run[n] == '.' {
			n++
		}
		up = n - 1
		segs = strings.Split(run[n:], ".")
	}
	cur := dir
	for ; up > 0; up-- {
		if cur == "" {
			return "", false
		}
		cur, _ = splitName(cur)
	}
	d, ok := x.descend(cur, segs)
	return d, ok && d != ""
}

// descend follows path elements down from the directory cur: an element that is a sub-directory is entered, one that names a source of cur (a module or a file) ends
// the path at cur; the rest is a path that holds no stored sources (returned as it is).
func (x *CardIndex) descend(cur string, segs []string) (string, bool) {
	for i, s := range segs {
		if s == "" {
			break
		}
		child := s
		if cur != "" {
			child = cur + "/" + s
		}
		if _, ok := x.dirs[child]; ok {
			cur = child
			continue
		}
		if x.hasStem(cur, s) || i == len(segs)-1 && fileName(s) && cur != "" { // a module or a file of cur: the directory is cur
			return cur, true
		}
		return child + joinRest(segs[i+1:]), cur != "" || len(segs) > 1
	}
	return cur, true
}

// fileName: "name.ext" with a short alphanumeric extension.
func fileName(s string) bool {
	i := strings.LastIndexByte(s, '.')
	if i <= 0 || len(s)-i-1 < 1 || len(s)-i-1 > 5 {
		return false
	}
	for k := i + 1; k < len(s); k++ {
		if c := s[k]; !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9') {
			return false
		}
	}
	return true
}

func joinRest(segs []string) string {
	if len(segs) == 0 {
		return ""
	}
	return "/" + strings.Join(segs, "/")
}

// hasStem reports whether the directory has a source whose name, without extension, is s (also without its extension).
func (x *CardIndex) hasStem(dir, s string) bool {
	d := x.dirs[dir]
	if d == nil {
		return false
	}
	want := strings.ToLower(s)
	if i := strings.IndexByte(want, '.'); i > 0 {
		want = want[:i]
	}
	for _, id := range d.srcs {
		if _, st := stemOf(x.srcs[id].Name); st == want {
			return true
		}
	}
	return false
}

func containsStr(l []string, s string) bool {
	for _, e := range l {
		if e == s {
			return true
		}
	}
	return false
}

// TermHit is a source that holds a term, with its count of the term.
type TermHit struct {
	Name   string
	TF     int // occurrences
	Bare   int // of them without a qualifier in front ("Name" rather than "pkg.Name")
	Lead   int // of them as the first word of a line
	Tokens int64
}

// Where ranks the live sources by how central the term is to them: the source that uses a rare name most is where it is defined (ties: the shorter source).
func (x *CardIndex) Where(term string, live func(string) bool, k int) []TermHit {
	out := x.Mentions(term, live)
	if k > 0 && len(out) > k {
		out = out[:k]
	}
	return out
}

// Mentions lists every live source whose term table holds the word, most uses first.
func (x *CardIndex) Mentions(term string, live func(string) bool) []TermHit {
	x.mu.RLock()
	defer x.mu.RUnlock()
	var out []TermHit
	for _, p := range x.post[TermHash(term)] {
		if p.gen != x.gen[p.src] || !x.liveSrc(p.src, live) {
			continue
		}
		c := x.srcs[p.src]
		out = append(out, TermHit{c.Name, int(p.tf), int(p.tf) - int(p.q), int(p.l), c.Tokens})
	}
	return RankHits(out)
}

// RankHits orders term hits (possibly of several scopes): Better, then the primary file of a family first.
func RankHits(out []TermHit) []TermHit {
	sort.SliceStable(out, func(i, j int) bool { return out[i].Better(out[j]) })
	return primaryFirst(out)
}

// stemOf is the name of a source without directory and extension.
func stemOf(name string) (dir, stem string) {
	dir, base := splitName(name)
	if i := strings.IndexByte(base, '.'); i > 0 {
		base = base[:i]
	}
	return dir, strings.ToLower(base)
}

// primaryFirst puts a source in front of the sources of the same directory whose name extends its name ("gate" before "gate_test", "gate_windows", "gate.review"): a
// file derived from another (its tests, its variants for a platform) uses the names of the file it derives from heavily, but does not own them.
func primaryFirst(hits []TermHit) []TermHit {
	for changed, n := true, 0; changed && n < len(hits); n++ {
		changed = false
		for i := 0; i < len(hits); i++ {
			di, si := stemOf(hits[i].Name)
			for j := i + 1; j < len(hits); j++ {
				dj, sj := stemOf(hits[j].Name)
				if dj == di && sj != si && strings.HasPrefix(si, sj) {
					h := hits[j]
					copy(hits[i+1:j+1], hits[i:j])
					hits[i] = h
					changed = true
					break
				}
			}
		}
	}
	return hits
}

// Better orders term hits: the source that holds the name as the first word of a line (the declaration with its doc comment, the heading of an entry), then the one that
// uses it without a qualifier most (at home), then by count, then the shorter source.
func (h TermHit) Better(o TermHit) bool {
	if (h.Lead > 0) != (o.Lead > 0) {
		return h.Lead > 0
	}
	if h.Bare != o.Bare {
		return h.Bare > o.Bare
	}
	if h.TF != o.TF {
		return h.TF > o.TF
	}
	if h.Tokens != o.Tokens {
		return h.Tokens < o.Tokens
	}
	return h.Name < o.Name
}

// TermDF is the number of live sources whose term table holds the word.
func (x *CardIndex) TermDF(term string, live func(string) bool) int {
	return len(x.Mentions(term, live))
}

// TitleHit is a source whose head matches a query.
type TitleHit struct {
	Name  string
	Head  string  // the head line that matched best
	Score float64 // exact match of a whole head line = 1000+
}

// normWords is the comparison form of a title: its words in lower case, joined by single spaces.
func normWords(s string) string { return strings.Join(lowerWords(s), " ") }

// Titles finds the sources whose first lines match the query (a title, a few words of it): an exact match of a whole head line first, then a head line that
// contains the query, then the overlap of rare words.
func (x *CardIndex) Titles(q string, live func(string) bool, k int) []TitleHit {
	x.mu.RLock()
	defer x.mu.RUnlock()
	qw := lowerWords(q)
	if len(qw) == 0 {
		return nil
	}
	qn := strings.Join(qw, " ")
	cand := map[int32]float64{}
	n := float64(len(x.srcs))
	seen := map[string]bool{}
	for _, w := range qw {
		if seen[w] {
			continue
		}
		seen[w] = true
		ids := x.head[w]
		if len(ids) == 0 {
			continue
		}
		idf := math.Log(1 + n/float64(len(ids)))
		for _, id := range ids {
			cand[id] += idf
		}
	}
	var out []TitleHit
	for id, sc := range cand {
		if !x.liveSrc(id, live) {
			continue
		}
		best, line := sc, ""
		for _, h := range x.srcs[id].Head {
			hn := normWords(h)
			switch {
			case hn == qn:
				if 1000+sc > best {
					best, line = 1000+sc, h
				}
			case strings.Contains(hn, qn):
				if 100+sc > best {
					best, line = 100+sc, h
				}
			}
		}
		if line == "" && len(x.srcs[id].Head) > 0 {
			line = x.srcs[id].Head[0]
		}
		out = append(out, TitleHit{x.srcs[id].Name, line, best})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Score != out[j].Score {
			return out[i].Score > out[j].Score
		}
		return out[i].Name < out[j].Name
	})
	if k > 0 && len(out) > k {
		out = out[:k]
	}
	return out
}

// Card returns the card of a live source.
func (x *CardIndex) Card(name string, live func(string) bool) (*SourceCard, bool) {
	x.mu.RLock()
	defer x.mu.RUnlock()
	id, ok := x.byName[name]
	if !ok || !x.liveSrc(id, live) {
		return nil, false
	}
	return x.srcs[id], true
}

// Totals are the counters of all live sources.
type Totals struct {
	Sources int
	Tokens  int64
	Bytes   int64
	Lines   int64
	FirstMs int64
	LastMs  int64
}

// Totals sums the live sources.
func (x *CardIndex) Totals(live func(string) bool) Totals {
	x.mu.RLock()
	defer x.mu.RUnlock()
	var t Totals
	for id, c := range x.srcs {
		if !x.liveSrc(int32(id), live) {
			continue
		}
		t.Sources++
		t.Tokens += c.Tokens
		t.Bytes += c.Bytes
		t.Lines += c.Lines
		if c.TimeMs > 0 {
			if t.FirstMs == 0 || c.TimeMs < t.FirstMs {
				t.FirstMs = c.TimeMs
			}
			t.LastMs = max(t.LastMs, c.TimeMs)
		}
	}
	return t
}

// headLines are the lines that carry the title of a text: its first non-empty lines and the first lines near the top that stand alone between blank lines
// (a heading that follows a preface, a block quote or a front matter). Found from layout alone.
func headLines(text string) []string {
	var out []string
	seen := map[string]bool{}
	add := func(ln string) {
		if ln = cutRunes(strings.TrimSpace(ln), cardHeadLen); ln != "" && !seen[ln] {
			seen[ln] = true
			out = append(out, ln)
		}
	}
	lines := strings.SplitN(text, "\n", cardHeadScan+1)
	if len(lines) > cardHeadScan {
		lines = lines[:cardHeadScan]
	}
	first, alone := 0, 0
	for i, ln := range lines {
		t := strings.TrimSpace(ln)
		if t == "" {
			continue
		}
		if first < cardMaxHead {
			first++
			add(t)
			continue
		}
		prevBlank := i == 0 || strings.TrimSpace(lines[i-1]) == ""
		nextBlank := i+1 < len(lines) && strings.TrimSpace(lines[i+1]) == ""
		if prevBlank && nextBlank && len(t) <= cardHeadLen && alone < cardMaxAlone {
			alone++
			add(t)
		}
	}
	return out
}
