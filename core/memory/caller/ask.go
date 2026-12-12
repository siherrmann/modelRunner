package caller

import (
	"fmt"
	"path"
	"sort"
	"strings"
	"time"

	"github.com/siherrmann/modelrunner/core/memory/store"
)

// ask.go (W9): the question cards. Some questions ask for an aggregate over many sources -- "how many files are in D", "which other directories does D refer to",
// "which document has the title T", "where is X defined", "which file has the test of F" -- and no single retrieved excerpt holds the answer. The write side
// keeps the source cards (store/cards.go: counts, first lines, path-like mentions, salient words); this file recognises WHAT a question asks and WHICH stored
// things it names, from the shape of the question alone (key words and the form of the words: a path, a file name, a quoted title, an identifier), and renders the
// exact aggregates for those things as a few lines of text in front of the excerpts. No model is involved and nothing here knows a language, a repository layout or a
// file name: the same cards answer for code, documents and notes. The model only has to copy what the card says.

// cardSource is what the cards need of the cards of one scope (store.CardView).
type cardSource interface {
	Dir(p string) (store.DirInfo, bool)
	ResolveDir(ref string) (string, bool)
	ResolveSource(ref string) []string
	Named(stem string, limit int) []string
	Out(p string) []store.DirRefCount
	Where(term string, k int) []store.TermHit
	Mentions(term string) []store.TermHit
	TermDF(term string) int
	Titles(q string, k int) []store.TitleHit
	Card(name string) (*store.SourceCard, bool)
}

// ask is what a question wants and names.
type ask struct {
	count, size, deps, where, title, callers, when bool
	paths                                          []string // path-like words (contain "/")
	files                                          []string // file-name-like words ("name.ext")
	words                                          []string // plain words (candidates for a one-element directory name)
	idents                                         []string // identifier-like words
	quoted                                         []string // quoted phrases of several words (titles)
	text                                           string
}

func has(q string, keys ...string) bool {
	for _, k := range keys {
		if strings.Contains(q, k) {
			return true
		}
	}
	return false
}

const trimSet = " \t\r\n.,;:!?()[]{}<>\"'`“”‘’*"

func identLike(w string) bool {
	if len(w) < 6 {
		return false
	}
	inner := false
	for i := 1; i < len(w); i++ {
		c := w[i]
		if c >= 'A' && c <= 'Z' || c == '_' || c >= '0' && c <= '9' {
			inner = true
			break
		}
	}
	return inner || len(w) >= 12
}

// parseAsk reads the shape of a question.
func parseAsk(q string) ask {
	a := ask{text: q}
	l := strings.ToLower(q)
	a.count = has(l, "how many", "number of", "count ", "wie viele", "anzahl")
	a.size = has(l, " size", "how big", "how large", "how long", "lines", "bytes", "größe", "groesse", "umfang")
	a.deps = has(l, "import", "depend", "requir", "relies on", "refer", "mention", "abhäng", "abhaeng", "braucht", "nutzt", "verwendet", "uses ", " use ", "links to")
	a.where = has(l, "defin", "declar", "implement", "where is", "where are", "where does", "where do", "located", "which file", "which directory", "which package", "which folder", "which module",
		"wo ist", "wo wird", "welche datei", "welches verzeichnis", "welches paket", "lives in", "belongs to", "gehoert", "gehört", "open the file", "show me the file", "side panel")
	a.title = has(l, "title", "titled", "called", "named", "heading", "headline", "which document", "which stored document", "which note", "which text", "welches dokument", "titel", "heißt", "heisst", "file name")
	a.callers = has(l, " call", "caller", "invoke", "used by", "who uses", "aufruf")
	a.when = has(l, "when ", "how often", "first time", "last time", "wann", "how long ago", "since ", "history", "timeline", "per month", "per week", "over time", "verlauf", "seit ")
	// quoted phrases
	for _, pair := range [][2]string{{"\"", "\""}, {"“", "”"}, {"`", "`"}} {
		rest := q
		for {
			i := strings.Index(rest, pair[0])
			if i < 0 {
				break
			}
			rest = rest[i+len(pair[0]):]
			j := strings.Index(rest, pair[1])
			if j < 0 {
				break
			}
			if p := strings.TrimSpace(rest[:j]); len(p) >= 4 && len(p) <= 240 {
				if strings.ContainsAny(p, " \t") {
					a.quoted = append(a.quoted, p)
				}
			}
			rest = rest[j+len(pair[1]):]
		}
	}
	seen := map[string]bool{}
	inQuote := strings.ToLower(strings.Join(a.quoted, " "))
	fields := strings.Fields(q)
	for i, f := range fields {
		w := strings.Trim(f, trimSet)
		if w == "" || seen[w] {
			continue
		}
		seen[w] = true
		if len(a.quoted) > 0 && strings.Contains(inQuote, strings.ToLower(w)) {
			continue // a word of a quoted title is not a name to look up
		}
		switch {
		case strings.Contains(w, "/") && len(w) >= 3:
			a.paths = append(a.paths, w)
		case strings.Contains(w, ".") && !strings.HasSuffix(w, ".") && strings.IndexByte(w, '.') > 0 && len(w) >= 3 && fileLike(w):
			a.files = append(a.files, w)
		default:
			a.words = append(a.words, w)
			if identLike(w) || i > 0 && len(w) >= 6 && (w[0] >= 'A' && w[0] <= 'Z' || roleWord(strings.ToLower(strings.Trim(fields[i-1], trimSet)))) {
				a.idents = append(a.idents, w)
			}
		}
	}
	return a
}

// roleWord: a word that says the next word is the name of something ("the function X", "the type X").
func roleWord(w string) bool {
	switch w {
	case "function", "method", "class", "type", "struct", "interface", "variable", "symbol", "identifier", "constant", "module", "funktion", "klasse", "methode", "typ":
		return true
	}
	return false
}

// fileLike: "name.ext" with a short alphanumeric extension.
func fileLike(w string) bool {
	i := strings.LastIndexByte(w, '.')
	ext := w[i+1:]
	if len(ext) < 1 || len(ext) > 6 {
		return false
	}
	for k := 0; k < len(ext); k++ {
		c := ext[k]
		if !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9') {
			return false
		}
	}
	return true
}

// cardLimits bound the card (the model reads it in front of the excerpts).
const (
	cardFiles = 40 // file names listed for a directory
	cardOut   = 6  // directories listed as referred to
	cardHits  = 5  // sources listed for a term
)

// QuestionCards renders the aggregates the question asks for (see the file comment), "" when it asks for none or names nothing the cards know.
func (c *Caller) QuestionCards(v View, q string) string {
	if strings.TrimSpace(q) == "" {
		return ""
	}
	var srcs []cardSource
	for _, pm := range []*store.Memory{v.Mem.Global(), v.UserMem} {
		if pm == nil {
			continue
		}
		sn := pm.LexView()
		defer sn.Close()
		if cv := sn.Cards(); cv != nil {
			srcs = append(srcs, cv)
		}
	}
	for _, g := range v.GroupSides() {
		sn := g.LexView()
		defer sn.Close()
		if cv := sn.Cards(); cv != nil {
			srcs = append(srcs, cv)
		}
	}
	return renderCards(srcs, parseAsk(q)) + StreamCards(v.Stream, q)
}

// CardsFor renders the question cards over the card views of some scopes (QuestionCards opens the views of a View).
func CardsFor(views []*store.CardView, q string) string {
	var srcs []cardSource
	for _, v := range views {
		if v != nil {
			srcs = append(srcs, v)
		}
	}
	return renderCards(srcs, parseAsk(q))
}

func renderCards(srcs []cardSource, a ask) string {
	var out []string
	add := func(s string) { out = append(out, s) }
	usedDir := map[string]bool{}
	usedSrc := map[string]bool{}
	// directories named by a path, or by a one-element name that is a directory of its own
	var dirs []string
	var dirSrc []cardSource
	for _, ref := range append(append([]string(nil), a.paths...), a.words...) {
		for _, s := range srcs {
			if d, ok := s.ResolveDir(ref); ok && !usedDir[d] {
				if !strings.Contains(ref, "/") && !dirWord(a, ref) {
					continue
				}
				usedDir[d] = true
				dirs = append(dirs, d)
				dirSrc = append(dirSrc, s)
				break
			}
		}
		if len(dirs) >= 2 {
			break
		}
	}
	for i, d := range dirs {
		if line := dirCard(dirSrc[i], d, a); line != "" {
			add(line)
		}
	}
	// sources named by a path or a file name
	var named []string
	var namedSrc []cardSource
	for _, ref := range append(append([]string(nil), a.paths...), a.files...) {
		for _, s := range srcs {
			if ns := s.ResolveSource(ref); len(ns) > 0 {
				for _, n := range ns {
					if !usedSrc[n] && len(named) < 3 {
						usedSrc[n] = true
						named = append(named, n)
						namedSrc = append(namedSrc, s)
					}
				}
				break
			}
		}
	}
	fits := map[string][]string{}
	for i, n := range named {
		fits[n] = relatedFit(namedSrc[i], n, a)
		if len(fits[n]) > 0 {
			continue // the question asks for another file of the same family: the named file would only be taken for the answer
		}
		if line := sourceCard(namedSrc[i], n, a); line != "" {
			add(line)
		}
	}
	// related files: other sources whose base name contains the stem of a named file (the test of F, the header of F)
	for i, n := range named {
		if fit := fits[n]; len(fit) > 0 {
			add(fmt.Sprintf("The stored file whose name fits the words of the question: %s.", strings.Join(fit, ", ")))
			continue
		}
		if !(a.title || a.where || strings.Contains(strings.ToLower(a.text), "test")) {
			continue
		}
		base := path.Base(n)
		stem := strings.TrimSuffix(base, path.Ext(base))
		if len(stem) < 4 {
			continue
		}
		var rel []string
		for _, m := range namedSrc[i].Named(stem, 12) {
			if m != n {
				rel = append(rel, m)
			}
		}
		for k, m := range rel {
			if k >= 3 {
				break
			}
			if line := sourceCard(namedSrc[i], m, ask{}); line != "" {
				add(line + fmt.Sprintf(" Its name is like %s.", base))
			}
		}
	}
	// identifiers the stores know as rare names
	if a.where || a.callers || a.count || a.deps || a.title {
		for _, id := range rareTerms(srcs, a) {
			if line := termCard(srcs, id, a); line != "" {
				add(line)
			}
		}
	}
	// quoted titles
	if len(a.quoted) > 0 {
		for _, qt := range a.quoted {
			if line := titleCard(srcs, qt); line != "" {
				add(line)
			}
		}
	}
	if len(out) == 0 {
		return ""
	}
	return "Exact facts from the memory's index of the stored sources (counts are exact, names can be copied):\n" + strings.Join(out, "\n") + "\n"
}

// dirWord: a one-element word names a directory only when the question speaks of one (a directory/package/folder/module word, or a count/size/imports question).
func dirWord(a ask, w string) bool {
	if len(w) < 3 {
		return false
	}
	l := strings.ToLower(a.text)
	return has(l, "director", "folder", "package", "module", "verzeichnis", "ordner", "paket") || a.count || a.deps
}

func dirCard(s cardSource, d string, a ask) string {
	in, ok := s.Dir(d)
	if !ok {
		return ""
	}
	var sb strings.Builder
	fmt.Fprintf(&sb, "Directory %s: %d files directly in it (not counting subdirectories)", d, len(in.Files))
	if len(in.Files) > 0 {
		var ex []string
		for _, e := range sortedKeys(in.Exts) {
			n := in.Exts[e]
			if e == "" {
				e = "(no extension)"
			}
			ex = append(ex, fmt.Sprintf("%s %d", e, n))
		}
		fmt.Fprintf(&sb, " (by type: %s)", strings.Join(ex, ", "))
	}
	fmt.Fprintf(&sb, "; %d subdirectories; %d files in the whole subtree.", len(in.SubDirs), in.Subtree)
	if a.size || a.count || len(in.Files) > 0 && in.Bytes > 0 {
		if in.Bytes > 0 {
			fmt.Fprintf(&sb, " Direct files together: %d bytes, %d lines, %d tokens.", in.Bytes, in.Lines, in.Tokens)
		} else {
			fmt.Fprintf(&sb, " Direct files together: %d tokens.", in.Tokens)
		}
	}
	if a.when && in.FirstMs > 0 {
		fmt.Fprintf(&sb, " Written %s to %s.", stamp(in.FirstMs), stamp(in.LastMs))
	}
	if len(in.Files) > 0 && len(in.Files) <= cardFiles {
		fmt.Fprintf(&sb, "\nFiles directly in %s: %s.", d, strings.Join(in.Files, ", "))
	}
	if !(a.count || a.size) { // W17: default OFF (store.CardSymbols)
		sb.WriteString(dirSymbolLine(s, d))
	}
	if len(in.SubDirs) > 0 && len(in.SubDirs) <= 12 && (a.count || a.size) {
		var ss []string
		for _, sd := range in.SubDirs {
			ss = append(ss, fmt.Sprintf("%s (%d)", sd.Path, sd.Files))
		}
		fmt.Fprintf(&sb, "\nSubdirectories of %s (files in subtree): %s.", d, strings.Join(ss, ", "))
	}
	if a.deps || !(a.count || a.size || a.where || a.title) {
		refs := s.Out(d)
		if len(refs) > cardOut {
			refs = refs[:cardOut]
		}
		if len(refs) > 0 {
			var rs []string
			for _, r := range refs {
				rs = append(rs, fmt.Sprintf("%s (named by %d files)", r.Dir, r.Files))
			}
			fmt.Fprintf(&sb, "\nThe files of %s name these other directories of the project, most files first (imports and dependencies): %s.", d, strings.Join(rs, ", "))
		}
	}
	return sb.String()
}

func sourceCard(s cardSource, name string, a ask) string {
	c, ok := s.Card(name)
	if !ok {
		return ""
	}
	var sb strings.Builder
	fmt.Fprintf(&sb, "File %s (file name %s): %d tokens", name, path.Base(name), c.Tokens)
	if c.Bytes > 0 {
		fmt.Fprintf(&sb, ", %d bytes, %d lines", c.Bytes, c.Lines)
	}
	if a.when && c.TimeMs > 0 {
		fmt.Fprintf(&sb, ", written %s", stamp(c.TimeMs))
	}
	sb.WriteString(".")
	if len(c.Head) > 0 && (a.title || !a.deps) {
		fmt.Fprintf(&sb, " It begins: %q.", c.Head[0])
	}
	if a.deps {
		if d, _ := splitDir(name); d != "" {
			if refs := s.Out(d); len(refs) > 0 {
				var rs []string
				for i, r := range refs {
					if i >= cardOut {
						break
					}
					rs = append(rs, r.Dir)
				}
				fmt.Fprintf(&sb, " The directory %s names: %s.", d, strings.Join(rs, ", "))
			}
		}
	}
	return sb.String()
}

func splitDir(name string) (dir, base string) {
	if i := strings.LastIndexByte(name, '/'); i >= 0 {
		return name[:i], name[i+1:]
	}
	return "", name
}

// rareTerms picks the identifier-like words of the question that the cards know as rare names (in at most a dozen sources), rarest first.
func rareTerms(srcs []cardSource, a ask) []string {
	type td struct {
		w  string
		df int
	}
	var cand []td
	seen := map[string]bool{}
	for _, w := range a.idents {
		if seen[w] {
			continue
		}
		seen[w] = true
		df := 0
		for _, s := range srcs {
			df += s.TermDF(w)
		}
		if df >= 1 && df <= 60 {
			cand = append(cand, td{w, df})
		}
	}
	// a single quoted word is a term as well
	for _, w := range a.words {
		if seen[w] || len(w) < 6 || !strings.Contains(a.text, "\""+w+"\"") && !strings.Contains(a.text, "`"+w+"`") {
			continue
		}
		seen[w] = true
		df := 0
		for _, s := range srcs {
			df += s.TermDF(w)
		}
		if df >= 1 && df <= 60 {
			cand = append(cand, td{w, df})
		}
	}
	sort.SliceStable(cand, func(i, j int) bool { return cand[i].df < cand[j].df })
	var out []string
	for i, x := range cand {
		if i >= 2 {
			break
		}
		out = append(out, x.w)
	}
	return out
}

func termCard(srcs []cardSource, term string, a ask) string {
	var all []store.TermHit
	for _, s := range srcs {
		all = append(all, s.Mentions(term)...)
	}
	if len(all) == 0 {
		return ""
	}
	all = store.RankHits(all)
	var sb strings.Builder
	top := all[0].Name
	dir, _ := splitDir(top)
	if a.where || !(a.callers || a.count) {
		fmt.Fprintf(&sb, "The file that defines %s: %s (most likely; directory %s). ", term, top, dirOrRoot(dir))
	}
	fmt.Fprintf(&sb, "The name %s occurs in %d stored files, most in %s (%d times)", term, len(all), top, all[0].TF)
	var rest []string
	for i, h := range all {
		if i == 0 {
			continue
		}
		if i > cardHits {
			break
		}
		rest = append(rest, fmt.Sprintf("%s (%d)", h.Name, h.TF))
	}
	if len(rest) > 0 {
		fmt.Fprintf(&sb, ", then %s", strings.Join(rest, ", "))
	}
	sb.WriteString(".")
	if sl := symbolLines(srcs, term, a); sl != "" { // W17: default OFF (store.CardSymbols)
		sb.WriteString("\n" + sl)
	}
	if a.where || !(a.callers || a.count) {
		for _, src := range srcs {
			if c := sourceCard(src, top, ask{}); c != "" {
				sb.WriteString("\n" + c)
				break
			}
		}
	}
	return sb.String()
}

func dirOrRoot(d string) string {
	if d == "" {
		return "(top level)"
	}
	return d
}

func titleCard(srcs []cardSource, q string) string {
	for _, s := range srcs {
		hits := s.Titles(q, 3)
		if len(hits) == 0 || hits[0].Score < 100 { // an exact match of a first line, or one that contains the whole phrase
			continue
		}
		var parts []string
		for _, h := range hits {
			if h.Score < 100 {
				break
			}
			_, base := splitDir(h.Name)
			parts = append(parts, base)
		}
		return fmt.Sprintf("The stored document with the title %q has the file name %s.", q, strings.Join(parts, " or "))
	}
	return ""
}

func stamp(ms int64) string { return time.UnixMilli(ms).UTC().Format("2006-01-02") }

func sortedKeys(m map[string]int) []string {
	ks := make([]string, 0, len(m))
	for k := range m {
		ks = append(ks, k)
	}
	sort.Strings(ks)
	return ks
}

// nameFit picks, among files whose name extends the name of the file the question names, those whose extra name parts are words of the question ("gate_test.go" for
// a question for the tests of gate.go: the extra part "test" is a word of the question). Parts are the runs of letters and digits of the base name.
func nameFit(cands []string, base, question string) []string {
	qw := map[string]bool{}
	for _, w := range strings.FieldsFunc(strings.ToLower(question), func(r rune) bool { return !(r >= 'a' && r <= 'z' || r >= '0' && r <= '9') }) {
		qw[w] = true
	}
	stem := strings.ToLower(strings.TrimSuffix(base, path.Ext(base)))
	var out []string
	for _, c := range cands {
		b := strings.ToLower(path.Base(c))
		b = strings.TrimSuffix(b, path.Ext(b))
		if b == stem || !strings.HasPrefix(b, stem) {
			continue
		}
		extra := strings.FieldsFunc(b[len(stem):], func(r rune) bool { return !(r >= 'a' && r <= 'z' || r >= '0' && r <= '9') })
		ok := len(extra) > 0
		for _, e := range extra {
			if !qw[e] {
				ok = false
			}
		}
		if ok {
			out = append(out, c)
		}
	}
	return out
}

// relatedFit finds the files of the family of a named file that the question asks for (see nameFit).
func relatedFit(s cardSource, name string, a ask) []string {
	if !(a.title || a.where || strings.Contains(strings.ToLower(a.text), "test")) {
		return nil
	}
	base := path.Base(name)
	stem := strings.TrimSuffix(base, path.Ext(base))
	if len(stem) < 4 {
		return nil
	}
	var rel []string
	for _, m := range s.Named(stem, 12) {
		if m != name {
			rel = append(rel, m)
		}
	}
	return nameFit(rel, base, a.text)
}
