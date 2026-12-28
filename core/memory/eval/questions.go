package eval

import (
	"fmt"
	"math/rand"
	"regexp"
	"sort"
	"strings"
)

// Q is one evaluation question with machine-checkable truth.
type Q struct {
	ID   string            `json:"id"`
	Kind string            `json:"kind"`
	Text string            `json:"text"`
	Gold []string          `json:"gold"` // accepted answers
	Mode string            `json:"mode"` // any (one gold item, path/word boundary aware) | num (a number in the answer equals a gold number) | frac (score = share of gold items named)
	Need []string          `json:"need,omitempty"`
	Meta map[string]string `json:"meta,omitempty"`
}

var numRE = regexp.MustCompile(`\d[\d,]*\.?\d*`)

func normNum(s string) string {
	s = strings.ReplaceAll(s, ",", "")
	s = strings.TrimRight(s, ".")
	return s
}

// hasWord: s contains g at a boundary (the next rune is not a name/path character), case-insensitive.
func hasWord(s, g string) bool {
	s, g = strings.ToLower(s), strings.ToLower(g)
	for i := 0; ; {
		j := strings.Index(s[i:], g)
		if j < 0 {
			return false
		}
		e := i + j + len(g)
		okL := i+j == 0 || !isNameRune(s[i+j-1])
		okR := e >= len(s) || !isNameRune(s[e])
		if okL && okR {
			return true
		}
		i = i + j + 1
	}
}

func isNameRune(b byte) bool {
	return b >= 'a' && b <= 'z' || b >= '0' && b <= '9' || b == '_' || b == '/'
}

// Score is 1 for a correct answer, 0 for a wrong one (frac mode: the share of gold items named).
func (q Q) Score(answer string) float64 {
	switch q.Mode {
	case "num":
		for _, m := range numRE.FindAllString(answer, -1) {
			for _, g := range q.Gold {
				if normNum(m) == normNum(g) {
					return 1
				}
			}
		}
		return 0
	case "frac":
		n := 0
		for _, g := range q.Gold {
			if hasWord(answer, g) {
				n++
			}
		}
		return float64(n) / float64(max(1, len(q.Gold)))
	case "dir":
		for _, g := range q.Gold {
			if hasDir(answer, g) {
				return 1
			}
		}
		return 0
	default:
		for _, g := range q.Gold {
			if hasWord(answer, g) {
				return 1
			}
		}
		return 0
	}
}

// Para is a real paragraph of a real document.
type Para struct {
	Doc  string
	Idx  int
	Text string
}

// Paragraphs splits documents into prose paragraphs (no code fences, tables or one-line headings).
func Paragraphs(docs []*Doc, minWords, maxWords int) []Para {
	var out []Para
	for _, d := range docs {
		inFence := false
		var cur []string
		idx := 0
		flush := func() {
			t := strings.TrimSpace(strings.Join(cur, " "))
			cur = nil
			if w := len(strings.Fields(t)); w >= minWords && w <= maxWords {
				out = append(out, Para{d.Rel, idx, t})
				idx++
			}
		}
		for _, ln := range strings.Split(d.Text, "\n") {
			ln = strings.TrimRight(ln, "\r")
			if strings.HasPrefix(strings.TrimSpace(ln), "```") {
				inFence = !inFence
				flush()
				continue
			}
			t := strings.TrimSpace(ln)
			if inFence || strings.HasPrefix(t, "|") || strings.HasPrefix(t, "#") || strings.HasPrefix(t, "---") {
				flush()
				continue
			}
			if t == "" {
				flush()
				continue
			}
			cur = append(cur, t)
		}
		flush()
	}
	return out
}

var sentSplit = regexp.MustCompile(`([.!?])\s+([A-Z(\x60*])`)

// Sentences splits a paragraph at sentence ends.
func Sentences(p string) []string {
	var out []string
	last := 0
	for _, m := range sentSplit.FindAllStringSubmatchIndex(p, -1) {
		out = append(out, strings.TrimSpace(p[last:m[3]]))
		last = m[4]
	}
	out = append(out, strings.TrimSpace(p[last:]))
	return out
}

var factNum = regexp.MustCompile(`\b\d[\d,]*(?:\.\d+)?\b`)

// FactQuestions derives cloze questions from real sentences: the sentence (10..45 words) holds a number of >= 2 digits that is masked;
// the masked sentence must be unique in the corpus (so the truth is unambiguous). Only the question template is fabricated.
// paras restricts the sentences that may be asked (e.g. those present in a stream of a given size); all is the uniqueness universe.
func FactQuestions(paras, all []Para, n int, seed int64) []Q {
	keyOf := func(s string, m []int) string {
		return strings.ToLower(s[:m[0]] + "_" + s[m[1]:])
	}
	count := map[string]int{}
	for _, p := range all {
		for _, s := range Sentences(p.Text) {
			for _, m := range factNum.FindAllStringIndex(s, -1) {
				count[keyOf(s, m)]++
			}
		}
	}
	type cand struct {
		q Q
		p Para
	}
	var cands []cand
	for _, p := range paras {
		for _, s := range Sentences(p.Text) {
			w := len(strings.Fields(s))
			if w < 10 || w > 45 || strings.ContainsAny(s, "`|") {
				continue
			}
			for _, m := range factNum.FindAllStringIndex(s, -1) {
				num := s[m[0]:m[1]]
				if len(strings.TrimLeft(strings.ReplaceAll(num, ",", ""), "0")) < 2 || count[keyOf(s, m)] != 1 {
					continue
				}
				masked := s[:m[0]] + "___" + s[m[1]:]
				q := Q{Kind: "fact", Mode: "num", Gold: []string{normNum(num)}, Need: []string{p.Doc},
					Text: fmt.Sprintf("One of my stored notes contains this sentence with a number blanked out: \"%s\" Which number belongs in place of ___? Answer with the number only.", masked),
					Meta: map[string]string{"doc": p.Doc, "sentence": s}}
				cands = append(cands, cand{q, p})
				break
			}
		}
	}
	rng := rand.New(rand.NewSource(seed)) // #nosec G404 -- seeded so that a run can be repeated, not security
	rng.Shuffle(len(cands), func(i, j int) { cands[i], cands[j] = cands[j], cands[i] })
	var out []Q
	seenDoc := map[string]int{}
	for _, c := range cands {
		if len(out) >= n {
			break
		}
		if seenDoc[c.p.Doc] >= max(2, n/6) { // spread over documents
			continue
		}
		seenDoc[c.p.Doc]++
		c.q.ID = fmt.Sprintf("fact-%d", len(out))
		out = append(out, c.q)
	}
	return out
}

// OverviewQuestions builds structure questions with truth from go/ast, the import graph, the file tree and the markdown headings.
// Fabricated: the question wording only.
func OverviewQuestions(r *Repo, perKind int, seed int64) []Q {
	rng := rand.New(rand.NewSource(seed)) // #nosec G404 -- seeded so that a run can be repeated, not security
	var qs []Q
	add := func(q Q) {
		q.ID = fmt.Sprintf("%s-%d", q.Kind, len(qs))
		qs = append(qs, q)
	}
	// define: unique, non-trivial function names
	var funcs []*Decl
	for _, f := range r.Go {
		for _, d := range f.Decls {
			if d.Kind == "func" && d.Recv == "" && len(d.Name) >= 8 && len(r.ByName[d.Name]) == 1 && ast_exported(d.Name) {
				funcs = append(funcs, d)
			}
		}
	}
	sort.Slice(funcs, func(i, j int) bool { return funcs[i].File+funcs[i].Name < funcs[j].File+funcs[j].Name })
	rng.Shuffle(len(funcs), func(i, j int) { funcs[i], funcs[j] = funcs[j], funcs[i] })
	for i := 0; i < perKind && i < len(funcs); i++ {
		d := funcs[i]
		add(Q{Kind: "define", Text: fmt.Sprintf("In which directory of the project is the function %s defined? Give the directory path.", d.Name),
			Gold: []string{d.Dir}, Mode: "dir", Need: []string{d.File}})
	}
	// callers
	cs := r.Callers()
	var callees []*Decl
	for d, c := range cs {
		if len(c) >= 1 && len(c) <= 6 && len(d.Name) >= 8 && ast_exported(d.Name) {
			callees = append(callees, d)
		}
	}
	sort.Slice(callees, func(i, j int) bool { return callees[i].File+callees[i].Name < callees[j].File+callees[j].Name })
	rng.Shuffle(len(callees), func(i, j int) { callees[i], callees[j] = callees[j], callees[i] })
	nc := 0
	for _, d := range callees {
		if nc >= perKind {
			break
		}
		var names, need []string
		need = append(need, d.File)
		for _, c := range cs[d] {
			if len(c.Name) >= 6 && len(r.ByName[c.Name]) == 1 {
				names = append(names, c.Name)
			}
			need = append(need, c.File)
		}
		if len(names) == 0 {
			continue
		}
		nc++
		add(Q{Kind: "callers", Text: fmt.Sprintf("Name a function in the project that calls %s.", d.Name), Gold: names, Mode: "any", Need: need})
	}
	// deps (import graph)
	dirs := r.Dirs()
	imp := r.DirImports()
	var dl []string
	for d, im := range imp {
		if len(dirs[d]) >= 2 && len(im) >= 1 && len(im) <= 8 {
			dl = append(dl, d)
		}
	}
	sort.Strings(dl)
	rng.Shuffle(len(dl), func(i, j int) { dl[i], dl[j] = dl[j], dl[i] })
	for i := 0; i < perKind && i < len(dl); i++ {
		d := dl[i]
		var need []string
		for _, f := range dirs[d] {
			need = append(need, f.Rel)
		}
		add(Q{Kind: "deps", Text: fmt.Sprintf("Name one other package (directory) of this project that the package in directory %s imports.", d), Gold: imp[d], Mode: "dir", Need: need})
	}
	// size (numeric overview)
	var sl []string
	for d, fs := range dirs {
		if len(fs) >= 3 && len(fs) <= 40 {
			sl = append(sl, d)
		}
	}
	sort.Strings(sl)
	rng.Shuffle(len(sl), func(i, j int) { sl[i], sl[j] = sl[j], sl[i] })
	for i := 0; i < perKind && i < len(sl); i++ {
		d := sl[i]
		var need []string
		for _, f := range dirs[d] {
			need = append(need, f.Rel)
		}
		add(Q{Kind: "size", Text: fmt.Sprintf("How many non-test Go source files does the directory %s contain (not counting subdirectories)? Answer with the number.", d),
			Gold: []string{fmt.Sprint(len(dirs[d]))}, Mode: "num", Need: need})
	}
	// documents: topic -> doc, term -> doc
	df := map[string]map[string]int{}
	for _, d := range r.Docs {
		for _, w := range words(d.Text, 8) {
			if df[w] == nil {
				df[w] = map[string]int{}
			}
			df[w][d.Rel]++
		}
	}
	title := map[string]int{}
	for _, d := range r.Docs {
		if len(d.Sections) > 0 {
			title[strings.ToLower(d.Sections[0].Head)]++
		}
	}
	var docs []*Doc
	docs = append(docs, r.Docs...)
	rng.Shuffle(len(docs), func(i, j int) { docs[i], docs[j] = docs[j], docs[i] })
	nt, nw := 0, 0
	for _, d := range docs {
		base := d.Rel[strings.LastIndex(d.Rel, "/")+1:]
		if len(d.Sections) > 0 && title[strings.ToLower(d.Sections[0].Head)] == 1 && len(strings.Fields(d.Sections[0].Head)) >= 3 && nt < perKind {
			add(Q{Kind: "doc-of-title", Text: fmt.Sprintf("Which stored document has the title %q? Answer with the file name.", d.Sections[0].Head), Gold: []string{base}, Mode: "any", Need: []string{d.Rel}})
			nt++
			continue
		}
		if nw < perKind {
			var rare []string
			for w, m := range df {
				if len(m) == 1 && m[d.Rel] >= 3 && len(w) >= 9 {
					rare = append(rare, w)
				}
			}
			if len(rare) > 0 {
				sort.Strings(rare)
				w := rare[rng.Intn(len(rare))]
				add(Q{Kind: "term-doc", Text: fmt.Sprintf("Which stored document discusses %q? Answer with the file name.", w), Gold: []string{base}, Mode: "any", Need: []string{d.Rel}})
				nw++
			}
		}
	}
	return qs
}

func ast_exported(n string) bool { return n != "" && n[0] >= 'A' && n[0] <= 'Z' }

// words returns every occurrence of the lower-cased words of t with at least
// minLen letters, repeats included: the term-doc questions count how often one
// document uses a term.
func words(t string, minLen int) []string {
	var out []string
	for _, w := range strings.FieldsFunc(strings.ToLower(t), func(r rune) bool { return !(r >= 'a' && r <= 'z') }) {
		if len(w) >= minLen {
			out = append(out, w)
		}
	}
	return out
}

// hasDir: the directory g is named, either alone or as the directory of a file path (g/file.go) -- but not as the prefix of a deeper directory.
func hasDir(s, g string) bool {
	s, g = strings.ToLower(s), strings.ToLower(g)
	for i := 0; ; {
		j := strings.Index(s[i:], g)
		if j < 0 {
			return false
		}
		st, e := i+j, i+j+len(g)
		if st == 0 || !isNameRune(s[st-1]) {
			if e >= len(s) || !isNameRune(s[e]) {
				return true
			}
			if s[e] == '/' {
				rest := s[e+1:]
				if k := strings.IndexAny(rest, " \t\n\"'`),;:"); k >= 0 {
					rest = rest[:k]
				}
				if !strings.Contains(rest, "/") && strings.Contains(rest, ".") {
					return true
				}
			}
		}
		i = st + 1
	}
}
