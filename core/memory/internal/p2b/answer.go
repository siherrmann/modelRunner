package p2b

import (
	"fmt"
	"io"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"strings"

	ev "github.com/siherrmann/modelrunner/core/memory/eval"
	"github.com/siherrmann/modelrunner/core/memory/internal/p2b/layer"
)

// Overview is the part of the structure layer the 150 fixture questions use. The prototype (layer.Layer) and the monoid heads both implement it.
type Overview interface {
	WhereDefined(term string, k int) []layer.Cand
	Mentions(term string) []layer.Cand
	OutRefs(dir string) []layer.DirRef
	GoFiles(dir string) (int, bool)
	TitleSearch(q string, k int) []layer.Cand
}

// protoOverview adapts the prototype.
type protoOverview struct{ *layer.Layer }

func (p protoOverview) GoFiles(dir string) (int, bool) {
	c, ok := p.DirCard(dir)
	if !ok {
		return 0, false
	}
	n := 0
	for _, f := range c.Files {
		if strings.HasSuffix(f, ".go") && !strings.HasSuffix(f, "_test.go") {
			n++
		}
	}
	return n, true
}

type srcFile struct{ rel, text string }

// LoadSources reads the documents and Go files of the answerability corpus exactly as structlayer and the overview suite do: the repository
// (ev.RepoRoot) that dir lies in.
func LoadSources(dir string) ([]srcFile, error) {
	root, err := ev.RepoRoot(dir)
	if err != nil {
		return nil, err
	}
	r, err := ev.LoadRepo(root, ev.RepoDirs, ev.RepoDocs)
	if err != nil {
		return nil, err
	}
	var files []srcFile
	for _, d := range r.Docs {
		files = append(files, srcFile{d.Rel, d.Text})
	}
	for _, g := range r.Go {
		if b, err := os.ReadFile(filepath.Join(r.Root, g.Rel)); err == nil {
			files = append(files, srcFile{g.Rel, string(b)})
		}
	}
	sort.Slice(files, func(i, j int) bool { return files[i].rel < files[j].rel })
	return files, nil
}

func answerable(q ev.Q, have map[string]bool) bool {
	if len(q.Need) == 0 {
		return true
	}
	switch q.Kind {
	case "callers":
		if !have[q.Need[0]] {
			return false
		}
		for _, n := range q.Need[1:] {
			if have[n] {
				return true
			}
		}
		return false
	case "deps":
		for _, n := range q.Need {
			if have[n] {
				return true
			}
		}
		return false
	}
	for _, n := range q.Need {
		if !have[n] {
			return false
		}
	}
	return true
}

func termOf(q ev.Q) string {
	for _, f := range strings.Fields(q.Text) {
		f = strings.Trim(f, "?.,")
		if len(f) >= 6 && f[0] >= 'A' && f[0] <= 'Z' && !strings.Contains(f, "/") && f != "Answer" && f != "Name" && f != "Which" && f != "Give" && f != "Why" {
			return f
		}
	}
	return ""
}

func dirOfQ(q ev.Q) string {
	for _, f := range strings.Fields(q.Text) {
		f = strings.Trim(f, "?.,")
		if strings.Contains(f, "/") || (f == "trainer" || f == "miner") {
			return f
		}
	}
	return ""
}

// evalQ scores one question against an overview (the same rules as the structlayer harness).
func evalQ(L Overview, q ev.Q, text map[string]string) float64 {
	switch q.Kind {
	case "define":
		c := L.WhereDefined(termOf(q), 3)
		if len(c) > 0 && q.Score(c[0].Dir) == 1 {
			return 1
		}
		for _, x := range c {
			if q.Score(x.Dir) == 1 {
				return 0.5
			}
		}
		return 0
	case "callers":
		t := termOf(q)
		ms := L.Mentions(t)
		def := ""
		if c := L.WhereDefined(t, 1); len(c) > 0 {
			def = c[0].Source
		}
		n := 0
		for _, m := range ms {
			if m.Source == def {
				continue
			}
			n++
			if n > 5 {
				break
			}
			tx := text[m.Source]
			i := strings.Index(tx, t)
			if i < 0 {
				continue
			}
			lo := i
			for k := 0; k < 40 && lo > 0; k++ {
				lo = strings.LastIndexByte(tx[:lo], '\n')
				if lo < 0 {
					lo = 0
				}
			}
			if q.Score(tx[lo:min(len(tx), i+len(t))]) == 1 {
				return 1
			}
		}
		return 0
	case "deps":
		refs := L.OutRefs(dirOfQ(q))
		for i, x := range refs {
			if i >= 3 {
				break
			}
			if q.Score(x.Dir) == 1 {
				if i == 0 {
					return 1
				}
				return 0.5
			}
		}
		return 0
	case "size":
		n, ok := L.GoFiles(dirOfQ(q))
		if !ok {
			return 0
		}
		if q.Score(fmt.Sprint(n)) == 1 {
			return 1
		}
		return 0
	case "doc-of-title":
		i := strings.Index(q.Text, "\"")
		j := strings.LastIndex(q.Text, "\"")
		title := ""
		if i >= 0 && j > i {
			title = q.Text[i+1 : j]
		}
		c := L.TitleSearch(title, 1)
		if len(c) > 0 && q.Score(filepath.Base(c[0].Source)) == 1 {
			return 1
		}
		return 0
	}
	return 0
}

// Kinds in report order.
var Kinds = []string{"define", "callers", "deps", "size", "doc-of-title"}

// Score is the per-kind mean over the answerable questions, and the number of questions.
type Score struct {
	Mean map[string]float64
	N    map[string]int
}

// Measure evaluates all answerable questions of the fixture against an overview.
func Measure(L Overview, qs []ev.Q, text map[string]string, have map[string]bool) Score {
	sum, n := map[string]float64{}, map[string]int{}
	for _, q := range qs {
		if !answerable(q, have) {
			continue
		}
		sum[q.Kind] += evalQ(L, q, text)
		n[q.Kind]++
	}
	s := Score{Mean: map[string]float64{}, N: n}
	for k, v := range sum {
		s.Mean[k] = v / float64(n[k])
	}
	return s
}

// SweepCfgs are the head configurations of the K sweep (terms and references per source, references per directory class).
var SweepCfgs = []OverviewCfg{
	{KTerms: 16, KRefs: 16, KDir: 64, BloomP: 0.01},
	{KTerms: 32, KRefs: 32, KDir: 128, BloomP: 0.01},
	{KTerms: 64, KRefs: 64, KDir: 256, BloomP: 0.01},
	{KTerms: 128, KRefs: 128, KDir: 512, BloomP: 0.01},
	{KTerms: 256, KRefs: 256, KDir: 1024, BloomP: 0.01},
	{KTerms: 512, KRefs: 512, KDir: 2048, BloomP: 0.01},
	{KTerms: 16, KRefs: 16, KDir: 64, BloomP: 0.01, IdfSelect: true},
	{KTerms: 32, KRefs: 32, KDir: 128, BloomP: 0.01, IdfSelect: true},
	{KTerms: 64, KRefs: 64, KDir: 256, BloomP: 0.01, IdfSelect: true},
	{KTerms: 128, KRefs: 128, KDir: 512, BloomP: 0.01, IdfSelect: true},
	{KTerms: 64, KRefs: 16, KDir: 64, BloomP: 0.05, IdfSelect: true},
	{KTerms: 96, KRefs: 16, KDir: 64, BloomP: 0.05, IdfSelect: true},
	{KTerms: 128, KRefs: 16, KDir: 64, BloomP: 0.05, IdfSelect: true},
	{KTerms: 192, KRefs: 16, KDir: 64, BloomP: 0.05, IdfSelect: true},
}

func cfgName(c OverviewCfg) string {
	if c.KTerms > codecLimit {
		return "exact (no codec)"
	}
	if c.IdfSelect {
		return fmt.Sprintf("idf-select K %d / %d / %d", c.KTerms, c.KRefs, c.KDir)
	}
	return fmt.Sprintf("K terms %d / refs %d / dir %d", c.KTerms, c.KRefs, c.KDir)
}

// RunAnswer measures the answerability of the fixture questions from (a) the structure prototype, (b) the monoid heads with exact summaries
// (parity check), (c) the monoid heads at several sizes, and the growth curve 10/25/50/100 % of the files.
func RunAnswer(w io.Writer, root, fixture string, seed int64) {
	files, err := LoadSources(root)
	if err != nil {
		fmt.Fprintf(w, "answer: %v\n", err)
		return
	}
	qs, err := LoadQuestions(fixture)
	if err != nil {
		fmt.Fprintf(w, "answer: %v\n", err)
		return
	}
	text := map[string]string{}
	var bytes int64
	for _, f := range files {
		text[f.rel] = f.text
		bytes += int64(len(f.text))
	}
	perm := rand.New(rand.NewSource(seed)).Perm(len(files)) // #nosec G404 -- seeded so that a run can be repeated, not security
	ngo := 0
	for _, f := range files {
		if strings.HasSuffix(f.rel, ".go") {
			ngo++
		}
	}
	fmt.Fprintf(w, "\n## Answerability of the %d fixture questions from monoid heads vs the structure prototype\n\nanswer corpus: root %s, %d files (%d Go, %d docs), %.1f MB of text; file order seed %d\n", len(qs), root, len(files), ngo, len(files)-ngo, float64(bytes)/(1<<20), seed)

	fracs := []float64{0.1, 0.25, 0.5, 1}
	var tokensAll int64
	build := func(cfg OverviewCfg, n int) *Heads {
		ids := make([]string, n)
		for i := 0; i < n; i++ {
			ids[i] = files[perm[i]].rel
		}
		return BuildOverview(cfg, ids, text)
	}
	protoAt := func(n int) Overview {
		L := layer.New()
		for i := 0; i < n; i++ {
			L.AddSource(files[perm[i]].rel, files[perm[i]].text)
		}
		return protoOverview{L}
	}
	haveAt := func(n int) map[string]bool {
		h := map[string]bool{}
		for i := 0; i < n; i++ {
			h[files[perm[i]].rel] = true
		}
		return h
	}
	for _, f := range files {
		_, _, t := Extract(f.text)
		tokensAll += int64(t)
	}

	// growth curve: prototype, exact heads, and each sweep configuration
	arms := append([]OverviewCfg{ExactCfg}, SweepCfgs...)
	fmt.Fprintf(w, "\n### Growth curve (mean over the answerable questions of each kind; n in brackets)\n\n| ingested | kind | n | prototype |")
	for _, a := range arms {
		fmt.Fprintf(w, " heads: %s |", cfgName(a))
	}
	fmt.Fprintf(w, "\n|---|---|---|---|")
	for range arms {
		fmt.Fprintf(w, "---|")
	}
	fmt.Fprintln(w)
	at100 := map[string]Score{}
	var proto100 Score
	for _, fr := range fracs {
		n := min(len(files), max(1, int(fr*float64(len(files)))))
		have := haveAt(n)
		ps := Measure(protoAt(n), qs, text, have)
		hs := make([]Score, len(arms))
		for i, a := range arms {
			hs[i] = Measure(build(a, n), qs, text, have)
		}
		for _, k := range Kinds {
			if ps.N[k] == 0 {
				continue
			}
			fmt.Fprintf(w, "| %d%% (%d files) | %s | %d | %.2f |", int(fr*100), n, k, ps.N[k], ps.Mean[k])
			for i := range arms {
				fmt.Fprintf(w, " %.2f |", hs[i].Mean[k])
			}
			fmt.Fprintln(w)
		}
		if fr == 1 {
			proto100 = ps
			for i, a := range arms {
				at100[cfgName(a)] = hs[i]
			}
		}
	}

	// sizes of the resident tables and the pass/fail against the prototype at 100 %
	fmt.Fprintf(w, "\n### Head size and parity at 100%% of the files (answer corpus: %d tokens by the prototype tokenizer, %.1f MB text)\n\n| configuration | head table | per source | per text byte | define | callers | deps | size | doc-of-title | all >= prototype |\n|---|---|---|---|---|---|---|---|---|---|\n", tokensAll, float64(bytes)/(1<<20))
	fmt.Fprintf(w, "| prototype (full tf maps, full reference maps) | in RAM, unbounded | - | - | %.2f | %.2f | %.2f | %.2f | %.2f | - |\n", proto100.Mean["define"], proto100.Mean["callers"], proto100.Mean["deps"], proto100.Mean["size"], proto100.Mean["doc-of-title"])
	firstOK := ""
	for _, a := range arms {
		h := build(a, len(files))
		s := at100[cfgName(a)]
		ok := true
		for _, k := range Kinds {
			if proto100.N[k] > 0 && s.Mean[k]+1e-9 < proto100.Mean[k] {
				ok = false
			}
		}
		if ok && firstOK == "" && a.KTerms <= codecLimit {
			firstOK = cfgName(a)
		}
		sz, per, pb := "n/a", "n/a", "n/a"
		if a.KTerms <= codecLimit {
			sz = fmt.Sprintf("%.0f KiB", float64(h.Bytes())/1024)
			per = fmt.Sprintf("%.0f B", float64(h.Bytes())/float64(len(files)))
			pb = fmt.Sprintf("%.3f", float64(h.Bytes())/float64(bytes))
		}
		fmt.Fprintf(w, "| %s | %s | %s | %s | %.2f | %.2f | %.2f | %.2f | %.2f | %v |\n", cfgName(a), sz, per, pb, s.Mean["define"], s.Mean["callers"], s.Mean["deps"], s.Mean["size"], s.Mean["doc-of-title"], ok)
	}
	if firstOK != "" {
		fmt.Fprintf(w, "\nSmallest swept configuration with every kind >= the prototype at 100%%: %s.\n", firstOK)
	} else {
		fmt.Fprintf(w, "\nNo swept (non-exact) configuration reaches the prototype on every kind at 100%%.\n")
	}
	fmt.Fprintf(w, "Documented prototype targets (baseline/structlayer.txt, other corpus state): define 0.90, callers 0.53, deps 0.70, size 0.97, doc-of-title 0.90 (0.93 measured).\n")
}
