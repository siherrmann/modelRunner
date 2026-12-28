// structlayer: model-free R2 evaluation of the structure layer prototype. It ingests the repository's docs and Go
// files (same set and fixture questions as the live acceptance run R2/curve) into core/memory/internal/p2b/layer and measures
// GRAPH-LEVEL ANSWERABILITY: can the aggregates (provenance tree, mention graph, term statistics, head cards) give the
// information an answer needs, without a model? Truth (go/ast, import graph) comes from core/memory/eval and is used
// only here. Output: a table per kind and per ingest fraction (10/25/50/100 % of the files, fixed random order).
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"strings"

	ev "github.com/siherrmann/modelrunner/core/memory/eval"
	"github.com/siherrmann/modelrunner/core/memory/internal/p2b/layer"
)

type file struct{ rel, text string }

func main() {
	dir := flag.String("root", ".", "a directory inside the modelrunner repository")
	fix := flag.String("fixture", "", "question fixture (required)")
	seed := flag.Int64("seed", 1, "file order seed (same as the live run)")
	flag.Parse()
	if *fix == "" {
		fmt.Fprintln(os.Stderr, "structlayer: -fixture is required")
		os.Exit(2)
	}
	root, err := ev.RepoRoot(*dir)
	if err != nil {
		panic(err)
	}
	r, err := ev.LoadRepo(root, ev.RepoDirs, ev.RepoDocs)
	if err != nil {
		panic(err)
	}
	var files []file
	for _, d := range r.Docs {
		files = append(files, file{d.Rel, d.Text})
	}
	for _, g := range r.Go {
		if b, err := os.ReadFile(filepath.Join(r.Root, g.Rel)); err == nil {
			files = append(files, file{g.Rel, string(b)})
		}
	}
	sort.Slice(files, func(i, j int) bool { return files[i].rel < files[j].rel })
	var qs []ev.Q
	b, err := os.ReadFile(*fix)
	if err != nil {
		panic(err)
	}
	if err := json.Unmarshal(b, &qs); err != nil {
		panic(err)
	}
	perm := rand.New(rand.NewSource(*seed)).Perm(len(files)) // #nosec G404 -- seeded so that a run can be repeated, not security
	text := map[string]string{}
	for _, f := range files {
		text[f.rel] = f.text
	}
	fmt.Printf("%d files (%d docs, %d Go), %d questions\n\n", len(files), len(r.Docs), len(r.Go), len(qs))
	fmt.Println("| ingested | kind | n answerable | answerability | what is measured |")
	fmt.Println("|---|---|---|---|---|")
	done := 0
	L := layer.New()
	have := map[string]bool{}
	for _, frac := range []float64{0.1, 0.25, 0.5, 1} {
		n := min(len(files), max(1, int(frac*float64(len(files)))))
		for ; done < n; done++ {
			f := files[perm[done]]
			L.AddSource(f.rel, f.text)
			have[f.rel] = true
		}
		kinds := map[string][]float64{}
		note := map[string]string{}
		for _, q := range qs {
			if !answerable(q, have) {
				continue
			}
			v, what := eval(L, q, text, have)
			kinds[q.Kind] = append(kinds[q.Kind], v)
			note[q.Kind] = what
		}
		var ks []string
		for k := range kinds {
			ks = append(ks, k)
		}
		sort.Strings(ks)
		for _, k := range ks {
			var s float64
			for _, v := range kinds[k] {
				s += v
			}
			fmt.Printf("| %d%% (%d files) | %s | %d | %.2f | %s |\n", int(frac*100), n, k, len(kinds[k]), s/float64(len(kinds[k])), note[k])
		}
	}
	// card sizes (tokens of a directory listing) at 100 %
	var sz []int
	for p, d := range L.Dirs {
		if p != "" && len(d.Sources) > 0 {
			c, _ := L.DirCard(p)
			sz = append(sz, len(strings.Join(c.Files, " "))/4)
		}
	}
	sort.Ints(sz)
	fmt.Printf("\ndirectory listing size (tokens, ~4 B/token) over %d directories: p50 %d p90 %d max %d\n", len(sz), sz[len(sz)/2], sz[len(sz)*9/10], sz[len(sz)-1])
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

func term(q ev.Q) string {
	for _, f := range strings.Fields(q.Text) {
		f = strings.Trim(f, "?.,")
		if len(f) >= 6 && f[0] >= 'A' && f[0] <= 'Z' && !strings.Contains(f, "/") && f != "Answer" && f != "Name" && f != "Which" && f != "Give" && f != "Why" {
			return f
		}
	}
	return ""
}

func dirOf(q ev.Q) string {
	for _, f := range strings.Fields(q.Text) {
		f = strings.Trim(f, "?.,")
		if strings.Contains(f, "/") || (f == "trainer" || f == "miner") {
			return f
		}
	}
	return ""
}

func eval(L *layer.Layer, q ev.Q, text map[string]string, have map[string]bool) (float64, string) {
	switch q.Kind {
	case "define":
		c := L.WhereDefined(term(q), 3)
		if len(c) > 0 && q.Score(c[0].Dir) == 1 {
			return 1, "top-1 candidate dir = truth (tf argmax); 3 candidate dirs shown to the model"
		}
		for _, x := range c {
			if q.Score(x.Dir) == 1 {
				return 0.5, "top-1 candidate dir = truth (tf argmax); 3 candidate dirs shown to the model"
			}
		}
		return 0, "top-1 candidate dir = truth (tf argmax); 3 candidate dirs shown to the model"
	case "callers":
		t := term(q)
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
			// excerpt window: the 40 lines before the first mention of the term in that source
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
				return 1, "a gold caller name is inside the 40-line excerpt before a mention among the top-5 mention sources"
			}
		}
		return 0, "a gold caller name is inside the 40-line excerpt before a mention among the top-5 mention sources"
	case "deps":
		d := dirOf(q)
		refs := L.OutRefs(d)
		for i, x := range refs {
			if i >= 3 {
				break
			}
			if q.Score(x.Dir) == 1 {
				if i == 0 {
					return 1, "top-1 mentioned dir is a truth import (0.5 if only in the top-3)"
				}
				return 0.5, "top-1 mentioned dir is a truth import (0.5 if only in the top-3)"
			}
		}
		return 0, "top-1 mentioned dir is a truth import (0.5 if only in the top-3)"
	case "size":
		d := dirOf(q)
		c, ok := L.DirCard(d)
		if !ok {
			return 0, "direct .go files without _test in the dir card listing = truth count"
		}
		n := 0
		for _, f := range c.Files {
			if strings.HasSuffix(f, ".go") && !strings.HasSuffix(f, "_test.go") {
				n++
			}
		}
		return b2f(q.Score(fmt.Sprint(n)) == 1), "direct .go files without _test in the dir card listing = truth count"
	case "doc-of-title":
		i := strings.Index(q.Text, "\"")
		j := strings.LastIndex(q.Text, "\"")
		title := ""
		if i >= 0 && j > i {
			title = q.Text[i+1 : j]
		}
		c := L.TitleSearch(title, 1)
		if len(c) > 0 && q.Score(filepath.Base(c[0].Source)) == 1 {
			return 1, "top-1 head match is the document"
		}
		return 0, "top-1 head match is the document"
	}
	return 0, ""
}

func b2f(b bool) float64 {
	if b {
		return 1
	}
	return 0
}
