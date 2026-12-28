package main

import (
	"math/rand"
	"path/filepath"
	"sort"
	"strings"

	"github.com/siherrmann/modelrunner/core/memory/eval"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// docsCorpus concatenates the markdown files of the repository at root (eval.RepoDocs); a question names two rare content words of a section body (words that occur
// in at most two sections and not in its heading) and asks which part of the documents discusses them. The truth is the section.
func docsCorpus(root string) *corpus {
	var paths []string
	for _, g := range eval.RepoDocs {
		paths = append(paths, eval.Glob(filepath.Join(root, g))...)
	}
	texts := eval.ReadFiles(paths)
	var sb strings.Builder
	var starts []int
	var heads []string
	for _, t := range texts {
		sb.WriteString("\n\n")
		for _, ln := range strings.SplitAfter(t, "\n") {
			if strings.HasPrefix(ln, "#") {
				starts = append(starts, sb.Len())
				heads = append(heads, ln)
			}
			sb.WriteString(ln)
		}
	}
	text := sb.String()
	spans := store.TokenizeSpans(text)
	tokAt := func(b int) int { return sort.Search(len(spans), func(i int) bool { return spans[i].Start >= b }) }
	type sec struct{ a, b int }
	var secs []sec
	for i, s := range starts {
		e := len(text)
		if i+1 < len(starts) {
			e = starts[i+1]
		}
		secs = append(secs, sec{tokAt(s), tokAt(e)})
	}
	sf := map[string]int{}
	words := make([][]string, len(secs))
	for i, s := range secs {
		seen := map[string]bool{}
		for _, sp := range spans[s.a:s.b] {
			w := strings.ToLower(text[sp.Start:sp.End])
			if len(w) < 6 || !isAlpha(w) || seen[w] {
				continue
			}
			seen[w] = true
			sf[w]++
			words[i] = append(words[i], w)
		}
	}
	rng := rand.New(rand.NewSource(3)) // #nosec G404 -- seeded so that a run can be repeated, not security
	var qs []eval.CodeQuestion
	for i, s := range secs {
		if s.b-s.a < 120 {
			continue
		}
		var rare []string
		for _, w := range words[i] {
			if sf[w] <= 2 && !strings.Contains(strings.ToLower(heads[i]), w) {
				rare = append(rare, w)
			}
		}
		if len(rare) < 3 {
			continue
		}
		rng.Shuffle(len(rare), func(a, b int) { rare[a], rare[b] = rare[b], rare[a] })
		qs = append(qs, eval.CodeQuestion{Kind: "section", Text: "what do the documents say about " + rare[0] + " and " + rare[1], Targets: []eval.Range{{A: s.a, B: s.b}}})
	}
	rng.Shuffle(len(qs), func(a, b int) { qs[a], qs[b] = qs[b], qs[a] })
	if len(qs) > *perKind*3 {
		qs = qs[:*perKind*3]
	}
	return &corpus{name: "docs", text: text, spans: spans, qs: qs}
}

func isAlpha(w string) bool {
	for _, c := range w {
		if c < 'a' || c > 'z' {
			return false
		}
	}
	return true
}
