package eval

import (
	"math/rand"
	"sort"
)

// Range is a token range [A,B).
type Range struct{ A, B int }

// CodeQuestion is one retrieval question with ground-truth target ranges (derived
// from go/ast or headings, never given to the memory).
type CodeQuestion struct {
	Kind    string
	Text    string
	Targets []Range
}

// CodeQuestions builds the question set from the repository.
func CodeQuestions(c *GoCorpus, perKind int, seed int64) []CodeQuestion {
	rng := rand.New(rand.NewSource(seed)) // #nosec G404 -- seeded so that a run can be repeated, not security
	callers := map[*GoDecl][]*GoDecl{}
	callees := map[*GoDecl][]*GoDecl{}
	for e := range c.CallEdges() {
		callers[e[1]] = append(callers[e[1]], e[0])
		callees[e[0]] = append(callees[e[0]], e[1])
	}
	// the edges come from a map: put the functions in corpus order
	for _, m := range []map[*GoDecl][]*GoDecl{callers, callees} {
		for _, ds := range m {
			sort.Slice(ds, func(i, j int) bool { return ds[i].Start < ds[j].Start })
		}
	}
	var funcs []*GoDecl
	for _, d := range c.Decls {
		if d.Kind == "func" && len(d.Name) >= 6 && len(c.ByName[d.Name]) == 1 && d.End-d.Start >= 20 {
			funcs = append(funcs, d)
		}
	}
	sort.Slice(funcs, func(i, j int) bool { return funcs[i].Start < funcs[j].Start })
	rng.Shuffle(len(funcs), func(i, j int) { funcs[i], funcs[j] = funcs[j], funcs[i] })
	var qs []CodeQuestion
	n1, n2, n3 := 0, 0, 0
	for _, d := range funcs {
		if n1 < perKind {
			qs = append(qs, CodeQuestion{"define", "where is " + d.Name + " defined", []Range{{d.Start, d.End}}})
			n1++
		}
		if cs := callers[d]; len(cs) >= 2 && len(cs) <= 10 && n2 < perKind {
			q := CodeQuestion{Kind: "callers", Text: "which functions call " + d.Name}
			seen := map[*GoDecl]bool{}
			for _, x := range cs {
				if !seen[x] {
					seen[x] = true
					q.Targets = append(q.Targets, Range{x.Start, x.End})
				}
			}
			qs = append(qs, q)
			n2++
		}
		if cs := callees[d]; len(cs) >= 2 && len(cs) <= 8 && n3 < perKind {
			q := CodeQuestion{Kind: "callees", Text: "what does " + d.Name + " call"}
			seen := map[*GoDecl]bool{}
			for _, x := range cs {
				if !seen[x] {
					seen[x] = true
					q.Targets = append(q.Targets, Range{x.Start, x.End})
				}
			}
			qs = append(qs, q)
			n3++
		}
	}
	// imports: which files import package P
	var pk []string
	for p, refs := range c.Imports {
		if len(refs) >= 2 && len(refs) <= 12 && len(p) >= 4 {
			pk = append(pk, p)
		}
	}
	sort.Strings(pk)
	rng.Shuffle(len(pk), func(i, j int) { pk[i], pk[j] = pk[j], pk[i] })
	for i, p := range pk {
		if i >= perKind/3+1 {
			break
		}
		q := CodeQuestion{Kind: "imports", Text: "which files import package " + p}
		for _, r := range c.Imports[p] {
			q.Targets = append(q.Targets, Range{r.Tok0, r.Tok1})
		}
		qs = append(qs, q)
	}
	return qs
}
