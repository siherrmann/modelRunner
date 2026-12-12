package caller

import (
	"math"
	"strings"
	"unicode"

	"github.com/siherrmann/modelrunner/core/memory/store"
)

// unknown.go (W14): does the store know what the question is ABOUT? The lexical candidates of a question are always non-empty as soon as one of its generic
// words ("which", "file", "function", "defines") occurs somewhere, and the best of them is then a top-3 lexical hit: a loosely matching excerpt (the source
// of the question parser, a README that explains a tool for exactly such questions) looked like evidence for a question about a name that exists nowhere in
// the store, and the model answered from it. The check is made at the level of WORDS with the statistics of the store itself: every word of the question
// is looked up as a contiguous token sequence in the stores the request may see (postings of its pieces, intersected, then verified on the tokens); its
// weight is the idf mass of its pieces (the same BM25 idf as the lexical search, pieces in more than 30 % of the blocks weigh nothing, pieces the store never
// saw weigh most; a word the tokenizer writes in one piece is a word of the language and weighs nothing). The share of the question's mass that sits on
// words NO visible block contains is Recall.Unknown. Unknown words alone are not the criterion (an instruction word like "summarize" or "rephrase" is
// unknown to most stores): the question also needs an ANCHOR, a word that stands in at most ln(number of blocks) blocks of a visible store (a specific
// word, from the posting statistics; Recall.Anchored). A question whose majority of evidence mass is unknown and that holds no specific word the store has
// matches the store only through generic words: nothing in the notes can be an answer to it. (Measured on the eval suites: every question that names an
// existing entity has such a word with 1-4 blocks; the frame words of a question about a nonexistent name ("defines", "function", "favorite") stand in 16 or
// more blocks of a 20k-block store, where ln(n) is 9.9; sqrt(n) = 143 admitted them.)

// UnknownMax is the largest share of the question's idf mass that may sit on words the store does not contain for the question to count as being about
// something stored: a majority of unknown mass (more than half) means the question names what the store has never seen.
const UnknownMax = 0.5

// questionWords returns the words of a text: maximal runs of letters, digits and underscore (at least two runes), in order, without repeats.
func questionWords(s string) []string {
	var out []string
	seen := map[string]bool{}
	var cur []rune
	flush := func() {
		if len(cur) >= 2 {
			w := string(cur)
			if !seen[w] {
				seen[w] = true
				out = append(out, w)
			}
		}
		cur = cur[:0]
	}
	for _, r := range s {
		if unicode.IsLetter(r) || unicode.IsDigit(r) || r == '_' {
			cur = append(cur, r)
		} else {
			flush()
		}
	}
	flush()
	return out
}

// unknownShare computes the share of the question's idf mass that sits on words none of the visible stores contains and whether the question holds a specific word the stores have
// word at all: then the lexical gate decides).
func (c *Caller) unknownShare(v View, qtext string) (share float64, anchored bool) {
	words := questionWords(qtext)
	if len(words) == 0 {
		return 0, false
	}
	var views []*store.Snapshot
	add := func(m *store.Memory) {
		if m != nil {
			views = append(views, m.LexView())
		}
	}
	add(v.Mem.Global())
	if v.Ctx != nil && v.Ctx.UserScope() != nil {
		add(v.UserMem)
	}
	for _, g := range v.GroupSides() {
		add(g)
	}
	defer func() {
		for _, s := range views {
			s.Close()
		}
	}()
	idf := func(t int32) float64 {
		df, n := 0, 0
		for _, s := range views {
			d, m := s.DocFreq(t)
			df, n = df+d, n+m
		}
		if n == 0 {
			return 0
		}
		if df == 0 {
			return math.Log(1 + (float64(n)+0.5)/0.5)
		}
		if n > 20 && float64(df) > 0.3*float64(n) {
			return 0
		}
		return math.Log(1 + (float64(n-df)+0.5)/(float64(df)+0.5))
	}
	var nBlocks int64
	for _, sv := range views {
		nBlocks += sv.Blocks()
	}
	rare := max(1, int(math.Log(float64(nBlocks)+1))) // a word that stands in no more blocks than the natural log of their number is specific
	var total, unknown float64
	for _, w := range words {
		// the spellings a word has in a text: after a space or at a start, as written or lower case
		var variants [][]int32
		mass, pieces := 0.0, 0
		for i, form := range []string{" " + w, w, " " + strings.ToLower(w), strings.ToLower(w)} {
			toks, err := c.Tok.Encode(form)
			if err != nil || len(toks) == 0 {
				continue
			}
			if i == 0 {
				for _, t := range toks {
					if p, err := c.Tok.Decode([]int32{t}); err == nil && strings.TrimSpace(p) != "" {
						pieces++
					}
					mass += idf(t)
				}
			}
			variants = append(variants, toks)
		}
		wdf := 0 // in how many blocks the word stands (counted up to rare+1)
		for _, seq := range variants {
			n := 0
			for _, s := range views {
				n += s.SeqDocFreq(seq, rare+1)
			}
			wdf = max(wdf, n)
		}
		if wdf > 0 && wdf <= rare {
			anchored = true // the question holds a specific word the store has
		}
		if mass <= 0 || pieces < 2 {
			continue // a word the tokenizer writes in ONE piece is a word of the language: that a small store lacks it says nothing about what the question is about
		}
		total += mass
		if wdf == 0 {
			unknown += mass
		}
	}
	if total <= 0 {
		return 0, anchored
	}
	return unknown / total, anchored
}
