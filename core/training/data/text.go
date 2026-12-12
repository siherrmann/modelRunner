package data

import "fmt"

// Encoder is the tokenizer surface the text path needs.
type Encoder interface {
	Encode(text string, addBos, parseSpecial bool) ([]int32, error)
}

// TextSegment is a run of text that is either learned (Train) or only read.
type TextSegment struct {
	Text   string
	Train  bool
	Weight float32
}

// FromText tokenizes segments as ONE string and splits the result at the
// segment boundaries.
//
// Encoding each segment on its own is wrong: SentencePiece-style tokenizers
// prepend a space marker to every string they are given, so "The" at the start
// of an answer segment becomes "_The" (a different token than the model would
// ever generate after "model\n"). The split is done on cumulative prefixes
// instead: segment k's tokens are enc(text[:k]) minus enc(text[:k-1]). A
// boundary that falls inside a token (a merge across segments) is reported, not
// silently mis-split; end segments at newlines or special tokens.
func FromText(enc Encoder, bos bool, segs ...TextSegment) (Example, error) {
	var e Example
	var prefix string
	var prev []int32
	for i, s := range segs {
		prefix += s.Text
		cur, err := enc.Encode(prefix, bos, true)
		if err != nil {
			return Example{}, err
		}
		if len(cur) < len(prev) || !equal(cur[:len(prev)], prev) {
			return Example{}, fmt.Errorf("data: segment %d starts inside a token (tokenization of the earlier text changed); end the previous segment at a token boundary such as a newline or special token", i)
		}
		w := float32(0)
		if s.Train {
			w = s.Weight
			if w == 0 {
				w = 1
			}
		}
		for j := len(prev); j < len(cur); j++ {
			e.Tokens = append(e.Tokens, cur[j])
			e.Weights = append(e.Weights, w)
		}
		prev = cur
	}
	return e, nil
}

func equal(a, b []int32) bool {
	for i := range b {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
