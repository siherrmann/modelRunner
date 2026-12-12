package segment

import (
	"unicode"
	"unicode/utf8"
)

const (
	DEFAULT_THRESHOLD = 0.01 // TODO: add info
)

// Sentence is one segmented sentence: its text and its byte-offset span
// [Start,End) into the text Split was given.
type Sentence struct {
	Text       string
	Start, End int
}

// DefaultThreshold is wtpsplit's own established default sentence-boundary
// probability threshold for its non-"sm" base models (wtpsplit/__init__.py's
// _split: "the established default for newline prob threshold is 0.01") --
// deliberately low, since sigmoid(logit) for a genuine boundary is usually
// close to 1 and for a non-boundary close to 0, with little probability
// mass in between.

// TODO: add comment
func (s *LoadedSegment) Split(text string, threshold float32) ([]Sentence, error) {
	words, probs, err := s.BoundaryProbs(text)
	if err != nil {
		return nil, err
	}
	if len(words) == 0 {
		return nil, nil
	}

	var sentences []Sentence
	start := 0
	cut := 0
	for wi, word := range words {
		if probs[wi] <= threshold {
			continue
		}
		cut = skipWhitespace(text, word.End)
		if cut > start {
			sentences = append(sentences, Sentence{Text: text[start:cut], Start: start, End: cut})
		}
		start = cut
	}
	if start < len(text) {
		sentences = append(sentences, Sentence{Text: text[start:], Start: start, End: len(text)})
	}
	return sentences, nil
}

// TODO: add comment
func skipWhitespace(text string, idx int) int {
	for idx < len(text) {
		r, size := utf8.DecodeRuneInString(text[idx:])
		if !unicode.IsSpace(r) {
			break
		}
		idx += size
	}
	return idx
}
