package extract

import (
	"regexp"
	"unicode/utf8"
)

// See gpu.go's package doc comment for this pipeline's host/device
// boundary: everything from the encoder's hidden states through the final
// per-(span,label) scores runs on-device; only tokenIDs/wordsMask (plain
// int32 index bookkeeping from tokenization, never tensor values) and the
// final decoded probabilities ever touch the host as floats.

// wordSplitPattern ports gliner.data_processing.tokenizer.WhitespaceTokenSplitter's
// regex exactly: r"\w+(?:[-_]\w+)*|\S" -- a run of word characters
// (optionally hyphen/underscore-joined chunks), or else any single non-
// whitespace character as its own token. This is NOT the same as
// strings.Fields: "Germany." splits into "Germany" and "." as two
// separate words, which is what the real model's word count/span
// boundaries assume. \w is written as [\p{L}\p{N}_] to match Python's
// default Unicode-aware \w rather than Go regexp's ASCII-only \w.
var wordSplitPattern = regexp.MustCompile(`[\p{L}\p{N}_]+(?:[-_][\p{L}\p{N}_]+)*|\S`)

func splitWords(text string) []string {
	return wordSplitPattern.FindAllString(text, -1)
}

// splitWordOffsets splits like splitWords and also returns each word's [start, end) offsets in Unicode code points of text
// (Python string indices), so callers can map word-index spans back to the source text.
func splitWordOffsets(text string) (words []string, offsets [][2]int) {
	idx := wordSplitPattern.FindAllStringIndex(text, -1)
	words = make([]string, len(idx))
	offsets = make([][2]int, len(idx))
	runePos, bytePos := 0, 0
	for i, m := range idx {
		runePos += utf8.RuneCountInString(text[bytePos:m[0]])
		start := runePos
		runePos += utf8.RuneCountInString(text[m[0]:m[1]])
		bytePos = m[1]
		words[i] = text[m[0]:m[1]]
		offsets[i] = [2]int{start, runePos}
	}
	return words, offsets
}

// WordOffsets returns the words of text (as the extractor splits them) with their [start, end) code point offsets.
func WordOffsets(text string) ([]string, [][2]int) { return splitWordOffsets(text) }
