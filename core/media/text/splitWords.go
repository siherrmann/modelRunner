package text

import (
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"
)

// The pre-tokenizers of byte-level models: how a text is cut into the pieces that are merged on their own. Their
// last alternative is \s+(?!\S)|\s+ in the original, which splitWords stands in for: Go's regexp has no lookahead.
var (
	splitLlama3 = regexp.MustCompile(`(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+`)
	// splitQwen35 takes digits one by one and keeps combining marks with their letters.
	splitQwen35 = regexp.MustCompile(`(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+`)
	// splitO200k is the split of GPT-4o.
	splitO200k = regexp.MustCompile(`[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|` +
		`[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|` +
		`\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+`)
	// splitTekken is the split of Mistral's Tekken: numbers fall into groups of three from their end.
	splitTekken = regexp.MustCompile(`[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|` +
		`[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|` +
		`\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+`)
)

// splitWords cuts text into the matches of re. A run of spaces gives its last one to the word behind it, and a
// number longer than three digits falls into groups of three counted from its end.
func splitWords(re *regexp.Regexp, text string) []string {
	var out []string
	for len(text) > 0 {
		at := re.FindStringIndex(text)
		if at == nil {
			break
		}
		end := at[1]
		if word := text[at[0]:end]; len(word) > 1 && end < len(text) && strings.TrimLeft(word, " \t\f") == "" {
			end--
		}
		if first, _ := utf8.DecodeRuneInString(text[at[0]:]); unicode.IsNumber(first) {
			digits := []rune(text[at[0]:end])
			for n := (len(digits)-1)%3 + 1; len(digits) > 0; n = 3 {
				out, digits = append(out, string(digits[:n])), digits[n:]
			}
		} else {
			out = append(out, text[at[0]:end])
		}
		text = text[end:]
	}
	return out
}
