package text

import (
	"regexp"
	"unicode"
	"unicode/utf8"
)

// gpt4oHead holds the alternatives of the GPT-4o (o200k) pre-tokenizer that need no lookahead, anchored at the
// current position; the two whitespace alternatives after them are matched by hand in splitGPT4o.
var gpt4oHead = regexp.MustCompile(`^(?:` +
	`[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?` +
	`|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?` +
	`|\p{N}{1,3}` +
	`| ?[^\s\p{L}\p{N}]+[\r\n/]*` +
	`|\s*[\r\n]+` +
	`)`)

// splitGPT4o splits text into the pre-tokens of the GPT-4o regex
// (...|\s*[\r\n]+|\s+(?!\S)|\s+). Go's regexp has no lookahead, so the last two alternatives are matched by
// hand: a whitespace run followed by a non-space keeps its last whitespace character for the next pre-token.
func splitGPT4o(text string) []string {
	out := make([]string, 0, len(text)/4+1)
	for i := 0; i < len(text); {
		if loc := gpt4oHead.FindStringIndex(text[i:]); loc != nil && loc[1] > 0 {
			out = append(out, text[i:i+loc[1]])
			i += loc[1]
			continue
		}
		r, w := utf8.DecodeRuneInString(text[i:])
		if !unicode.IsSpace(r) {
			// unreachable for valid text (every non-space rune starts a head alternative); keep the rune alone
			out = append(out, text[i:i+w])
			i += w
			continue
		}
		// \s+(?!\S): the whole run when it ends the text, else all but its last character; \s+ for a single one
		j, last := i, i
		for j < len(text) {
			r, w := utf8.DecodeRuneInString(text[j:])
			if !unicode.IsSpace(r) {
				break
			}
			last = j
			j += w
		}
		end := j
		if j < len(text) && last > i {
			end = last
		}
		out = append(out, text[i:end])
		i = end
	}
	return out
}
