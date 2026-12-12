package worker

import (
	"regexp"
	"strings"
	"unicode"

	"github.com/siherrmann/gpuer/core/learn/gate"
)

// groundedness.go: the GROUNDEDNESS RATE monitor -- the share of an answer's claims that appear in the excerpts the Brain presented with
// the question. Text-level bookkeeping, no model: a claim is a quoted span, a number, a capitalised name (one or more words, not just a
// sentence-initial common word) or a sentence whose content words are mostly present. An adapter that makes the model invent names and
// numbers instead of reading the excerpts lowers the rate. An optional model check (Verifier) can arbitrate claims the text match
// misses (paraphrases).

// Verifier arbitrates a claim the text match could not find in the excerpts (e.g. a model asked whether the excerpts support it).
type Verifier func(claim string, excerpts []string) bool

var (
	quoteRe  = regexp.MustCompile("[\"“”«»]([^\"“”«»]{3,200})[\"“”«»]")
	numberRe = regexp.MustCompile(`\d[\d.,:/-]*\d|\d`)
	nameRe   = regexp.MustCompile(`\p{Lu}[\p{L}'’-]+(?:\s+\p{Lu}[\p{L}'’-]+)*`)
)

var commonStarters = map[string]bool{"the": true, "a": true, "an": true, "i": true, "it": true, "this": true, "that": true, "these": true, "those": true,
	"he": true, "she": true, "we": true, "you": true, "they": true, "yes": true, "no": true, "in": true, "on": true, "at": true, "as": true, "if": true,
	"but": true, "and": true, "or": true, "so": true, "there": true, "here": true, "what": true, "who": true, "when": true, "where": true, "why": true,
	"how": true, "based": true, "according": true, "sorry": true, "unfortunately": true, "however": true, "also": true, "note": true, "my": true,
	"your": true, "his": true, "her": true, "its": true, "our": true, "their": true, "is": true, "are": true, "was": true, "were": true, "to": true,
	"for": true, "of": true, "with": true, "from": true, "by": true, "do": true, "does": true, "did": true, "can": true, "could": true, "would": true,
	"should": true, "will": true, "please": true, "thanks": true, "thank": true, "hello": true, "hi": true, "answer": true, "question": true,
	"user": true, "assistant": true, "notes": true, "note:": true, "sure": true, "okay": true, "ok": true}

// Normalize lowercases, replaces punctuation by spaces and collapses whitespace (for substring tests).
func Normalize(s string) string {
	var sb strings.Builder
	sb.Grow(len(s) + 2)
	sb.WriteByte(' ')
	space := true
	for _, r := range strings.ToLower(s) {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			sb.WriteRune(r)
			space = false
			continue
		}
		if !space {
			sb.WriteByte(' ')
			space = true
		}
	}
	if !space {
		sb.WriteByte(' ')
	}
	return sb.String()
}

func contentWords(s string) []string {
	var out []string
	for _, w := range strings.Fields(Normalize(s)) {
		if len([]rune(w)) >= 4 && !commonStarters[w] {
			out = append(out, w)
		}
	}
	return out
}

func sentences(s string) []string {
	var out []string
	cur := strings.Builder{}
	for _, r := range s {
		cur.WriteRune(r)
		if r == '.' || r == '!' || r == '?' || r == '\n' {
			if t := strings.TrimSpace(cur.String()); t != "" {
				out = append(out, t)
			}
			cur.Reset()
		}
	}
	if t := strings.TrimSpace(cur.String()); t != "" {
		out = append(out, t)
	}
	return out
}

// Claims extracts the checkable claims of an answer. Names that are only a common sentence starter are skipped; numbers inside a quoted
// span are not counted twice.
func Claims(answer string) []gate.Claim {
	var out []gate.Claim
	taken := answer
	for _, m := range quoteRe.FindAllStringSubmatch(answer, -1) {
		out = append(out, gate.Claim{Kind: gate.ClaimQuote, Text: m[1]})
		taken = strings.Replace(taken, m[0], " ", 1)
	}
	for _, n := range numberRe.FindAllString(taken, -1) {
		out = append(out, gate.Claim{Kind: gate.ClaimNumber, Text: strings.Trim(n, ".,:/-")})
	}
	seen := map[string]bool{}
	for _, sent := range sentences(taken) {
		for _, loc := range nameRe.FindAllStringIndex(sent, -1) {
			name := sent[loc[0]:loc[1]]
			if seen[name] {
				continue
			}
			words := strings.Fields(name)
			if loc[0] == 0 || strings.HasSuffix(strings.TrimSpace(sent[:loc[0]]), ":") { // sentence-initial capital: only a claim when it is not a common word
				if len(words) == 1 && commonStarters[strings.ToLower(words[0])] {
					continue
				}
				for len(words) > 0 && commonStarters[strings.ToLower(words[0])] {
					words = words[1:]
				}
				if len(words) == 0 {
					continue
				}
				name = strings.Join(words, " ")
			}
			if len([]rune(name)) < 3 || commonStarters[strings.ToLower(name)] {
				continue
			}
			seen[name] = true
			out = append(out, gate.Claim{Kind: gate.ClaimName, Text: name})
		}
	}
	for _, s := range sentences(taken) {
		if len(contentWords(s)) >= 4 {
			out = append(out, gate.Claim{Kind: gate.ClaimSentence, Text: s})
		}
	}
	return out
}

// CheckAnswer decides every claim against the excerpts: quotes, numbers and names must occur (normalised, as a whole word sequence); a
// sentence is supported when at least 70% of its content words occur. Unsupported claims go to the verifier when one is given.
func CheckAnswer(answer string, excerpts []string, v Verifier) gate.Ground {
	hay := Normalize(strings.Join(excerpts, "\n"))
	words := map[string]bool{}
	for _, w := range strings.Fields(hay) {
		words[w] = true
	}
	g := gate.Ground{Claims: Claims(answer)}
	for i := range g.Claims {
		c := &g.Claims[i]
		switch c.Kind {
		case gate.ClaimSentence:
			cw := contentWords(c.Text)
			hit := 0
			for _, w := range cw {
				if words[w] {
					hit++
				}
			}
			c.Supported = len(cw) > 0 && float64(hit) >= 0.7*float64(len(cw))
		default:
			n := strings.TrimSpace(Normalize(c.Text))
			c.Supported = n != "" && strings.Contains(hay, " "+n+" ")
		}
		if !c.Supported && v != nil {
			c.Supported = v(c.Text, excerpts)
		}
		g.N++
		if c.Supported {
			g.Supported++
		}
	}
	return g
}
