package store

import "github.com/siherrmann/modelrunner/core/memory/models"

// Tokenize splits text into generic tokens: runs of letters/digits/underscore
// are words, newlines and every other non-space byte are single tokens. No
// language knowledge.
func Tokenize(s string) []string {
	var out []string
	start := -1
	flush := func(end int) {
		if start >= 0 {
			out = append(out, s[start:end])
			start = -1
		}
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		isw := c == '_' || c >= '0' && c <= '9' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= 0x80
		switch {
		case isw:
			if start < 0 {
				start = i
			}
		case c == ' ' || c == '\t' || c == '\r':
			flush(i)
		default:
			flush(i)
			out = append(out, s[i:i+1])
		}
	}
	flush(len(s))
	return out
}

// Embedder maps tokens to vectors. The engine implements it with the model's
// representation; vec.HashEmbedder is the offline stand-in.
type Embedder interface {
	Dim() int
	// Token returns the (unit-norm) vector of a token.
	Token(tok string) []float32
}

// TokenizeSpans is Tokenize with byte offsets.
func TokenizeSpans(s string) []models.Span {
	var out []models.Span
	start := -1
	flush := func(end int) {
		if start >= 0 {
			out = append(out, models.Span{Start: start, End: end})
			start = -1
		}
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		isw := c == '_' || c >= '0' && c <= '9' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= 0x80
		switch {
		case isw:
			if start < 0 {
				start = i
			}
		case c == ' ' || c == '\t' || c == '\r':
			flush(i)
		default:
			flush(i)
			out = append(out, models.Span{Start: i, End: i + 1})
		}
	}
	flush(len(s))
	return out
}
