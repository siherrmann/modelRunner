package extract

// EntityRef is a caller-supplied entity span (word-index range, both inclusive, 0-indexed among the whitespace/punctuation-split
// words -- e.g. from EntitySpan) that ExtractRelationsMany scores relations between. GLiREL, unlike GLiNER, does not discover
// entities itself -- ported from glirel.model.GLiREL.compute_score_eval's real requirement (ner must always be supplied).
type EntityRef struct {
	Start, End int
	Text       string
}
