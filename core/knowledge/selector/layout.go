package selector

import "fmt"

// The prompt of the promptless selection (baseline/AttnEngine-report.md): the candidates stand as separate blocks in ONE context, the question follows, no instruction and no
// template -- raw text only: BOS, then per candidate its text (cut to the cap) and a blank-line separator, then the question and a newline. One compiled prefill; the attention
// mass the question tokens put on each block is accumulated on the device, and the blocks with the most mass are the selection.

// Separator texts: SepText separates two blocks; NLText ends the prompt (its token is the decode input of the call, not a measured row).
const (
	SepText = "\n\n"
	NLText  = "\n"
)

// tokenizer is the part of the model's tokenizer the layout needs.
type tokenizer interface {
	Encode(text string, addBOS, parseSpecial bool) ([]int32, error)
}

// layout is the token layout of one prompt. Bucket numbers are candidate indexes (len(cands): "other" = BOS and separators, len(cands)+1: the question).
type layout struct {
	tokens    []int32
	start     []int // per candidate: first token position
	length    []int // per candidate: tokens
	qStart    int   // first question token
	qEnd      int   // one past the last measured question row (= len(tokens)-1)
	segStart  []int
	segBucket []int
	nBlocks   int
}

// builder tokenises the pieces once and lays prompts out.
type builder struct {
	tok          tokenizer
	bos, sep, nl []int32 // bos is empty for a model whose sequences have none
	cache        map[string][]int32
	capTokens    int
}

func newBuilder(tok tokenizer, capTokens int) (*builder, error) {
	b := &builder{tok: tok, cache: map[string][]int32{}, capTokens: capTokens}
	var err error
	if b.bos, err = tok.Encode("", true, false); err != nil {
		return nil, err
	}
	if b.sep, err = tok.Encode(SepText, false, false); err != nil {
		return nil, err
	}
	if b.nl, err = tok.Encode(NLText, false, false); err != nil {
		return nil, err
	}
	if len(b.sep) == 0 || len(b.nl) == 0 {
		return nil, fmt.Errorf("selector: empty separator / newline tokenisation (%d/%d)", len(b.sep), len(b.nl))
	}
	return b, nil
}

func (b *builder) text(s string) ([]int32, error) {
	if t, ok := b.cache[s]; ok {
		return t, nil
	}
	t, err := b.tok.Encode(s, false, false)
	if err != nil {
		return nil, err
	}
	if len(b.cache) > 20000 {
		b.cache = map[string][]int32{}
	}
	b.cache[s] = t
	return t, nil
}

// layout lays the candidates out in the given order, every text cut to the cap.
func (b *builder) layout(question string, cands []Candidate) (*layout, error) {
	qt, err := b.text(question)
	if err != nil {
		return nil, err
	}
	n := len(cands)
	l := &layout{start: make([]int, n), length: make([]int, n), nBlocks: n}
	if len(b.bos) > 0 { // models without a BOS token start with the first candidate
		l.tokens = append(l.tokens, b.bos...)
		l.segStart, l.segBucket = []int{0}, []int{n} // BOS: other
	}
	for ci, c := range cands {
		ct, err := b.text(c.Text)
		if err != nil {
			return nil, err
		}
		if len(ct) == 0 {
			return nil, fmt.Errorf("selector: candidate %d (%q) has no tokens", ci, c.ID)
		}
		if len(ct) > b.capTokens {
			ct = ct[:b.capTokens]
		}
		l.start[ci], l.length[ci] = len(l.tokens), len(ct)
		l.segStart, l.segBucket = append(l.segStart, len(l.tokens)), append(l.segBucket, ci)
		l.tokens = append(l.tokens, ct...)
		l.segStart, l.segBucket = append(l.segStart, len(l.tokens)), append(l.segBucket, n) // separator: other
		l.tokens = append(l.tokens, b.sep...)
	}
	l.qStart = len(l.tokens)
	l.segStart, l.segBucket = append(l.segStart, l.qStart), append(l.segBucket, n+1) // question
	l.tokens = append(l.tokens, qt...)
	l.tokens = append(l.tokens, b.nl...)
	l.qEnd = len(l.tokens) - 1 // the last token is the decode input of the call: rows [qStart, qEnd) are prefilled
	if l.qEnd <= l.qStart {
		return nil, fmt.Errorf("selector: empty question")
	}
	return l, nil
}
