package segment

import (
	"fmt"
	"math"
	"regexp"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core/graph/prog"
)

// wordSplitPattern splits on whitespace only (a maximal run of non-
// whitespace characters), keeping any attached punctuation as part of its
// word -- e.g. "Dr." and "hours." are each ONE unit, not two. This is
// deliberately coarser than modalities/extract's own WhitespaceTokenSplitter
// (which splits trailing punctuation into its own token): confirmed
// empirically that tokenizing "Dr." as one unit versus tokenizing "Dr" and
// "." as two separate, independently-tokenized strings changes SaT's actual
// prediction, not just which character position a score lands on. A
// standalone "." (context-free) tokenizes differently from a "." directly
// attached to "Dr" in continuous text -- the real tokenizer never treats a
// mid-word-adjacent period as its own space-delimited unit, so splitting it
// out artificially fed the model a token sequence it was never trained to
// see, and it duly (and correctly, given that input) predicted a boundary
// after every abbreviation-like period as if it were sentence-final.
// Whitespace-only chunking avoids ever manufacturing that shape.
var wordSplitPattern = regexp.MustCompile(`\S+`)

// WordSpan is one word's byte-offset span [Start,End) into the text it was
// split from.
type WordSpan struct {
	Start, End int
	Text       string
}

func splitWordsWithSpans(text string) []WordSpan {
	locs := wordSplitPattern.FindAllStringIndex(text, -1)
	spans := make([]WordSpan, len(locs))
	for i, loc := range locs {
		spans[i] = WordSpan{Start: loc[0], End: loc[1], Text: text[loc[0]:loc[1]]}
	}
	return spans
}

// SaT's own chunking of a long text (wtpsplit SaT.split and extract.extract): overlapping windows of at most
// satBlockSize tokens, each with its own CLS and SEP, started every satStride tokens; a token's logit is the mean of
// its logits over every window that covers it, so a boundary near one window's edge is decided together with the
// windows that see it with more context.
const (
	// satBlockSize is wtpsplit's subword block size: its block_size of 512 less the CLS and SEP every window adds.
	satBlockSize = 510
	// satStride is the default stride of wtpsplit's SaT.split.
	satStride = 64
)

// window is one forward pass of a long text: the content tokens [start, end) of the text.
type window struct{ start, end int }

// satWindows returns the windows extract.extract of wtpsplit cuts n tokens into: windows of block tokens (fewer when
// the text is shorter) starting every stride tokens, the last one moved back to end exactly at n.
func satWindows(n, block, stride int) []window {
	block = min(block, n)
	var out []window
	for j := 0; j < n; j += stride {
		if j+block >= n {
			return append(out, window{max(n-block, 0), n})
		}
		out = append(out, window{j, j + block})
	}
	return out
}

// BoundaryProbs returns the words of text and, per word, the probability that a sentence ends after it: the sigmoid
// of the newline logit of the word's last token. A text longer than one forward pass takes is cut into the
// overlapping windows of satWindows and each token's logits are averaged over the windows that cover it, as wtpsplit
// does.
func (s *LoadedSegment) BoundaryProbs(text string) ([]WordSpan, []float32, error) {
	words := splitWordsWithSpans(text)
	if len(words) == 0 {
		return nil, nil, nil
	}

	var tokenIDs []int32
	lastTokenPos := make([]int, len(words))
	for wi, word := range words {
		ids, err := s.Model.TokenizeRaw(word.Text)
		if err != nil {
			return nil, nil, fmt.Errorf("segment: tokenize word %q: %w", word.Text, err)
		}
		if len(ids) == 0 {
			return nil, nil, fmt.Errorf("segment: word %q produced no subtokens", word.Text)
		}
		tokenIDs = append(tokenIDs, ids...)
		lastTokenPos[wi] = len(tokenIDs) - 1
	}

	sums := make([]float32, len(tokenIDs))
	counts := make([]float32, len(tokenIDs))
	for _, w := range satWindows(len(tokenIDs), s.block, s.stride) {
		ids := make([]int32, 0, w.end-w.start+2)
		ids = append(ids, s.Model.ClsID())
		ids = append(ids, tokenIDs[w.start:w.end]...)
		ids = append(ids, s.Model.SepID())
		logits, err := s.Model.ForwardHead(ids, make([]int32, len(ids)), "segment-newline", s.recordNewlineHead, len(ids))
		if err != nil {
			return nil, nil, fmt.Errorf("segment: forward pass over tokens [%d, %d): %w", w.start, w.end, err)
		}
		for i := w.start; i < w.end; i++ {
			sums[i] += logits[i-w.start+1] // +1: the window's CLS
			counts[i]++
		}
	}

	probs := make([]float32, len(words))
	for wi, pos := range lastTokenPos {
		probs[wi] = sigmoid(sums[pos] / counts[pos])
	}
	return words, probs, nil
}

// sigmoid is the logistic function; wtpsplit applies it after averaging the windows' logits.
func sigmoid(x float32) float32 {
	return float32(1 / (1 + math.Exp(-float64(x))))
}

// recordNewlineHead records the newline-logit head of the SaT classifier (row 0 of classifier.weight: matmul, bias)
// behind the encoder forward program, so one replay produces the per-token logits. The sigmoid is left to
// BoundaryProbs, which averages logits over overlapping windows first.
func (s *LoadedSegment) recordNewlineHead(p *prog.Plan, hidden backend.DevicePtr, seqLen int) (backend.DevicePtr, error) {
	out := p.Input(int64(seqLen) * 4)
	p.Call("MatMulCustom", hidden, s.dClassifierW0, out, seqLen, 1, s.hiddenDim, false, false)
	p.Call("BiasAdd", out, s.dClassifierB0, out, seqLen, 1)
	return out, nil
}
