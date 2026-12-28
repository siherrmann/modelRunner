package text

import (
	"context"
	"fmt"

	"github.com/siherrmann/modelrunner/core/intconv"
)

// Tokenizer defines the abstract text tokenization interface across all model modalities.
type Tokenizer interface {
	Encode(ctx context.Context, text string, addBos, addEos bool) ([]int, error)
	Decode(ctx context.Context, tokens []int) (string, error)
	VocabSize() int
}

// BPETokenizerWrapper wraps BPETokenizer to implement Tokenizer interface.
type BPETokenizerWrapper struct {
	bpe *BPETokenizer
}

func NewBPETokenizerWrapper(bpe *BPETokenizer) *BPETokenizerWrapper {
	return &BPETokenizerWrapper{bpe: bpe}
}

func (b *BPETokenizerWrapper) Encode(ctx context.Context, text string, addBos, addEos bool) ([]int, error) {
	if b.bpe == nil {
		return nil, fmt.Errorf("tokenizer uninitialized")
	}
	toks32, err := b.bpe.Encode(text, addBos, true)
	if err != nil {
		return nil, err
	}
	if addEos && b.bpe.EosID() >= 0 {
		toks32 = append(toks32, b.bpe.EosID())
	}
	out := make([]int, len(toks32))
	for i, v := range toks32 {
		out[i] = int(v)
	}
	return out, nil
}

func (b *BPETokenizerWrapper) Decode(ctx context.Context, tokens []int) (string, error) {
	if b.bpe == nil {
		return "", fmt.Errorf("tokenizer uninitialized")
	}
	toks32 := make([]int32, len(tokens))
	for i, v := range tokens {
		id, ok := intconv.Try[int32](v)
		if !ok {
			return "", fmt.Errorf("token id %d is out of range", v)
		}
		toks32[i] = id
	}
	return b.bpe.Decode(toks32)
}

func (b *BPETokenizerWrapper) VocabSize() int {
	if b.bpe == nil {
		return 0
	}
	return b.bpe.VocabSize()
}

// WordPieceTokenizerWrapper wraps WordPieceTokenizer to implement the
// Tokenizer interface. addBos/addEos map onto [CLS]/[SEP] framing -- a
// bidirectional encoder has no "beginning of generation" token, but the
// interface's boundary-flag shape still fits: addBos requests the leading
// structural token, addEos the trailing one.
type WordPieceTokenizerWrapper struct {
	wpm *WordPieceTokenizer
}

func NewWordPieceTokenizerWrapper(wpm *WordPieceTokenizer) *WordPieceTokenizerWrapper {
	return &WordPieceTokenizerWrapper{wpm: wpm}
}

func (w *WordPieceTokenizerWrapper) Encode(ctx context.Context, text string, addBos, addEos bool) ([]int, error) {
	if w.wpm == nil {
		return nil, fmt.Errorf("tokenizer uninitialized")
	}
	toks32, err := w.wpm.Encode(text, addBos, addEos)
	if err != nil {
		return nil, err
	}
	out := make([]int, len(toks32))
	for i, v := range toks32 {
		out[i] = int(v)
	}
	return out, nil
}

func (w *WordPieceTokenizerWrapper) Decode(ctx context.Context, tokens []int) (string, error) {
	if w.wpm == nil {
		return "", fmt.Errorf("tokenizer uninitialized")
	}
	toks32 := make([]int32, len(tokens))
	for i, v := range tokens {
		id, ok := intconv.Try[int32](v)
		if !ok {
			return "", fmt.Errorf("token id %d is out of range", v)
		}
		toks32[i] = id
	}
	return w.wpm.Decode(toks32)
}

func (w *WordPieceTokenizerWrapper) VocabSize() int {
	if w.wpm == nil {
		return 0
	}
	return w.wpm.VocabSize()
}
