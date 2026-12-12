package encoder

// fairseqOffsetTokenizer wraps a raw SentencePiece-based modelTokenizer to
// apply the token-ID convention real HuggingFace tokenizers use for
// XLM-RoBERTa and everything built directly on its backbone (SaT included):
// <s>=0, <pad>=1, </s>=2, <unk>=3, and every OTHER real SentencePiece
// piece's ID is its own raw .model-file id + 1.
//
// This is NOT encoded in the .model file itself -- SentencePiece's own raw
// ids for xlm-roberta-base's vocabulary are <unk>=0, <s>=1, </s>=2, then
// ordinary pieces from id 3 onward, with no <pad> piece at all. The +1
// shift (and <s>/<pad>/</s>/<unk> being pinned to fixed ids instead of
// their own raw ones) is purely a downstream fairseq/HuggingFace tokenizer-
// wrapper convention. But the CHECKPOINT's own embedding table
// (roberta.embeddings.word_embeddings.weight) is stored in ROW ORDER
// MATCHING THAT SHIFTED SCHEME (it was trained that way) -- so using the
// raw, un-shifted SentencePiece ids here doesn't just tokenize differently
// from the reference implementation, it looks up the WRONG embedding row
// for nearly every token. Confirmed empirically: comparing this package's
// SaT output against a real HuggingFace tokenizer + real captured
// hidden-states/logits showed every single non-special token id off by
// exactly 1 before this wrapper existed.
type fairseqOffsetTokenizer struct {
	inner modelTokenizer
}

func newFairseqOffsetTokenizer(inner modelTokenizer) modelTokenizer {
	return &fairseqOffsetTokenizer{inner: inner}
}

// TODO: add comment
func (f *fairseqOffsetTokenizer) remap(id int32) int32 {
	switch id {
	case f.inner.ClsID():
		return 0
	case f.inner.SepID():
		return 2
	default:
		return id + 1
	}
}

func (f *fairseqOffsetTokenizer) Encode(text string, addCLS, addSEP bool) ([]int32, error) {
	ids, err := f.inner.Encode(text, addCLS, addSEP)
	if err != nil {
		return nil, err
	}
	out := make([]int32, len(ids))
	for i, id := range ids {
		out[i] = f.remap(id)
	}
	return out, nil
}

func (f *fairseqOffsetTokenizer) EncodePair(textA, textB string) (tokenIDs, tokenTypeIDs []int32, err error) {
	ids, typeIDs, err := f.inner.EncodePair(textA, textB)
	if err != nil {
		return nil, nil, err
	}
	out := make([]int32, len(ids))
	for i, id := range ids {
		out[i] = f.remap(id)
	}
	return out, typeIDs, nil
}

func (f *fairseqOffsetTokenizer) ClsID() int32 { return 0 }
func (f *fairseqOffsetTokenizer) SepID() int32 { return 2 }
