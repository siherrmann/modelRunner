package filler

import (
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// TextBlock is the block of a run of tokens: the store keeps token ids only (tokens + lexicon + structure).
func TextBlock(toks []int32) *models.Block {
	return &models.Block{Tokens: append([]int32(nil), toks...)}
}

// ExchangeText is how the user stream renders one exchange.
func ExchangeText(u, a string) string { return "User: " + u + "\nAssistant: " + a + "\n\n" }

// cut appends the blocks of models.StreamBlockTokens tokens of toks to out.
func cut(out []*models.Block, toks []int32) []*models.Block {
	for i := 0; i < len(toks); i += models.StreamBlockTokens {
		out = append(out, TextBlock(toks[i:min(i+models.StreamBlockTokens, len(toks))]))
	}
	return out
}

// ExchangeBlocks tokenizes an exchange the way the user stream renders it and cuts it into blocks.
func (f *Filler) ExchangeBlocks(u, a string) ([]*models.Block, error) {
	toks, err := f.Enc.Encode(ExchangeText(u, a))
	if err != nil {
		return nil, err
	}
	return cut(nil, toks), nil
}

// Weave is the text reader's document weave: a title header "[title] " in front of every chunk of at most ChunkTokens tokens, tokens only (no model involved).
func (f *Filler) Weave(d models.Document) ([]*models.Block, error) { return f.weave(d, nil) }

// weaveGlobal is Weave for the global corpus: the draft index sees the document's tokens first.
func (f *Filler) weaveGlobal(d models.Document) ([]*models.Block, error) {
	return f.weave(d, f.ObserveGlobal)
}

func (f *Filler) weave(d models.Document, observe func([]int32)) ([]*models.Block, error) {
	head := d.Meta["title"]
	if head == "" {
		head = d.ID
	}
	all, err := f.Enc.Encode(d.Text)
	if err != nil {
		return nil, err
	}
	if observe != nil {
		observe(all)
	}
	hdr, err := f.Enc.Encode("[" + head + "] ")
	if err != nil {
		return nil, err
	}
	var out []*models.Block
	body := max(f.ChunkTokens-len(hdr), models.StreamBlockTokens)
	for off := 0; off < len(all); off += body {
		chunk := append(append([]int32(nil), hdr...), all[off:min(off+body, len(all))]...)
		out = cut(out, chunk)
	}
	return out, nil
}
