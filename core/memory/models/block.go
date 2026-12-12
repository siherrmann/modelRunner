package models

// Block is a run of tokens as the store keeps it: token ids only. (The block record of format 1 also carried per-layer K/V payload and representative
// keys for the removed device reader; store/2 is "tokens + lexicon + structure".)
type Block struct {
	Tokens []int32
}

// N is the number of tokens.
func (b *Block) N() int { return len(b.Tokens) }

// StreamBlockTokens is the size of a stored block of the text reader: the user stream and every document chunk are cut into blocks of this many tokens
// (the last one may be shorter). The stream position of block ordinal o is o*StreamBlockTokens.
const StreamBlockTokens = 128
