package text

import (
	"fmt"
	"math"
	"strings"
	"unicode/utf8"
)

const (
	SPM_TYPE_NORMAL  int32 = 1 // TODO: add info
	SPM_TYPE_UNKNOWN int32 = 2 // TODO: add info
	SPM_TYPE_CONTROL int32 = 3 // TODO: add info
	SPM_TYPE_UNUSED  int32 = 5 // TODO: add info
)

// unigramPieceType mirrors ModelProto.SentencePiece.Type.

// unkPenalty matches sentencepiece's kUnkPenalty (src/unigram_model.cc):
// an unmatched character's score is the vocabulary's minimum NORMAL-piece
// score minus this constant, keeping it worse than any real piece without
// needing -Inf (which would break score addition along a path).

// UnigramTokenizer implements SentencePiece's Unigram language-model
// tokenization: an exact Viterbi segmentation that maximizes total piece
// log-probability over UTF-8 byte positions (advancing one Unicode
// character at a time), ported from sentencepiece's
// Model::EncodeOptimized (src/unigram_model.cc) -- a materially different
// algorithm from WordPieceTokenizer's greedy longest-match or
// BPETokenizer's greedy pairwise merge, both of which make a local choice
// at each step rather than finding the globally optimal segmentation. This
// is DeBERTa-v3's tokenizer; charsmap.go is the preceding normalization
// step and spmproto.go loads the .model file this operates on.
type UnigramTokenizer struct {
	pieces []string
	scores []float32
	types  []int32

	tokenToID map[string]int32
	trie      *trieNode // NORMAL + USER_DEFINED pieces only -- see loadFromSPM's doc comment

	byteFallback bool
	byteToID     [256]int32 // -1 if this model has no byte-fallback piece for that byte
	minScore     float32    // over NORMAL pieces only, matches Model::min_score_

	unkID, bosID, eosID, padID int32
	clsID, sepID, maskID       int32

	normalizer             *charsmapNormalizer
	addDummyPrefix         bool
	removeExtraWhitespaces bool
	escapeWhitespaces      bool
}

// TODO: add comment
func LoadUnigramTokenizerFromSPM(data []byte) (*UnigramTokenizer, error) {
	const spmTypeUserDefined int32 = 4
	const spmTypeByte int32 = 6
	m, err := parseSPMModel(data)
	if err != nil {
		return nil, fmt.Errorf("text: LoadUnigramTokenizerFromSPM: %w", err)
	}
	if m.ModelType != 1 {
		return nil, fmt.Errorf("text: LoadUnigramTokenizerFromSPM: model_type %d is not UNIGRAM (1)", m.ModelType)
	}
	var norm *charsmapNormalizer
	if len(m.PrecompiledCharsmap) == 0 {
		norm = newIdentityNormalizer()
	} else if norm, err = newCharsmapNormalizer(m.PrecompiledCharsmap); err != nil {
		return nil, fmt.Errorf("text: LoadUnigramTokenizerFromSPM: %w", err)
	}

	t := &UnigramTokenizer{
		pieces:       make([]string, len(m.Pieces)),
		scores:       make([]float32, len(m.Pieces)),
		types:        make([]int32, len(m.Pieces)),
		tokenToID:    make(map[string]int32, len(m.Pieces)),
		trie:         &trieNode{},
		byteFallback: m.ByteFallback,
		minScore:     float32(math.MaxFloat32),
		unkID:        m.UnkID,
		bosID:        m.BosID,
		eosID:        m.EosID,
		padID:        m.PadID,
		clsID:        -1,
		sepID:        -1,
		maskID:       -1,

		normalizer:             norm,
		addDummyPrefix:         m.AddDummyPrefix,
		removeExtraWhitespaces: m.RemoveExtraWhitespaces,
		escapeWhitespaces:      m.EscapeWhitespaces,
	}
	for i := range t.byteToID {
		t.byteToID[i] = -1
	}

	for id, p := range m.Pieces {
		t.pieces[id] = p.Piece
		t.scores[id] = p.Score
		t.types[id] = p.Type
		t.tokenToID[p.Piece] = int32(id)

		switch p.Type {
		case SPM_TYPE_NORMAL, spmTypeUserDefined:
			t.trie.insert(p.Piece, int32(id))
		}
		if p.Type == SPM_TYPE_NORMAL && p.Score < t.minScore {
			t.minScore = p.Score
		}
		if p.Type == spmTypeByte {
			if b, ok := parseByteFallbackPiece(p.Piece); ok {
				t.byteToID[b] = int32(id)
			}
		}
		switch p.Piece {
		case "[CLS]", "<s>":
			t.clsID = int32(id)
		case "[SEP]", "</s>":
			t.sepID = int32(id)
		case "[MASK]", "<mask>":
			t.maskID = int32(id)
		}
	}
	if t.minScore == float32(math.MaxFloat32) {
		t.minScore = 0
	}

	return t, nil
}

// TODO: add comment
func parseByteFallbackPiece(piece string) (byte, bool) {
	if len(piece) != 6 || !strings.HasPrefix(piece, "<0x") || !strings.HasSuffix(piece, ">") {
		return 0, false
	}
	var b int
	if _, err := fmt.Sscanf(piece, "<0x%02X>", &b); err != nil || b < 0 || b > 255 {
		return 0, false
	}
	return byte(b), true
}

func (t *UnigramTokenizer) ClsID() int32   { return t.clsID }
func (t *UnigramTokenizer) SepID() int32   { return t.sepID }
func (t *UnigramTokenizer) MaskID() int32  { return t.maskID }
func (t *UnigramTokenizer) UnkID() int32   { return t.unkID }
func (t *UnigramTokenizer) VocabSize() int { return len(t.pieces) }

func (t *UnigramTokenizer) LookupToken(token string) int32 {
	if id, ok := t.tokenToID[token]; ok {
		return id
	}
	return -1
}

func (t *UnigramTokenizer) LookupID(id int32) string {
	if id >= 0 && int(id) < len(t.pieces) {
		return t.pieces[id]
	}
	return ""
}

// trieCommonMatch is one hit from trieNode.commonPrefixMatches.
type trieCommonMatch struct {
	tokenID int32
	length  int
}

// TODO: add comment
func (t *trieNode) commonPrefixMatches(key []byte) []trieCommonMatch {
	var matches []trieCommonMatch
	curr := t
	for i := 0; i < len(key); i++ {
		curr = curr.children[key[i]]
		if curr == nil {
			break
		}
		if curr.hasToken {
			matches = append(matches, trieCommonMatch{tokenID: curr.tokenID, length: i + 1})
		}
	}
	return matches
}

// bestPathNode mirrors sentencepiece's BestPathNode (unigram_model.cc).
type bestPathNode struct {
	id            int32
	bestPathScore float32
	startsAt      int // -1 = unreached
}

// DisableByteFallback makes characters outside the vocabulary encode as the unknown piece instead of their UTF-8 byte pieces. The
// Hugging Face fast tokenizers (tokenizers.Unigram, what GLiNER trains and runs with) do not implement byte fallback even for a
// SentencePiece model that declares it, so a checkpoint fine-tuned through them has only ever seen unknown pieces.
func (t *UnigramTokenizer) DisableByteFallback() { t.byteFallback = false }

// TODO: add comment
func (t *UnigramTokenizer) Encode(text string, addCLS, addSEP bool) ([]int32, error) {
	ids, err := t.encodeRaw(text)
	if err != nil {
		return nil, err
	}
	if !addCLS && !addSEP {
		return ids, nil
	}
	out := make([]int32, 0, len(ids)+2)
	if addCLS && t.clsID != -1 {
		out = append(out, t.clsID)
	}
	out = append(out, ids...)
	if addSEP && t.sepID != -1 {
		out = append(out, t.sepID)
	}
	return out, nil
}

// TODO: add comment
func (t *UnigramTokenizer) EncodePair(textA, textB string) (tokenIDs, tokenTypeIDs []int32, err error) {
	idsA, err := t.encodeRaw(textA)
	if err != nil {
		return nil, nil, err
	}
	idsB, err := t.encodeRaw(textB)
	if err != nil {
		return nil, nil, err
	}

	n := len(idsA) + len(idsB) + 3
	tokenIDs = make([]int32, 0, n)
	tokenTypeIDs = make([]int32, 0, n)

	if t.clsID != -1 {
		tokenIDs = append(tokenIDs, t.clsID)
		tokenTypeIDs = append(tokenTypeIDs, 0)
	}
	tokenIDs = append(tokenIDs, idsA...)
	for range idsA {
		tokenTypeIDs = append(tokenTypeIDs, 0)
	}
	if t.sepID != -1 {
		tokenIDs = append(tokenIDs, t.sepID)
		tokenTypeIDs = append(tokenTypeIDs, 0)
	}
	tokenIDs = append(tokenIDs, idsB...)
	for range idsB {
		tokenTypeIDs = append(tokenTypeIDs, 1)
	}
	if t.sepID != -1 {
		tokenIDs = append(tokenIDs, t.sepID)
		tokenTypeIDs = append(tokenTypeIDs, 1)
	}

	return tokenIDs, tokenTypeIDs, nil
}

// TODO: add comment
func (t *UnigramTokenizer) encodeRaw(text string) ([]int32, error) {
	const unkPenalty = 10.0
	normalized := t.normalizer.Normalize(text, t.addDummyPrefix, t.removeExtraWhitespaces, t.escapeWhitespaces)
	if normalized == "" {
		return nil, nil
	}
	data := []byte(normalized)
	size := len(data)

	bestPath := make([]bestPathNode, size+1)
	for i := range bestPath {
		bestPath[i].startsAt = -1
	}
	bestPath[0].startsAt = 0

	unkScore := t.minScore - unkPenalty

	startsAt := 0
	for startsAt < size {
		scoreTillHere := bestPath[startsAt].bestPathScore

		_, charLen := utf8.DecodeRune(data[startsAt:])
		if startsAt+charLen > size {
			charLen = size - startsAt
		}

		hasSingleNode := false
		for _, m := range t.trie.commonPrefixMatches(data[startsAt:]) {
			id := m.tokenID
			length := m.length
			score := t.scores[id] + scoreTillHere
			target := &bestPath[startsAt+length]
			if target.startsAt == -1 || score > target.bestPathScore {
				target.bestPathScore = score
				target.startsAt = startsAt
				target.id = id
			}
			if length == charLen {
				hasSingleNode = true
			}
		}

		if !hasSingleNode {
			target := &bestPath[startsAt+charLen]
			score := unkScore + scoreTillHere
			if target.startsAt == -1 || score > target.bestPathScore {
				target.bestPathScore = score
				target.startsAt = startsAt
				target.id = t.unkID
			}
		}

		startsAt += charLen
	}

	type step struct {
		start, end int
		id         int32
	}
	var steps []step
	endsAt := size
	for endsAt > 0 {
		node := bestPath[endsAt]
		if node.startsAt == -1 {
			return nil, fmt.Errorf("text: UnigramTokenizer.Encode: no path reaches byte %d (this should be unreachable -- every position is covered by either a piece match or the per-character UNK fallback)", endsAt)
		}
		steps = append(steps, step{start: node.startsAt, end: endsAt, id: node.id})
		endsAt = node.startsAt
	}

	var ids []int32
	for i := len(steps) - 1; i >= 0; i-- {
		s := steps[i]
		if s.id == t.unkID && t.byteFallback {
			for _, b := range data[s.start:s.end] {
				if bid := t.byteToID[b]; bid >= 0 {
					ids = append(ids, bid)
					continue
				}
				ids = append(ids, t.unkID)
			}
			continue
		}
		ids = append(ids, s.id)
	}
	return ids, nil
}
