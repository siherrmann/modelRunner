package text

import (
	"strings"
	"unicode"

	"golang.org/x/text/unicode/norm"

	"github.com/siherrmann/modelrunner/core/intconv"
)

// defaultMaxInputCharsPerWord caps how long a single whitespace-delimited
// word may be before WordPiece gives up and emits [UNK] instead of trying
// to split it, matching transformers.WordpieceTokenizer's default.

// WordPieceTokenizer implements the BERT-family WordPiece algorithm: basic
// tokenization (whitespace/punctuation splitting, optional lowercasing and
// accent stripping, optional CJK character spacing) followed by greedy
// longest-match-first subword splitting against a fixed vocabulary. This is
// the tokenizer used by BERT/DeBERTa/RoBERTa-adjacent WordPiece checkpoints
// (bge, e5, gte, nomic-embed, GLiNER's DeBERTa backbone) -- the bidirectional
// encoder counterpart to BPETokenizer's SentencePiece/GPT-2 handling for the
// causal-decoder family. Mirrors transformers.BertTokenizer's reference
// behavior closely enough to reproduce its output token-for-token.
type WordPieceTokenizer struct {
	vocab     []string
	tokenToID map[string]int32

	doLowerCase  bool
	stripAccents bool
	tokenizeCJK  bool

	maxInputCharsPerWord int

	clsID, sepID, padID, maskID, unkID int32
}

// TODO: add comment
func (t *WordPieceTokenizer) InitFromVocab(vocab []string, doLowerCase bool) error {
	return t.InitFromVocabWithOptions(vocab, doLowerCase, doLowerCase, true)
}

// TODO: add comment
func (t *WordPieceTokenizer) InitFromVocabWithOptions(vocab []string, doLowerCase, stripAccents, tokenizeCJK bool) error {
	const defaultMaxInputCharsPerWord = 100
	t.vocab = vocab
	t.doLowerCase = doLowerCase
	t.stripAccents = stripAccents
	t.tokenizeCJK = tokenizeCJK
	t.maxInputCharsPerWord = defaultMaxInputCharsPerWord

	t.tokenToID = make(map[string]int32, len(vocab))
	for id, tok := range vocab {
		t.tokenToID[tok] = int32(id)
	}

	t.clsID = t.findSpecial("[CLS]")
	t.sepID = t.findSpecial("[SEP]")
	t.padID = t.findSpecial("[PAD]")
	t.maskID = t.findSpecial("[MASK]")
	t.unkID = t.findSpecial("[UNK]")

	return nil
}

func (t *WordPieceTokenizer) findSpecial(tok string) int32 {
	if id, ok := t.tokenToID[tok]; ok {
		return id
	}
	return -1
}

// TODO: add comment
func (t *WordPieceTokenizer) ClsID() int32  { return t.clsID }
func (t *WordPieceTokenizer) SepID() int32  { return t.sepID }
func (t *WordPieceTokenizer) PadID() int32  { return t.padID }
func (t *WordPieceTokenizer) MaskID() int32 { return t.maskID }
func (t *WordPieceTokenizer) UnkID() int32  { return t.unkID }

// TODO: add comment
func (t *WordPieceTokenizer) VocabSize() int { return len(t.vocab) }

// TODO: add comment
func (t *WordPieceTokenizer) LookupToken(token string) int32 {
	if id, ok := t.tokenToID[token]; ok {
		return id
	}
	return -1
}

// TODO: add comment
func (t *WordPieceTokenizer) LookupID(id int32) string {
	if id >= 0 && id < intconv.To[int32](len(t.vocab)) {
		return t.vocab[id]
	}
	return ""
}

// TODO: add comment
func (t *WordPieceTokenizer) Encode(text string, addCLS, addSEP bool) ([]int32, error) {
	pieces := t.tokenizeToPieces(text)

	ids := make([]int32, 0, len(pieces)+2)
	if addCLS && t.clsID != -1 {
		ids = append(ids, t.clsID)
	}
	for _, p := range pieces {
		ids = append(ids, t.pieceID(p))
	}
	if addSEP && t.sepID != -1 {
		ids = append(ids, t.sepID)
	}
	return ids, nil
}

// TODO: add comment
func (t *WordPieceTokenizer) EncodePair(textA, textB string) (tokenIDs []int32, tokenTypeIDs []int32, err error) {
	piecesA := t.tokenizeToPieces(textA)
	piecesB := t.tokenizeToPieces(textB)

	n := len(piecesA) + len(piecesB) + 3
	tokenIDs = make([]int32, 0, n)
	tokenTypeIDs = make([]int32, 0, n)

	if t.clsID != -1 {
		tokenIDs = append(tokenIDs, t.clsID)
		tokenTypeIDs = append(tokenTypeIDs, 0)
	}
	for _, p := range piecesA {
		tokenIDs = append(tokenIDs, t.pieceID(p))
		tokenTypeIDs = append(tokenTypeIDs, 0)
	}
	if t.sepID != -1 {
		tokenIDs = append(tokenIDs, t.sepID)
		tokenTypeIDs = append(tokenTypeIDs, 0)
	}
	for _, p := range piecesB {
		tokenIDs = append(tokenIDs, t.pieceID(p))
		tokenTypeIDs = append(tokenTypeIDs, 1)
	}
	if t.sepID != -1 {
		tokenIDs = append(tokenIDs, t.sepID)
		tokenTypeIDs = append(tokenTypeIDs, 1)
	}

	return tokenIDs, tokenTypeIDs, nil
}

func (t *WordPieceTokenizer) pieceID(p string) int32 {
	if id, ok := t.tokenToID[p]; ok {
		return id
	}
	return t.unkID
}

// TODO: add comment
func (t *WordPieceTokenizer) Decode(tokens []int32) (string, error) {
	var sb strings.Builder
	first := true
	for _, id := range tokens {
		if id < 0 || id >= intconv.To[int32](len(t.vocab)) {
			continue
		}
		if id == t.clsID || id == t.sepID || id == t.padID {
			continue
		}
		tok := t.vocab[id]
		if strings.HasPrefix(tok, "##") {
			sb.WriteString(tok[2:])
			first = false
			continue
		}
		if !first {
			sb.WriteByte(' ')
		}
		sb.WriteString(tok)
		first = false
	}
	return sb.String(), nil
}

// TODO: add comment
func (t *WordPieceTokenizer) tokenizeToPieces(text string) []string {
	var out []string
	for _, word := range t.basicTokenize(text) {
		out = append(out, t.wordpieceSplit(word)...)
	}
	return out
}

// TODO: add comment
func (t *WordPieceTokenizer) basicTokenize(text string) []string {
	text = cleanText(text)
	if t.tokenizeCJK {
		text = spaceAroundCJK(text)
	}

	var words []string
	for _, raw := range strings.Fields(text) {
		w := raw
		if t.doLowerCase {
			w = strings.ToLower(w)
		}
		if t.stripAccents {
			w = stripAccents(w)
		}
		words = append(words, splitOnPunctuation(w)...)
	}
	return words
}

// TODO: add comment
func (t *WordPieceTokenizer) wordpieceSplit(word string) []string {
	chars := []rune(word)
	if len(chars) == 0 {
		return nil
	}
	if len(chars) > t.maxInputCharsPerWord {
		return []string{"[UNK]"}
	}

	var subTokens []string
	start := 0
	for start < len(chars) {
		end := len(chars)
		var cur string
		found := false
		for start < end {
			substr := string(chars[start:end])
			if start > 0 {
				substr = "##" + substr
			}
			if _, ok := t.tokenToID[substr]; ok {
				cur = substr
				found = true
				break
			}
			end--
		}
		if !found {
			return []string{"[UNK]"}
		}
		subTokens = append(subTokens, cur)
		start = end
	}
	return subTokens
}

// TODO: add comment
func cleanText(text string) string {
	var sb strings.Builder
	sb.Grow(len(text))
	for _, r := range text {
		if r == 0 || r == 0xFFFD || isControlRune(r) {
			continue
		}
		if isWhitespaceRune(r) {
			sb.WriteByte(' ')
			continue
		}
		sb.WriteRune(r)
	}
	return sb.String()
}

// TODO: add comment
func spaceAroundCJK(text string) string {
	var sb strings.Builder
	sb.Grow(len(text) + 16)
	for _, r := range text {
		if isChineseChar(r) {
			sb.WriteByte(' ')
			sb.WriteRune(r)
			sb.WriteByte(' ')
		} else {
			sb.WriteRune(r)
		}
	}
	return sb.String()
}

// TODO: add comment
func splitOnPunctuation(word string) []string {
	runes := []rune(word)
	var out []string
	var cur strings.Builder
	for _, r := range runes {
		if isPunctuationRune(r) {
			if cur.Len() > 0 {
				out = append(out, cur.String())
				cur.Reset()
			}
			out = append(out, string(r))
			continue
		}
		cur.WriteRune(r)
	}
	if cur.Len() > 0 {
		out = append(out, cur.String())
	}
	return out
}

// TODO: add comment
func stripAccents(text string) string {
	decomposed := norm.NFD.String(text)
	var sb strings.Builder
	sb.Grow(len(decomposed))
	for _, r := range decomposed {
		if unicode.Is(unicode.Mn, r) {
			continue
		}
		sb.WriteRune(r)
	}
	return sb.String()
}

func isWhitespaceRune(r rune) bool {
	if r == ' ' || r == '\t' || r == '\n' || r == '\r' {
		return true
	}
	return unicode.Is(unicode.Zs, r)
}

func isControlRune(r rune) bool {
	if r == '\t' || r == '\n' || r == '\r' {
		return false
	}
	return unicode.In(r, unicode.Cc, unicode.Cf, unicode.Co, unicode.Cs)
}

// TODO: add comment
func isPunctuationRune(r rune) bool {
	if (r >= 33 && r <= 47) || (r >= 58 && r <= 64) || (r >= 91 && r <= 96) || (r >= 123 && r <= 126) {
		return true
	}
	return unicode.IsPunct(r)
}

// TODO: add comment
func isChineseChar(r rune) bool {
	switch {
	case r >= 0x4E00 && r <= 0x9FFF,
		r >= 0x3400 && r <= 0x4DBF,
		r >= 0x20000 && r <= 0x2A6DF,
		r >= 0x2A700 && r <= 0x2B73F,
		r >= 0x2B740 && r <= 0x2B81F,
		r >= 0x2B820 && r <= 0x2CEAF,
		r >= 0xF900 && r <= 0xFAFF,
		r >= 0x2F800 && r <= 0x2FA1F:
		return true
	}
	return false
}
