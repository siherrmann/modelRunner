package text

import (
	"fmt"
	"strings"
	"sync"
	"unicode/utf8"
)

const (
	MODEL_TYPE_BPE      VocabModelType = "bpe"      // TODO: add info
	MODEL_TYPE_WPM      VocabModelType = "wpm"      // TODO: add info
	MODEL_TYPE_UNIGRAM  VocabModelType = "unigram"  // TODO: add info
	MODEL_TYPE_TIKTOKEN VocabModelType = "tiktoken" // TODO: add info
)

// VocabModelType identifies the underlying tokenization algorithm.
type VocabModelType string

// SpecialTokens holds IDs for standard boundary and fallback tokens.
// CLS/SEP/MASK are only meaningful for WordPiece/bidirectional-encoder
// vocabularies (ModelTypeWPM) -- BOS/EOS frame causal-decoder generation,
// CLS/SEP frame encoder pooling/classification input, and the two pairs are
// not interchangeable. They default to -1 (absent) for BPE vocabularies.
type SpecialTokens struct {
	BOS  int
	EOS  int
	PAD  int
	UNK  int
	CLS  int
	SEP  int
	MASK int
}

// UnifiedVocabulary provides a thread-safe, reusable container for token vocabulary mappings,
// BPE merge rules, scores, and special tokens across GGUF models, JSON files, and fallback dictionaries.
type UnifiedVocabulary struct {
	ModelType     VocabModelType
	TokenToID     map[string]int
	IDToToken     []string
	BPEMerges     map[string]int // "tokenA tokenB" -> merge rank/order
	Scores        []float32
	SpecialTokens SpecialTokens
	mu            sync.RWMutex
}

// TODO: add comment
func NewUnifiedVocabulary(modelType VocabModelType) *UnifiedVocabulary {
	return &UnifiedVocabulary{
		ModelType: modelType,
		TokenToID: make(map[string]int),
		IDToToken: make([]string, 0),
		BPEMerges: make(map[string]int),
		Scores:    make([]float32, 0),
		SpecialTokens: SpecialTokens{
			BOS:  49406,
			EOS:  49407,
			PAD:  49407,
			UNK:  0,
			CLS:  -1,
			SEP:  -1,
			MASK: -1,
		},
	}
}

// TODO: add comment
func (v *UnifiedVocabulary) AddToken(tok string, id int, score float32) {
	v.mu.Lock()
	defer v.mu.Unlock()

	if id < 0 {
		id = len(v.IDToToken)
	}

	for len(v.IDToToken) <= id {
		v.IDToToken = append(v.IDToToken, "")
		v.Scores = append(v.Scores, 0.0)
	}

	v.IDToToken[id] = tok
	v.TokenToID[tok] = id
	cleanTok := strings.ToLower(strings.TrimSuffix(tok, "</w>"))
	if _, exists := v.TokenToID[cleanTok]; !exists {
		v.TokenToID[cleanTok] = id
	}
	if id < len(v.Scores) {
		v.Scores[id] = score
	}
}

// TODO: add comment
func (v *UnifiedVocabulary) LookupID(tok string) (int, bool) {
	v.mu.RLock()
	defer v.mu.RUnlock()

	id, ok := v.TokenToID[tok]
	if ok {
		return id, true
	}
	cleanTok := strings.ToLower(strings.TrimSuffix(tok, "</w>"))
	id, ok = v.TokenToID[cleanTok]
	return id, ok
}

// TODO: add comment
func (v *UnifiedVocabulary) LookupToken(id int) (string, bool) {
	v.mu.RLock()
	defer v.mu.RUnlock()

	if id >= 0 && id < len(v.IDToToken) {
		return v.IDToToken[id], true
	}
	return "", false
}

// TODO: add comment
func (v *UnifiedVocabulary) AddMerge(pair string, rank int) {
	v.mu.Lock()
	defer v.mu.Unlock()
	v.BPEMerges[pair] = rank
}

// TODO: add comment
func (v *UnifiedVocabulary) LookupMergeRank(pair string) (int, bool) {
	v.mu.RLock()
	defer v.mu.RUnlock()
	rank, ok := v.BPEMerges[pair]
	return rank, ok
}

// TODO: add comment
func (v *UnifiedVocabulary) Size() int {
	v.mu.RLock()
	defer v.mu.RUnlock()
	return len(v.IDToToken)
}

// TODO: add comment
func (v *UnifiedVocabulary) Tokenize(text string) []int {
	v.mu.RLock()
	defer v.mu.RUnlock()

	var ids []int
	if v.SpecialTokens.BOS >= 0 {
		ids = append(ids, v.SpecialTokens.BOS)
	}

	var segments []string
	var curr strings.Builder
	inTag := false

	for i := 0; i < len(text); i++ {
		ch := text[i]
		if ch == '<' && !inTag {
			if curr.Len() > 0 {
				segments = append(segments, curr.String())
				curr.Reset()
			}
			inTag = true
			curr.WriteByte(ch)
		} else if ch == '>' && inTag {
			curr.WriteByte(ch)
			segments = append(segments, curr.String())
			curr.Reset()
			inTag = false
		} else {
			curr.WriteByte(ch)
		}
	}
	if curr.Len() > 0 {
		segments = append(segments, curr.String())
	}

	for _, seg := range segments {
		if strings.HasPrefix(seg, "<") && strings.HasSuffix(seg, ">") {
			if id, ok := v.TokenToID[seg]; ok {
				ids = append(ids, id)
				continue
			}
			tagInner := seg[1 : len(seg)-1]
			if id, ok := v.TokenToID["Ġ"+tagInner]; ok {
				ids = append(ids, id)
				continue
			}
			if id, ok := v.TokenToID[tagInner]; ok {
				ids = append(ids, id)
				continue
			}
		}

		words := strings.Fields(seg)
		for idx, w := range words {
			lookupW := w
			if idx > 0 || (len(ids) > 0 && !strings.HasPrefix(seg, "\n")) {
				lookupW = " " + w
			}

			if id, ok := v.TokenToID[lookupW]; ok {
				ids = append(ids, id)
			} else if id, ok := v.TokenToID["Ġ"+w]; ok {
				ids = append(ids, id)
			} else if id, ok := v.TokenToID[w]; ok {
				ids = append(ids, id)
			} else if id, ok := v.TokenToID[" "+w]; ok {
				ids = append(ids, id)
			} else {
				trimmed := strings.TrimRight(w, ".,:?!")
				punct := w[len(trimmed):]
				tLookup := trimmed
				if idx > 0 || len(ids) > 0 {
					tLookup = " " + trimmed
				}

				if id, ok := v.TokenToID[tLookup]; ok {
					ids = append(ids, id)
				} else if id, ok := v.TokenToID["Ġ"+trimmed]; ok {
					ids = append(ids, id)
				} else if id, ok := v.TokenToID[trimmed]; ok {
					ids = append(ids, id)
				} else {
					for i := 0; i < len(w); i++ {
						cStr := string(w[i])
						if id, ok := v.TokenToID[cStr]; ok {
							ids = append(ids, id)
						} else if id, ok := v.TokenToID["Ġ"+cStr]; ok {
							ids = append(ids, id)
						} else {
							ids = append(ids, v.SpecialTokens.UNK)
						}
					}
					continue
				}

				if punct != "" {
					if pID, ok := v.TokenToID[punct]; ok {
						ids = append(ids, pID)
					} else if pID, ok := v.TokenToID[" "+punct]; ok {
						ids = append(ids, pID)
					}
				}
			}
		}
	}

	return ids
}

var gpt2ByteDecoder = func() map[rune]byte {
	m := make(map[rune]byte)
	var n int
	for b := 0; b < 256; b++ {
		if (b >= '!' && b <= '~') || (b >= 161 && b <= 172) || (b >= 174 && b <= 255) {
			m[rune(b)] = byte(b)
		} else {
			m[rune(256+n)] = byte(b)
			n++
		}
	}
	return m
}()

// TODO: add comment
func (v *UnifiedVocabulary) Decode(ids []int) string {
	v.mu.RLock()
	defer v.mu.RUnlock()

	var rawBytes []byte
	for _, id := range ids {
		if id >= 0 && id < len(v.IDToToken) {
			tok := v.IDToToken[id]
			if tok == "" || strings.HasPrefix(tok, "<|") || tok == "<image>" || tok == "<fake_token_around_image>" {
				continue
			}
			if strings.HasPrefix(tok, "<0x") && strings.HasSuffix(tok, ">") && len(tok) == 6 {
				var b byte
				if _, err := fmt.Sscanf(tok, "<0x%02X>", &b); err == nil {
					rawBytes = append(rawBytes, b)
					continue
				}
			}

			tok = strings.ReplaceAll(tok, "Ġ", " ")
			tok = strings.ReplaceAll(tok, " ", " ")
			tok = strings.ReplaceAll(tok, "Ċ", "\n")

			for _, r := range tok {
				if b, ok := gpt2ByteDecoder[r]; ok {
					rawBytes = append(rawBytes, b)
				} else {
					rawBytes = utf8.AppendRune(rawBytes, r)
				}
			}
		}
	}
	return string(rawBytes)
}
