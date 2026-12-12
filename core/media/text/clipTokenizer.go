package text

import (
	"os"
	"strings"

	"github.com/siherrmann/modelrunner/core/formats/gguf"
)

// CLIPTokenizer handles Byte-Pair Encoding (BPE) text tokenization for Stable Diffusion CLIP Text Encoder.
type CLIPTokenizer struct {
	startTokenID int
	endTokenID   int
	padTokenID   int
	maxSeqLen    int
	vocab        map[string]int
	uniVocab     *UnifiedVocabulary
}

// TODO: add comment
func NewCLIPTokenizer() *CLIPTokenizer {
	return &CLIPTokenizer{
		startTokenID: 49406,
		endTokenID:   49407,
		padTokenID:   49407,
		maxSeqLen:    77,
		vocab:        make(map[string]int),
		uniVocab:     NewUnifiedVocabulary(MODEL_TYPE_BPE),
	}
}

func (t *CLIPTokenizer) Vocab() map[string]int {
	return t.vocab
}

func (t *CLIPTokenizer) populateVocab(uVocab *UnifiedVocabulary) {
	if uVocab == nil || uVocab.Size() == 0 {
		return
	}
	t.uniVocab = uVocab
	for id, tok := range uVocab.IDToToken {
		if tok != "" {
			t.vocab[tok] = id
			t.vocab[strings.ToLower(tok)] = id
		}
	}
	for id, tok := range uVocab.IDToToken {
		if strings.HasSuffix(tok, "</w>") {
			cleanTok := strings.ToLower(strings.TrimSuffix(tok, "</w>"))
			if _, exists := t.vocab[cleanTok]; !exists {
				t.vocab[cleanTok] = id
			}
		}
	}
}

// TODO: add comment
func (t *CLIPTokenizer) SetVocabulary(uVocab *UnifiedVocabulary) {
	t.populateVocab(uVocab)
}

// TODO: add comment
func (t *CLIPTokenizer) SetVocabularyFiles(vocabPath, mergesPath string) {
	t.InitFromFiles(vocabPath, mergesPath)
}

// TODO: add comment
func (t *CLIPTokenizer) InitFromGGUF(reader *gguf.Reader) {
	t.InitFromGGUFWithFiles(reader, "", "")
}

// TODO: add comment
func (t *CLIPTokenizer) InitFromGGUFWithFiles(reader *gguf.Reader, customVocabPath, customMergesPath string) {
	if customVocabPath != "" {
		if _, err := os.Stat(customVocabPath); err == nil {
			t.InitFromFiles(customVocabPath, customMergesPath)
			if len(t.vocab) > 0 {
				return
			}
		}
	}
	vocabPaths := [][2]string{
		{".cache/openai_clip/vocab.json", ".cache/openai_clip/merges.txt"},
		{"../.cache/openai_clip/vocab.json", "../.cache/openai_clip/merges.txt"},
		{"../../../.cache/openai_clip/vocab.json", "../../../.cache/openai_clip/merges.txt"},
		{"../../../../.cache/openai_clip/vocab.json", "../../../../.cache/openai_clip/merges.txt"},
		{"../../../../../.cache/openai_clip/vocab.json", "../../../../../.cache/openai_clip/merges.txt"},
		{"modelrunner/.cache/openai_clip/vocab.json", "modelrunner/.cache/openai_clip/merges.txt"},
	}
	for _, p := range vocabPaths {
		if _, err := os.Stat(p[0]); err == nil {
			t.InitFromFiles(p[0], p[1])
			if len(t.vocab) > 0 {
				return
			}
		}
	}
	if reader != nil {
		if uVocab, err := ExtractFromGGUF(reader); err == nil && uVocab != nil && uVocab.Size() > 0 {
			t.populateVocab(uVocab)
			if len(t.uniVocab.BPEMerges) == 0 {
				mergesPaths := []string{
					".cache/openai_clip/merges.txt",
					"../.cache/openai_clip/merges.txt",
					"../../../.cache/openai_clip/merges.txt",
					"../../../../.cache/openai_clip/merges.txt",
					"../../../../../.cache/openai_clip/merges.txt",
					"modelrunner/.cache/openai_clip/merges.txt",
				}
				for _, mp := range mergesPaths {
					if _, errM := os.Stat(mp); errM == nil {
						_ = ExtractFromMerges(mp, t.uniVocab)
						break
					}
				}
			}
			if len(t.vocab) > 1000 {
				return
			}
		}
	}
}

// TODO: add comment
func (t *CLIPTokenizer) InitFromFiles(vocabPath, mergesPath string) {
	if uVocab, err := ExtractCLIPVocabulary(vocabPath, mergesPath); err == nil && uVocab != nil && uVocab.Size() > 0 {
		t.populateVocab(uVocab)
	}
}

// TODO: add comment
func (t *CLIPTokenizer) Tokenize(prompt string) []int {
	tokens := make([]int, t.maxSeqLen)
	for i := range tokens {
		tokens[i] = t.padTokenID
	}

	tokens[0] = t.startTokenID
	cleanPrompt := strings.TrimSpace(prompt)

	if cleanPrompt == "" {
		tokens[1] = t.endTokenID
		return tokens
	}

	words := strings.Fields(cleanPrompt)
	idx := 1

	for _, word := range words {
		if idx >= t.maxSeqLen-1 {
			break
		}
		subIDs := t.tokenizeWord(word)
		for _, sID := range subIDs {
			if idx >= t.maxSeqLen-1 {
				break
			}
			tokens[idx] = sID
			idx++
		}
	}

	if idx < t.maxSeqLen {
		tokens[idx] = t.endTokenID
	}

	return tokens
}

func (t *CLIPTokenizer) tokenizeWord(word string) []int {
	if word == "" {
		return nil
	}

	leadingPunct := ""
	for len(word) > 0 && strings.ContainsRune(",.!?\"';:-", rune(word[0])) {
		leadingPunct += string(word[0])
		word = word[1:]
	}

	trailingPunct := ""
	for len(word) > 0 && strings.ContainsRune(",.!?\"';:-", rune(word[len(word)-1])) {
		trailingPunct = string(word[len(word)-1]) + trailingPunct
		word = word[:len(word)-1]
	}

	var ids []int

	for _, p := range leadingPunct {
		pStr := string(p)
		if id, ok := t.vocab[pStr+"</w>"]; ok {
			ids = append(ids, id)
		} else if id, ok := t.vocab[pStr]; ok {
			ids = append(ids, id)
		}
	}

	if word != "" {
		clean := strings.ToLower(word)
		if id, ok := t.vocab[clean+"</w>"]; ok {
			ids = append(ids, id)
		} else if id, ok := t.vocab[clean]; ok {
			ids = append(ids, id)
		} else if t.uniVocab != nil && len(t.uniVocab.BPEMerges) > 0 {
			bpeSubwords := t.bpeTokenizeWord(clean)
			for _, sub := range bpeSubwords {
				if id, ok := t.vocab[sub]; ok {
					ids = append(ids, id)
				} else if id, ok := t.vocab[strings.TrimSuffix(sub, "</w>")]; ok {
					ids = append(ids, id)
				}
			}
		} else {
			rem := clean
			for len(rem) > 0 {
				matched := false
				for end := len(rem); end >= 1; end-- {
					sub := rem[:end]
					if id, ok := t.vocab[sub+"</w>"]; ok && end == len(rem) {
						ids = append(ids, id)
						rem = rem[end:]
						matched = true
						break
					}
					if id, ok := t.vocab[sub]; ok {
						ids = append(ids, id)
						rem = rem[end:]
						matched = true
						break
					}
				}
				if !matched {
					ch := string(rem[0])
					if id, ok := t.vocab[ch]; ok {
						ids = append(ids, id)
					} else if id, ok := t.vocab[ch+"</w>"]; ok {
						ids = append(ids, id)
					} else {
						ids = append(ids, 320)
					}
					rem = rem[1:]
				}
			}
		}
	}

	for _, p := range trailingPunct {
		pStr := string(p)
		if id, ok := t.vocab[pStr+"</w>"]; ok {
			ids = append(ids, id)
		} else if id, ok := t.vocab[pStr]; ok {
			ids = append(ids, id)
		}
	}

	return ids
}

func (t *CLIPTokenizer) bpeTokenizeWord(word string) []string {
	if len(word) == 0 {
		return nil
	}
	var wordChars []string
	runes := []rune(word)
	for i, r := range runes {
		ch := string(r)
		if i == len(runes)-1 {
			ch += "</w>"
		}
		wordChars = append(wordChars, ch)
	}

	for len(wordChars) > 1 {
		minRank := 1 << 30
		bestPairIdx := -1

		for i := 0; i < len(wordChars)-1; i++ {
			pairKey := wordChars[i] + " " + wordChars[i+1]
			if rank, ok := t.uniVocab.LookupMergeRank(pairKey); ok {
				if rank < minRank {
					minRank = rank
					bestPairIdx = i
				}
			}
		}

		if bestPairIdx == -1 {
			break
		}

		merged := wordChars[bestPairIdx] + wordChars[bestPairIdx+1]
		newChars := make([]string, 0, len(wordChars)-1)
		newChars = append(newChars, wordChars[:bestPairIdx]...)
		newChars = append(newChars, merged)
		newChars = append(newChars, wordChars[bestPairIdx+2:]...)
		wordChars = newChars
	}

	return wordChars
}
