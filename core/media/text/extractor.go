package text

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"

	"github.com/siherrmann/modelrunner/core/formats/gguf"
)

// TODO: add comment
func ExtractFromGGUF(reader *gguf.Reader) (*UnifiedVocabulary, error) {
	if reader == nil {
		return nil, fmt.Errorf("reader is nil")
	}

	modelTypeStr, _ := reader.GetMetadataString("tokenizer.ggml.model")
	modelType := MODEL_TYPE_BPE
	if strings.Contains(strings.ToLower(modelTypeStr), "llama") || strings.Contains(strings.ToLower(modelTypeStr), "unigram") {
		modelType = MODEL_TYPE_UNIGRAM
	}

	vocab := NewUnifiedVocabulary(modelType)

	tokens, ok := reader.GetMetadataStringSlice("tokenizer.ggml.tokens")
	if !ok || len(tokens) == 0 {
		tokens, ok = reader.GetMetadataStringSlice("clip.tokenizer.tokens")
	}
	if !ok || len(tokens) == 0 {
		if rawMeta := reader.Metadata(); rawMeta != nil {
			if tokensVal, exists := rawMeta["tokenizer.ggml.tokens"]; exists {
				if arr, isArr := tokensVal.Value.([]any); isArr {
					tokens = make([]string, len(arr))
					for i, item := range arr {
						if s, isStr := item.(string); isStr {
							tokens[i] = s
						}
					}
					ok = true
				}
			}
		}
	}

	scores, _ := reader.GetMetadataFloat32Slice("tokenizer.ggml.scores")

	if ok && len(tokens) > 0 {
		for id, tok := range tokens {
			var sc float32 = 0.0
			if len(scores) > id {
				sc = scores[id]
			}
			vocab.AddToken(tok, id, sc)
		}
	}

	if merges, okM := reader.GetMetadataStringSlice("tokenizer.ggml.merges"); okM && len(merges) > 0 {
		for rank, merge := range merges {
			vocab.AddMerge(merge, rank)
		}
	}

	if bos, okB := reader.GetMetadataUint32("tokenizer.ggml.bos_token_id"); okB {
		vocab.SpecialTokens.BOS = int(bos)
	}
	if eos, okE := reader.GetMetadataUint32("tokenizer.ggml.eos_token_id"); okE {
		vocab.SpecialTokens.EOS = int(eos)
	}
	if pad, okP := reader.GetMetadataUint32("tokenizer.ggml.padding_token_id"); okP {
		vocab.SpecialTokens.PAD = int(pad)
	}
	if unk, okU := reader.GetMetadataUint32("tokenizer.ggml.unknown_token_id"); okU {
		vocab.SpecialTokens.UNK = int(unk)
	}

	return vocab, nil
}

// ExtractFromJSON loads vocabulary token mappings from a HuggingFace tokenizer.json or vocab.json file.
// addedToken mirrors one entry of a HuggingFace tokenizer.json's top-level
// "added_tokens" array -- the chat-template/control tokens (<|im_start|>,
// <|im_end|>, <|endoftext|>, ...) that live OUTSIDE the base BPE "vocab"
// table entirely, each with its own real (usually large) id.
type addedToken struct {
	ID      int    `json:"id"`
	Content string `json:"content"`
	Special bool   `json:"special"`
}

// TODO: add comment
func applyAddedTokens(vocab *UnifiedVocabulary, rawDict map[string]json.RawMessage) {
	addedBytes, ok := rawDict["added_tokens"]
	if !ok {
		return
	}
	var added []addedToken
	if err := json.Unmarshal(addedBytes, &added); err != nil {
		return
	}
	for _, t := range added {
		if t.Content == "" {
			continue
		}
		vocab.AddToken(t.Content, t.ID, 0.0)
	}
}

func ExtractFromJSON(jsonPath string) (*UnifiedVocabulary, error) {
	data, err := os.ReadFile(jsonPath) // #nosec G304 -- the caller names the file
	if err != nil {
		return nil, fmt.Errorf("failed to read tokenizer json file: %w", err)
	}

	vocab := NewUnifiedVocabulary(MODEL_TYPE_BPE)

	var directMap map[string]int
	if err := json.Unmarshal(data, &directMap); err == nil && len(directMap) > 0 {
		for tok, id := range directMap {
			vocab.AddToken(tok, id, 0.0)
		}
		return vocab, nil
	}

	var rawDict map[string]json.RawMessage
	if err := json.Unmarshal(data, &rawDict); err == nil {
		if vocabBytes, ok := rawDict["vocab"]; ok {
			var tokenMap map[string]int
			if err := json.Unmarshal(vocabBytes, &tokenMap); err == nil {
				for tok, id := range tokenMap {
					vocab.AddToken(tok, id, 0.0)
				}
				applyAddedTokens(vocab, rawDict)
				return vocab, nil
			}
		}
		if modelBytes, ok := rawDict["model"]; ok {
			var modelObj map[string]json.RawMessage
			if err := json.Unmarshal(modelBytes, &modelObj); err == nil {
				if vocabBytes, ok := modelObj["vocab"]; ok {
					var tokenMap map[string]int
					if err := json.Unmarshal(vocabBytes, &tokenMap); err == nil {
						for tok, id := range tokenMap {
							vocab.AddToken(tok, id, 0.0)
						}
						applyAddedTokens(vocab, rawDict)
						return vocab, nil
					}
				}
			}
		}
	}

	return vocab, nil
}

// TODO: add comment
func ExtractFromMerges(mergesPath string, vocab *UnifiedVocabulary) error {
	if vocab == nil {
		return fmt.Errorf("vocab is nil")
	}
	data, err := os.ReadFile(mergesPath) // #nosec G304 -- the caller names the file
	if err != nil {
		return fmt.Errorf("failed to read merges file: %w", err)
	}

	lines := strings.Split(string(data), "\n")
	rank := 0
	for _, line := range lines {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" || strings.HasPrefix(trimmed, "#") {
			continue
		}
		vocab.AddMerge(trimmed, rank)
		rank++
	}
	return nil
}

// TODO: add comment
func ExtractCLIPVocabulary(vocabPath, mergesPath string) (*UnifiedVocabulary, error) {
	vocab, err := ExtractFromJSON(vocabPath)
	if err != nil {
		return nil, err
	}
	if mergesPath != "" {
		_ = ExtractFromMerges(mergesPath, vocab)
	}
	return vocab, nil
}

// TODO: add comment
func ExtractWithFallback(reader *gguf.Reader, jsonPath string, fallbackFn func(*UnifiedVocabulary)) *UnifiedVocabulary {
	if reader != nil {
		if v, err := ExtractFromGGUF(reader); err == nil && v.Size() > 0 {
			return v
		}
	}
	if jsonPath != "" {
		if v, err := ExtractFromJSON(jsonPath); err == nil && v.Size() > 0 {
			return v
		}
	}
	v := NewUnifiedVocabulary(MODEL_TYPE_BPE)
	if fallbackFn != nil {
		fallbackFn(v)
	}
	return v
}
