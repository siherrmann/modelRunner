package audio

import (
	"strconv"
	"strings"
	"unicode/utf8"
)

// SentencePieceDecoder decodes subword token IDs into fluent English text using SentencePiece BPE/Unigram rules.
type SentencePieceDecoder struct {
	Vocab   []string
	BlankID int
}

// TODO: add comment
func NewSentencePieceDecoder(vocab []string, blankID int) *SentencePieceDecoder {
	return &SentencePieceDecoder{
		Vocab:   vocab,
		BlankID: blankID,
	}
}

// TODO: add comment
func IsSpecialToken(tokenStr string) bool {
	if tokenStr == "" {
		return true
	}
	switch tokenStr {
	case "<blank>", "<pad>", "<s>", "</s>", "<unk>", "<sos>", "<eos>", "<mask*>", "<|endoftext|>", "<|startoftranscript|>":
		return true
	}
	if strings.HasPrefix(tokenStr, "<") && strings.HasSuffix(tokenStr, ">") && !isByteFallback(tokenStr) {
		return true
	}
	return false
}

func isByteFallback(s string) bool {
	return len(s) == 6 && strings.HasPrefix(s, "<0x") && strings.HasSuffix(s, ">")
}

func parseByteFallback(s string) (byte, bool) {
	if !isByteFallback(s) {
		return 0, false
	}
	hexVal := s[3:5]
	val, err := strconv.ParseUint(hexVal, 16, 8)
	if err != nil {
		return 0, false
	}
	return byte(val), true
}

// TODO: add comment
func (d *SentencePieceDecoder) DecodeSubwordTokens(tokens []int) string {
	if len(d.Vocab) == 0 {
		return ""
	}

	var sb strings.Builder
	var pendingBytes []byte

	flushPendingBytes := func() {
		if len(pendingBytes) > 0 {
			if utf8.Valid(pendingBytes) {
				sb.WriteString(string(pendingBytes))
			} else {
				sb.WriteString(string(pendingBytes))
			}
			pendingBytes = nil
		}
	}

	for _, id := range tokens {
		if id < 0 || id >= len(d.Vocab) || id == d.BlankID {
			continue
		}

		rawTok := d.Vocab[id]
		if IsSpecialToken(rawTok) {
			continue
		}

		if b, ok := parseByteFallback(rawTok); ok {
			pendingBytes = append(pendingBytes, b)
			continue
		}

		flushPendingBytes()

		tokStr := strings.ReplaceAll(rawTok, "\u2581", " ")
		tokStr = strings.ReplaceAll(tokStr, " ", " ")

		if strings.HasPrefix(tokStr, "##") {
			sb.WriteString(strings.TrimPrefix(tokStr, "##"))
			continue
		}

		sb.WriteString(tokStr)
	}

	flushPendingBytes()

	res := sb.String()

	for strings.Contains(res, "  ") {
		res = strings.ReplaceAll(res, "  ", " ")
	}

	return strings.TrimSpace(res)
}
