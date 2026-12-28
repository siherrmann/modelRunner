package gguf

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestReader_AddsBOS(t *testing.T) {
	for _, c := range []struct {
		name, model, pre string
		key              any
		want             bool
	}{
		{"SentencePiece default", "llama", "", nil, true},
		{"SentencePiece, key says no", "llama", "", false, false},
		{"Qwen default", "gpt2", "qwen35", nil, false},
		{"SmolLM default", "gpt2", "smollm", nil, false},
		{"Inkling 2 default", "gpt2", "inkling2", nil, false},
		{"Llama 3 default", "gpt2", "llama-bpe", nil, true},
		{"byte-level BPE, key says yes", "gpt2", "qwen2", true, true},
	} {
		t.Run(c.name, func(t *testing.T) {
			meta := map[string]any{"tokenizer.ggml.model": c.model, "tokenizer.ggml.pre": c.pre}
			if c.key != nil {
				meta["tokenizer.ggml.add_bos_token"] = c.key
			}
			assert.Equal(t, c.want, parseSynthetic(t, meta, nil).AddsBOS())
		})
	}
}
