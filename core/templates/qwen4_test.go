package templates

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestQwen4Template_Name(t *testing.T) {
	t.Run("name", func(t *testing.T) { assert.Equal(t, "qwen4", Qwen4Template{}.Name()) })
}

func TestQwen4Template_Format(t *testing.T) {
	runFormat(t, Qwen4Template{}, []formatCase{
		{"plain prompt", "Hello", "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>"},
		{"already formatted prompt", "<|im_start|>user\nHello<|im_end|>\n", "<|im_start|>user\nHello<|im_end|>\n"},
		{"raw prefix prompt", "<raw>Direct prompt", "Direct prompt"},
	})
}

func TestQwen4Template_FormatMessages(t *testing.T) {
	runMessages(t, Qwen4Template{Effort: "off"}, []messagesCase{
		{"no reasoning", convo[1:2], "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think></think>"},
	})
	const pre, post = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n", "<|im_start|>assistant\n<think>"
	runMessages(t, Qwen4Template{}, []messagesCase{
		{"system turn follows the effort turn", convo[:2], pre + "<|im_start|>system\nYou are a helpful AI.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n" + post},
		{"answer without reasoning", []ChatMessage{{Role: "model", Content: "4"}}, pre + "<|im_start|>assistant\n<think></think>4<|im_end|>\n" + post},
		{"generated answer with reasoning", []ChatMessage{{Role: "assistant", Content: "easy</think>4"}}, pre + "<|im_start|>assistant\n<think>easy</think>4<|im_end|>\n" + post},
	})
}
