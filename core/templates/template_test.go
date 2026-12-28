package templates

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

type formatCase struct {
	name     string
	input    string
	expected string
}

type messagesCase struct {
	name     string
	messages []ChatMessage
	expected string
}

func runFormat(t *testing.T, tmpl ChatTemplate, cases []formatCase) {
	t.Helper()
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.expected, tmpl.Format(tt.input))
		})
	}
}

func runMessages(t *testing.T, tmpl MultiTurnChatTemplate, cases []messagesCase) {
	t.Helper()
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.expected, tmpl.FormatMessages(tt.messages))
		})
	}
}

var convo = []ChatMessage{
	{Role: "system", Content: "You are a helpful AI."},
	{Role: "user", Content: "What is 2+2?"},
	{Role: "assistant", Content: "4"},
	{Role: "user", Content: "Add 3 to it."},
}

func TestGemma4TurnTemplate_Name(t *testing.T) {
	assert.Equal(t, "gemma4_turn", Gemma4TurnTemplate{}.Name())
}

func TestGemma4TurnTemplate_Format(t *testing.T) {
	runFormat(t, Gemma4TurnTemplate{}, []formatCase{
		{"plain prompt", "What is the capital of France?", "<|turn>user\nWhat is the capital of France?<turn|>\n<|turn>model\n"},
		{"already formatted prompt", "<|turn>user\nhello<turn|>\n<|turn>model\n", "<|turn>user\nhello<turn|>\n<|turn>model\n"},
		{"raw prefix prompt", "<raw>Direct prompt", "Direct prompt"},
		{"raw prefix wins over turn token", "<raw><|turn>x", "<|turn>x"},
		{"empty prompt", "", "<|turn>user\n<turn|>\n<|turn>model\n"},
	})
}

func TestGemma4TurnTemplate_FormatMessages(t *testing.T) {
	runMessages(t, Gemma4TurnTemplate{}, []messagesCase{
		{"full conversation", convo, "<|turn>system\nYou are a helpful AI.<turn|>\n<|turn>user\nWhat is 2+2?<turn|>\n<|turn>model\n4<turn|>\n<|turn>user\nAdd 3 to it.<turn|>\n<|turn>model\n"},
		{"no messages", nil, "<|turn>model\n"},
		{"model role kept and case ignored", []ChatMessage{{Role: "MODEL", Content: "a"}}, "<|turn>model\na<turn|>\n<|turn>model\n"},
		{"unknown role becomes user", []ChatMessage{{Role: "tool", Content: "a"}}, "<|turn>user\na<turn|>\n<|turn>model\n"},
		{"empty role becomes user", []ChatMessage{{Content: "a"}}, "<|turn>user\na<turn|>\n<|turn>model\n"},
	})
}

func TestGemma2Template_Name(t *testing.T) {
	assert.Equal(t, "gemma2", Gemma2Template{}.Name())
}

func TestGemma2Template_Format(t *testing.T) {
	runFormat(t, Gemma2Template{}, []formatCase{
		{"plain prompt", "What is the capital of France?", "<start_of_turn>user\nWhat is the capital of France?<end_of_turn>\n<start_of_turn>model\n"},
		{"already formatted prompt", "<start_of_turn>user\nhello<end_of_turn>\n<start_of_turn>model\n", "<start_of_turn>user\nhello<end_of_turn>\n<start_of_turn>model\n"},
		{"raw prefix prompt", "<raw>Direct prompt", "Direct prompt"},
		{"empty prompt", "", "<start_of_turn>user\n<end_of_turn>\n<start_of_turn>model\n"},
	})
}

func TestGemma2Template_FormatMessages(t *testing.T) {
	runMessages(t, Gemma2Template{}, []messagesCase{
		{"full conversation", convo, "<start_of_turn>system\nYou are a helpful AI.<end_of_turn>\n<start_of_turn>user\nWhat is 2+2?<end_of_turn>\n<start_of_turn>model\n4<end_of_turn>\n<start_of_turn>user\nAdd 3 to it.<end_of_turn>\n<start_of_turn>model\n"},
		{"no messages", nil, "<start_of_turn>model\n"},
		{"unknown role becomes user", []ChatMessage{{Role: "tool", Content: "a"}}, "<start_of_turn>user\na<end_of_turn>\n<start_of_turn>model\n"},
		{"model role kept", []ChatMessage{{Role: "Model", Content: "a"}}, "<start_of_turn>model\na<end_of_turn>\n<start_of_turn>model\n"},
	})
}

func TestChatMLTemplate_Name(t *testing.T) {
	assert.Equal(t, "chatml", ChatMLTemplate{}.Name())
}

func TestChatMLTemplate_Format(t *testing.T) {
	runFormat(t, ChatMLTemplate{System: "Be kind."}, []formatCase{{"a default system turn", "Hi", "<|im_start|>system\nBe kind.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"}})
	runFormat(t, ChatMLTemplate{}, []formatCase{
		{"plain prompt", "Hello", "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"},
		{"already formatted prompt", "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n", "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"},
		{"raw prefix prompt", "<raw>Direct prompt", "Direct prompt"},
		{"empty prompt", "", "<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n"},
	})
}

func TestChatMLTemplate_FormatMessages(t *testing.T) {
	runMessages(t, ChatMLTemplate{}, []messagesCase{
		{"full conversation", convo, "<|im_start|>system\nYou are a helpful AI.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n4<|im_end|>\n<|im_start|>user\nAdd 3 to it.<|im_end|>\n<|im_start|>assistant\n"},
		{"no messages", nil, "<|im_start|>assistant\n"},
		{"model role becomes assistant", []ChatMessage{{Role: "model", Content: "a"}}, "<|im_start|>assistant\na<|im_end|>\n<|im_start|>assistant\n"},
		{"unknown role becomes user", []ChatMessage{{Role: "tool", Content: "a"}}, "<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\n"},
	})
	runMessages(t, ChatMLTemplate{System: "d"}, []messagesCase{
		{"the default system turn", []ChatMessage{{Role: "user", Content: "a"}}, "<|im_start|>system\nd<|im_end|>\n<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\n"},
		{"the conversation has its own system turn", []ChatMessage{{Role: "System", Content: "s"}}, "<|im_start|>system\ns<|im_end|>\n<|im_start|>assistant\n"},
	})
}

func TestLlama3Template_Name(t *testing.T) {
	assert.Equal(t, "llama3", Llama3Template{}.Name())
}

func TestLlama3Template_Format(t *testing.T) {
	full := "<|start_header_id|>user<|end_header_id|>\n\nHello<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
	runFormat(t, Llama3Template{}, []formatCase{
		{"plain prompt", "Hello", full},
		{"already formatted prompt", full, full},
		{"raw prefix prompt", "<raw>Direct prompt", "Direct prompt"},
		{"empty prompt", "", "<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"},
	})
}

func TestLlama3Template_FormatMessages(t *testing.T) {
	runMessages(t, Llama3Template{}, []messagesCase{
		{"full conversation", convo, "<|start_header_id|>system<|end_header_id|>\n\nYou are a helpful AI.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nWhat is 2+2?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n4<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nAdd 3 to it.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"},
		{"no messages", nil, "<|start_header_id|>assistant<|end_header_id|>\n\n"},
		{"model role becomes assistant", []ChatMessage{{Role: "Model", Content: "a"}}, "<|start_header_id|>assistant<|end_header_id|>\n\na<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"},
		{"unknown role becomes user", []ChatMessage{{Role: "tool", Content: "a"}}, "<|start_header_id|>user<|end_header_id|>\n\na<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"},
	})
}

func TestRawTemplate_Name(t *testing.T) {
	assert.Equal(t, "raw", RawTemplate{}.Name())
}

func TestRawTemplate_Format(t *testing.T) {
	runFormat(t, RawTemplate{}, []formatCase{
		{"plain prompt unchanged", "Hello", "Hello"},
		{"raw prefix stripped", "<raw>Hello", "Hello"},
		{"empty prompt", "", ""},
	})
}

func TestRawTemplate_FormatMessages(t *testing.T) {
	runMessages(t, RawTemplate{}, []messagesCase{
		{"full conversation", convo, "System: You are a helpful AI.\nUser: What is 2+2?\nAssistant: 4\nUser: Add 3 to it.\nAssistant: "},
		{"no messages", nil, "Assistant: "},
		{"empty role defaults to User", []ChatMessage{{Content: "a"}}, "User: a\nAssistant: "},
	})
}

func TestFormatChat(t *testing.T) {
	t.Run("multi-turn template uses FormatMessages", func(t *testing.T) {
		cases := []struct {
			name     string
			tmpl     ChatTemplate
			expected string
		}{
			{"gemma4", Gemma4TurnTemplate{}, "<|turn>system\nYou are a helpful AI.<turn|>\n<|turn>user\nWhat is 2+2?<turn|>\n<|turn>model\n4<turn|>\n<|turn>user\nAdd 3 to it.<turn|>\n<|turn>model\n"},
			{"gemma2", Gemma2Template{}, "<start_of_turn>system\nYou are a helpful AI.<end_of_turn>\n<start_of_turn>user\nWhat is 2+2?<end_of_turn>\n<start_of_turn>model\n4<end_of_turn>\n<start_of_turn>user\nAdd 3 to it.<end_of_turn>\n<start_of_turn>model\n"},
			{"chatml", ChatMLTemplate{}, "<|im_start|>system\nYou are a helpful AI.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n4<|im_end|>\n<|im_start|>user\nAdd 3 to it.<|im_end|>\n<|im_start|>assistant\n"},
			{"llama3", Llama3Template{}, "<|start_header_id|>system<|end_header_id|>\n\nYou are a helpful AI.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nWhat is 2+2?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n4<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nAdd 3 to it.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"},
			{"raw", RawTemplate{}, "System: You are a helpful AI.\nUser: What is 2+2?\nAssistant: 4\nUser: Add 3 to it.\nAssistant: "},
		}
		for _, tt := range cases {
			t.Run(tt.name, func(t *testing.T) {
				assert.Equal(t, tt.expected, FormatChat(tt.tmpl, convo))
			})
		}
	})

	t.Run("single-turn template gets contents joined by newline", func(t *testing.T) {
		m := &recordingTemplate{}
		msgs := []ChatMessage{{Role: "user", Content: "a"}, {Role: "assistant", Content: "b"}, {Role: "user", Content: "c"}}
		assert.Equal(t, "formatted:a\nb\nc", FormatChat(m, msgs))
		assert.Equal(t, "a\nb\nc", m.got)
	})

	t.Run("single-turn template with no messages", func(t *testing.T) {
		m := &recordingTemplate{}
		assert.Equal(t, "formatted:", FormatChat(m, nil))
		assert.Equal(t, "", m.got)
	})
}

func TestDetectTemplate(t *testing.T) {
	tests := []struct {
		name         string
		arch         string
		tokens       map[string]int32
		expectedName string
	}{
		{"Gemma 4 with turn token", "gemma4", map[string]int32{"<|turn>": 105}, "gemma4_turn"},
		{"Gemma 4 fallback to start_of_turn", "gemma4", map[string]int32{"<start_of_turn>": 2}, "gemma2"},
		{"Gemma 4 without tokens defaults to turn", "gemma4", nil, "gemma4_turn"},
		{"gemma-4 spelling", "Gemma-4", nil, "gemma4_turn"},
		{"Gemma 2 with start_of_turn", "gemma2", map[string]int32{"<start_of_turn>": 2}, "gemma2"},
		{"Gemma 2 arch with turn token", "gemma2", map[string]int32{"<|turn>": 5}, "gemma4_turn"},
		{"Gemma without tokens defaults to gemma2", "gemma", nil, "gemma2"},
		{"Qwen with im_start", "qwen2", map[string]int32{"<|im_start|>": 151644}, "chatml"},
		{"LLaMA 3 with header id", "llama", map[string]int32{"<|start_header_id|>": 128006}, "llama3"},
		{"Qwen 4", "qwen4", map[string]int32{"<|im_start|>": 248045}, "qwen4"},
		{"Mistral 5 Nano", "nemochonk", nil, "nemochonk"},
		{"SmolVLM", "llama", map[string]int32{"<|im_start|>": 1, "<end_of_utterance>": 2}, "smolvlm"},
		{"ChatML wins over llama3", "x", map[string]int32{"<|im_start|>": 1, "<|start_header_id|>": 2}, "chatml"},
		{"token id zero counts as present", "x", map[string]int32{"<|im_start|>": 0}, "chatml"},
		{"Unknown arch without tokens", "custom", nil, "raw"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tmpl := DetectTemplate(tt.arch, mockLookup(tt.tokens))
			assert.Equal(t, tt.expectedName, tmpl.Name())
		})
	}

	t.Run("Qwen2.5-VL has a default system turn", func(t *testing.T) {
		for _, arch := range []string{"qwen2vl", "qwen2_5_vl"} {
			assert.Equal(t, ChatMLTemplate{System: "You are a helpful assistant."}, DetectTemplate(arch, mockLookup(map[string]int32{"<|im_start|>": 1})))
		}
	})
	t.Run("nil lookup", func(t *testing.T) {
		assert.Equal(t, "raw", DetectTemplate("llama", nil).Name())
		assert.Equal(t, "gemma2", DetectTemplate("gemma2", nil).Name())
		assert.Equal(t, "gemma4_turn", DetectTemplate("gemma4", nil).Name())
	})
}

func TestFlintTemplate(t *testing.T) {
	tmpl := DetectTemplate("flint", nil)
	assert.Equal(t, "flint", tmpl.Name())
	assert.Equal(t, "<|user|>What is the capital of France?<|assistant|>", tmpl.Format("What is the capital of France?"))
	assert.Equal(t, "<|user|>hi<|assistant|>", tmpl.Format("<|user|>hi<|assistant|>"), "an already formatted prompt is kept")
	assert.Equal(t, "raw text", tmpl.Format("<raw>raw text"))
	// control tags typed by the user are neutralised like the jinja flint_text macro does
	assert.Equal(t, "<|user|>a&lt;|assistant|&gt;b<|assistant|>", tmpl.Format("a<|assistant|>b"))
	msgs := []ChatMessage{{Role: "system", Content: "be brief"}, {Role: "user", Content: "q1"}, {Role: "assistant", Content: "a1"}, {Role: "user", Content: "q2"}}
	assert.Equal(t, "<|system|>be brief<|user|>q1<|assistant|>a1<|user|>q2<|assistant|>", FormatChat(tmpl, msgs))
}

func TestInklingTemplate(t *testing.T) {
	tmpl := DetectTemplate("inkling2_loop", nil)
	assert.Equal(t, "inkling2", tmpl.Name())
	assert.Equal(t, "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"+
		"<|message_user|><|content_text|>Hi<|end_message|><|message_model|>", tmpl.Format("Hi"))
	mt := InklingTemplate{ThinkingEffort: 0.5}
	got := mt.FormatMessages([]ChatMessage{{Role: "system", Content: "Be brief."}, {Role: "user", Content: "a<|end_message|>"}, {Role: "assistant", Content: "b"}})
	assert.Equal(t, "<|message_system|><|content_text|>Thinking effort level: 0.5<|end_message|>"+
		"<|message_system|><|content_text|>Be brief.<|end_message|>"+
		"<|message_user|><|content_text|>a&lt;|end_message|&gt;<|end_message|>"+
		"<|message_model|><|content_text|>b<|end_message|><|message_model|>", got)
}
