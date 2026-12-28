package templates

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

const chonkSettings = `[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]`

func TestNemoChonkTemplate_Name(t *testing.T) {
	t.Run("name", func(t *testing.T) { assert.Equal(t, "nemochonk", NemoChonkTemplate{}.Name()) })
}

func TestNemoChonkTemplate_Format(t *testing.T) {
	runFormat(t, NemoChonkTemplate{}, []formatCase{
		{"plain prompt", "Hello", chonkSettings + "[INST]Hello[/INST]"},
		{"already formatted prompt", "[INST]Hello[/INST]", "[INST]Hello[/INST]"},
		{"raw prefix prompt", "<raw>Direct", "Direct"},
	})
}

func TestNemoChonkTemplate_FormatMessages(t *testing.T) {
	runMessages(t, NemoChonkTemplate{}, []messagesCase{
		{"full conversation", convo, "[SYSTEM_PROMPT]You are a helpful AI.[/SYSTEM_PROMPT]" + chonkSettings + "[INST]What is 2+2?[/INST]4</s>[INST]Add 3 to it.[/INST]"},
		{"messages of one role are one turn", []ChatMessage{{Role: "user", Content: "a"}, {Role: "user", Content: "b"}}, chonkSettings + "[INST]a\n\nb[/INST]"},
		{"reasoning of an earlier answer", []ChatMessage{{Role: "user", Content: "a"}, {Role: "model", Content: THINK_OPEN + "hm" + THINK_CLOSE + "\n\nb"}, {Role: "user", Content: "c"}},
			chonkSettings + "[INST]a[/INST][THINK]hm[/THINK]b</s>[INST]c[/INST]"},
		{"a tool result", []ChatMessage{{Role: "tool", Content: "7"}}, "[TOOL_RESULTS]7[/TOOL_RESULTS]"},
	})
	t.Run("another effort", func(t *testing.T) {
		assert.Equal(t, `[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]a[/INST]`, NemoChonkTemplate{Effort: "low"}.Format("a"))
	})
}

func TestNemoChonkTemplate_ReplyTokens(t *testing.T) {
	t.Run("reasoning is marked like that of other models", func(t *testing.T) {
		assert.Equal(t, map[string]string{"[THINK]": THINK_OPEN, "[/THINK]": THINK_CLOSE}, NemoChonkTemplate{}.ReplyTokens())
	})
}
