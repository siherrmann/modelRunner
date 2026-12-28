package templates

import (
	"cmp"
	"strings"
)

// NemoChonkTemplate formats prompts like the chat template of Mistral 5 Nano: a settings block with the reasoning effort in front of the first user
// message, user turns between [INST] tags, and reasoning between [THINK] tags in front of an answer. The model opens and closes its reasoning
// itself; ReplyTokens gives it back in THINK_OPEN and THINK_CLOSE, and messages carry it like that.
type NemoChonkTemplate struct {
	Effort string // "low", "high" or "max"; empty is the checkpoint's default, "high"
}

// Name identifies the template.
func (t NemoChonkTemplate) Name() string { return "nemochonk" }

// Format wraps a bare prompt as a user message; a formatted one stays as it is.
func (t NemoChonkTemplate) Format(prompt string) string {
	if raw, ok := strings.CutPrefix(prompt, "<raw>"); ok {
		return raw
	}
	if strings.Contains(prompt, "[/INST]") {
		return prompt
	}
	return t.FormatMessages([]ChatMessage{{Role: "user", Content: prompt}})
}

// FormatMessages renders a conversation and leaves the answer to the model.
func (t NemoChonkTemplate) FormatMessages(messages []ChatMessage) string {
	var sb strings.Builder
	configured := false
	role := func(i int) string {
		if i < 0 || i >= len(messages) {
			return ""
		}
		switch r := strings.ToLower(messages[i].Role); r {
		case "system", "tool":
			return r
		case "assistant", "model":
			return "assistant"
		}
		return "user"
	}
	for i, msg := range messages {
		first, last := role(i-1) != role(i), role(i+1) != role(i)
		joint := ""
		if !first {
			joint = "\n\n"
		}
		switch role(i) {
		case "system":
			sb.WriteString("[SYSTEM_PROMPT]" + msg.Content + "[/SYSTEM_PROMPT]")
		case "tool":
			sb.WriteString("[TOOL_RESULTS]" + msg.Content + "[/TOOL_RESULTS]")
		case "assistant":
			content := strings.TrimSpace(msg.Content)
			if reasoning, answer, ok := strings.Cut(strings.TrimPrefix(content, THINK_OPEN), THINK_CLOSE); ok {
				content = strings.TrimSpace(answer)
				if reasoning = strings.TrimSpace(reasoning); reasoning != "" {
					content = "[THINK]" + reasoning + "[/THINK]" + content
				}
			}
			sb.WriteString(joint + content)
			if last {
				sb.WriteString("</s>")
			}
		default:
			if !configured {
				configured = true
				sb.WriteString(`[MODEL_SETTINGS]{"reasoning_effort": "` + cmp.Or(t.Effort, "high") + `"}[/MODEL_SETTINGS]`)
			}
			if first {
				sb.WriteString("[INST]")
			}
			sb.WriteString(joint + msg.Content)
			if last {
				sb.WriteString("[/INST]")
			}
		}
	}
	return sb.String()
}

// ReplyTokens is the text of the tokens that structure an answer.
func (t NemoChonkTemplate) ReplyTokens() map[string]string {
	return map[string]string{"[THINK]": THINK_OPEN, "[/THINK]": THINK_CLOSE}
}
