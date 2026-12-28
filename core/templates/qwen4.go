package templates

import (
	"cmp"
	"strings"
)

// Qwen4Template formats prompts like the chat template of the Qwen 4 checkpoints: ChatML behind a system turn that names the reasoning effort,
// and an assistant turn opened with <think> (the model closes it with </think> before the answer).
type Qwen4Template struct {
	Effort string // "low", "high", "xhigh" or "off" (the answer starts at once); empty is the checkpoint's default, "high"
}

func (t Qwen4Template) Name() string { return "qwen4" }

func (t Qwen4Template) Format(prompt string) string {
	if strings.HasPrefix(prompt, "<raw>") {
		return strings.TrimPrefix(prompt, "<raw>")
	}
	if strings.Contains(prompt, "<|im_start|>") {
		return prompt
	}
	return t.FormatMessages([]ChatMessage{{Role: "user", Content: prompt}})
}

func (t Qwen4Template) FormatMessages(messages []ChatMessage) string {
	var sb strings.Builder
	sb.WriteString("<|im_start|>system\nReasoning effort is set to " + cmp.Or(t.Effort, "high") + ".<|im_end|>\n")
	for _, msg := range messages {
		role, content := strings.ToLower(msg.Role), msg.Content
		switch role {
		case "system":
		case "assistant", "model":
			role, content = "assistant", strings.TrimPrefix(strings.TrimSpace(content), "<think>")
			if !strings.Contains(content, "</think>") {
				content = "</think>" + content // an answer without its reasoning
			}
			content = "<think>" + content
		default:
			role = "user"
		}
		sb.WriteString("<|im_start|>" + role + "\n" + content + "<|im_end|>\n")
	}
	sb.WriteString("<|im_start|>assistant\n<think>")
	if t.Effort == "off" {
		sb.WriteString("</think>")
	}
	return sb.String()
}
