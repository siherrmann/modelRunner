package templates

import "strings"

// SmolVLMTemplate formats prompts for SmolVLM and Idefics 3: named speakers, turns that end with <end_of_utterance>.
type SmolVLMTemplate struct{}

func (t SmolVLMTemplate) Name() string { return "smolvlm" }

// Format makes one user turn of the prompt unless it is formatted already.
func (t SmolVLMTemplate) Format(prompt string) string {
	if strings.HasPrefix(prompt, "<raw>") {
		return strings.TrimPrefix(prompt, "<raw>")
	}
	if strings.Contains(prompt, "<end_of_utterance>") {
		return prompt
	}
	return t.FormatMessages([]ChatMessage{{Role: "user", Content: prompt}})
}

// FormatMessages renders the turns and opens the answer. A turn that starts with an image has no space behind the speaker.
func (t SmolVLMTemplate) FormatMessages(messages []ChatMessage) string {
	var sb strings.Builder
	sb.WriteString("<|im_start|>")
	for _, msg := range messages {
		switch strings.ToLower(msg.Role) {
		case "system":
			sb.WriteString("System:")
		case "assistant", "model":
			sb.WriteString("Assistant:")
		default:
			sb.WriteString("User:")
		}
		if !strings.HasPrefix(msg.Content, IMAGE_MARK) {
			sb.WriteString(" ")
		}
		sb.WriteString(msg.Content + "<end_of_utterance>\n")
	}
	sb.WriteString("Assistant:")
	return sb.String()
}
