package templates

import (
	"fmt"
	"strings"

	"github.com/siherrmann/modelrunner/core/media/audio"
	"github.com/siherrmann/modelrunner/core/media/image"
	"golang.org/x/text/cases"
	"golang.org/x/text/language"
)

// ChatMessage represents a single turn in a conversation.
type ChatMessage struct {
	Role    string // "system", "user", "assistant" or "model"
	Content string
	// Images and Audio are what the message shows and plays, see MarkMedia.
	Images []*image.File
	Audio  []*audio.Clip
}

// ChatTemplate defines the interface for formatting prompts according to model chat conventions.
type ChatTemplate interface {
	Name() string
	Format(prompt string) string
}

// MultiTurnChatTemplate extends ChatTemplate to format structured multi-turn conversations.
type MultiTurnChatTemplate interface {
	ChatTemplate
	FormatMessages(messages []ChatMessage) string
}

// Gemma4TurnTemplate formats prompts using the official Gemma 4 <|turn> tokens.
type Gemma4TurnTemplate struct{}

func (t Gemma4TurnTemplate) Name() string { return "gemma4_turn" }

func (t Gemma4TurnTemplate) Format(prompt string) string {
	if strings.HasPrefix(prompt, "<raw>") {
		return strings.TrimPrefix(prompt, "<raw>")
	}
	if strings.Contains(prompt, "<|turn>") {
		return prompt
	}
	return fmt.Sprintf("<|turn>user\n%s<turn|>\n<|turn>model\n", prompt)
}

func (t Gemma4TurnTemplate) FormatMessages(messages []ChatMessage) string {
	var sb strings.Builder
	for _, msg := range messages {
		role := strings.ToLower(msg.Role)
		if role == "assistant" {
			role = "model"
		} else if role != "system" && role != "model" {
			role = "user"
		}
		sb.WriteString(fmt.Sprintf("<|turn>%s\n%s<turn|>\n", role, msg.Content))
	}
	sb.WriteString("<|turn>model\n")
	return sb.String()
}

// Gemma2Template formats prompts using the standard Gemma 1/2 <start_of_turn> tokens.
type Gemma2Template struct{}

func (t Gemma2Template) Name() string { return "gemma2" }

func (t Gemma2Template) Format(prompt string) string {
	if strings.HasPrefix(prompt, "<raw>") {
		return strings.TrimPrefix(prompt, "<raw>")
	}
	if strings.Contains(prompt, "<start_of_turn>") {
		return prompt
	}
	return fmt.Sprintf("<start_of_turn>user\n%s<end_of_turn>\n<start_of_turn>model\n", prompt)
}

func (t Gemma2Template) FormatMessages(messages []ChatMessage) string {
	var sb strings.Builder
	for _, msg := range messages {
		role := strings.ToLower(msg.Role)
		if role == "assistant" {
			role = "model"
		} else if role != "system" && role != "model" {
			role = "user"
		}
		sb.WriteString(fmt.Sprintf("<start_of_turn>%s\n%s<end_of_turn>\n", role, msg.Content))
	}
	sb.WriteString("<start_of_turn>model\n")
	return sb.String()
}

// ChatMLTemplate formats prompts using the ChatML <|im_start|> tokens (e.g. Qwen, olmOCR).
type ChatMLTemplate struct {
	System string // the system turn of a conversation that has none; empty: there is no such turn
}

func (t ChatMLTemplate) Name() string { return "chatml" }

func (t ChatMLTemplate) Format(prompt string) string {
	if strings.HasPrefix(prompt, "<raw>") {
		return strings.TrimPrefix(prompt, "<raw>")
	}
	if strings.Contains(prompt, "<|im_start|>") {
		return prompt
	}
	return t.FormatMessages([]ChatMessage{{Role: "user", Content: prompt}})
}

func (t ChatMLTemplate) FormatMessages(messages []ChatMessage) string {
	var sb strings.Builder
	if t.System != "" && (len(messages) == 0 || !strings.EqualFold(messages[0].Role, "system")) {
		sb.WriteString("<|im_start|>system\n" + t.System + "<|im_end|>\n")
	}
	for _, msg := range messages {
		role := strings.ToLower(msg.Role)
		if role == "model" {
			role = "assistant"
		} else if role != "system" && role != "assistant" {
			role = "user"
		}
		sb.WriteString(fmt.Sprintf("<|im_start|>%s\n%s<|im_end|>\n", role, msg.Content))
	}
	sb.WriteString("<|im_start|>assistant\n")
	return sb.String()
}

// Llama3Template formats prompts using LLaMA 3 header tokens.
type Llama3Template struct{}

func (t Llama3Template) Name() string { return "llama3" }

func (t Llama3Template) Format(prompt string) string {
	if strings.HasPrefix(prompt, "<raw>") {
		return strings.TrimPrefix(prompt, "<raw>")
	}
	if strings.Contains(prompt, "<|start_header_id|>") {
		return prompt
	}
	return fmt.Sprintf("<|start_header_id|>user<|end_header_id|>\n\n%s<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n", prompt)
}

func (t Llama3Template) FormatMessages(messages []ChatMessage) string {
	var sb strings.Builder
	for _, msg := range messages {
		role := strings.ToLower(msg.Role)
		if role == "model" {
			role = "assistant"
		} else if role != "system" && role != "assistant" {
			role = "user"
		}
		sb.WriteString(fmt.Sprintf("<|start_header_id|>%s<|end_header_id|>\n\n%s<|eot_id|>", role, msg.Content))
	}
	sb.WriteString("<|start_header_id|>assistant<|end_header_id|>\n\n")
	return sb.String()
}

// RawTemplate returns the prompt unchanged.
type RawTemplate struct{}

func (t RawTemplate) Name() string { return "raw" }

func (t RawTemplate) Format(prompt string) string {
	return strings.TrimPrefix(prompt, "<raw>")
}

func (t RawTemplate) FormatMessages(messages []ChatMessage) string {
	var sb strings.Builder
	for _, msg := range messages {
		role := cases.Title(language.Und, cases.NoLower).String(msg.Role)
		if role == "" {
			role = "User"
		}
		sb.WriteString(fmt.Sprintf("%s: %s\n", role, msg.Content))
	}
	sb.WriteString("Assistant: ")
	return sb.String()
}

// TODO: add comment
func FormatChat(tmpl ChatTemplate, messages []ChatMessage) string {
	if mt, ok := tmpl.(MultiTurnChatTemplate); ok {
		return mt.FormatMessages(messages)
	}
	var sb strings.Builder
	for _, m := range messages {
		if sb.Len() > 0 {
			sb.WriteString("\n")
		}
		sb.WriteString(m.Content)
	}
	return tmpl.Format(sb.String())
}

// TokenLookup defines the method required to check if special tokens exist in vocabulary.
type TokenLookup interface {
	LookupToken(token string) int32
}

// TODO: add comment
func DetectTemplate(arch string, lookup TokenLookup) ChatTemplate {
	archLower := strings.ToLower(arch)

	if strings.Contains(archLower, "gemma4") || strings.Contains(archLower, "gemma-4") {
		if lookup != nil && lookup.LookupToken("<|turn>") >= 0 {
			return Gemma4TurnTemplate{}
		}
		if lookup != nil && lookup.LookupToken("<start_of_turn>") >= 0 {
			return Gemma2Template{}
		}
		return Gemma4TurnTemplate{}
	}

	if strings.Contains(archLower, "gemma") {
		if lookup != nil && lookup.LookupToken("<|turn>") >= 0 {
			return Gemma4TurnTemplate{}
		}
		if lookup != nil && lookup.LookupToken("<start_of_turn>") >= 0 {
			return Gemma2Template{}
		}
		return Gemma2Template{}
	}

	if strings.Contains(archLower, "flint") {
		return FlintTemplate{}
	}

	if strings.Contains(archLower, "inkling") {
		return InklingTemplate{}
	}

	if archLower == "qwen4" {
		return Qwen4Template{}
	}

	if archLower == "nemochonk" {
		return NemoChonkTemplate{}
	}

	if lookup != nil && lookup.LookupToken("<end_of_utterance>") >= 0 {
		return SmolVLMTemplate{}
	}

	if strings.HasPrefix(archLower, "qwen2vl") || strings.HasPrefix(archLower, "qwen2_5_vl") {
		return ChatMLTemplate{System: "You are a helpful assistant."}
	}

	if lookup != nil && lookup.LookupToken("<|im_start|>") >= 0 {
		return ChatMLTemplate{}
	}

	if lookup != nil && lookup.LookupToken("<|start_header_id|>") >= 0 {
		return Llama3Template{}
	}

	return RawTemplate{}
}

// FlintTemplate formats prompts for Recursive Flint (chat_template.jinja of RecursiveSI/flint): role tags without any
// end-of-turn marker, no BOS, the assistant turn opened by <|assistant|> (the model then emits its reasoning inside
// <think>...</think> before the answer). Tool preambles are not rendered.
type FlintTemplate struct{}

func (t FlintTemplate) Name() string { return "flint" }

func (t FlintTemplate) Format(prompt string) string {
	if strings.HasPrefix(prompt, "<raw>") {
		return strings.TrimPrefix(prompt, "<raw>")
	}
	if strings.Contains(prompt, "<|user|>") {
		return prompt
	}
	return "<|user|>" + flintText(prompt) + "<|assistant|>"
}

func (t FlintTemplate) FormatMessages(messages []ChatMessage) string {
	var sb strings.Builder
	for _, msg := range messages {
		switch strings.ToLower(msg.Role) {
		case "system":
			sb.WriteString("<|system|>" + flintText(msg.Content))
		case "assistant", "model":
			sb.WriteString("<|assistant|>" + msg.Content)
		default:
			sb.WriteString("<|user|>" + flintText(msg.Content))
		}
	}
	sb.WriteString("<|assistant|>")
	return sb.String()
}

// flintText is the template's flint_text macro: user-supplied text may not smuggle control tags into the prompt.
func flintText(s string) string {
	r := strings.NewReplacer(
		"\x00", "", "<think>", "", "</think>", "",
		"<|begin_of_text|>", "&lt;|begin_of_text|&gt;", "<|end_of_text|>", "&lt;|end_of_text|&gt;",
		"<|system|>", "&lt;|system|&gt;", "<|developer|>", "&lt;|developer|&gt;", "<|user|>", "&lt;|user|&gt;",
		"<|assistant|>", "&lt;|assistant|&gt;", "<|observation|>", "&lt;|observation|&gt;",
	)
	return r.Replace(s)
}

// INKLING_DEFAULT_THINKING_EFFORT is the thinking effort the Inkling 2 chat template states when the caller sets none.
const INKLING_DEFAULT_THINKING_EFFORT = 0.9

// InklingTemplate formats prompts for Inkling 2: every message is <|message_ROLE|><|content_text|>...<|end_message|>
// (roles system, user, model, tool), no BOS, a leading system message states the thinking effort, and the prompt ends
// with an open <|message_model|> (the model then writes <|content_thinking|>... and/or <|content_text|>...).
// ThinkingEffort <= 0 means INKLING_DEFAULT_THINKING_EFFORT.
type InklingTemplate struct {
	ThinkingEffort float64
}

func (t InklingTemplate) Name() string { return "inkling2" }

func (t InklingTemplate) Format(prompt string) string {
	if strings.HasPrefix(prompt, "<raw>") {
		return strings.TrimPrefix(prompt, "<raw>")
	}
	if strings.Contains(prompt, "<|message_") {
		return prompt
	}
	return t.FormatMessages([]ChatMessage{{Role: "user", Content: prompt}})
}

func (t InklingTemplate) FormatMessages(messages []ChatMessage) string {
	effort := t.ThinkingEffort
	if effort <= 0 {
		effort = INKLING_DEFAULT_THINKING_EFFORT
	}
	var sb strings.Builder
	fmt.Fprintf(&sb, "<|message_system|><|content_text|>Thinking effort level: %s<|end_message|>", strings.TrimRight(strings.TrimRight(fmt.Sprintf("%.2f", effort), "0"), "."))
	for _, msg := range messages {
		role := "user"
		switch strings.ToLower(msg.Role) {
		case "system", "developer":
			role = "system"
		case "assistant", "model":
			role = "model"
		case "tool", "ipython", "function":
			role = "tool"
		}
		sb.WriteString("<|message_" + role + "|><|content_text|>" + inklingText(msg.Content) + "<|end_message|>")
	}
	sb.WriteString("<|message_model|>")
	return sb.String()
}

// inklingText keeps user-supplied text from opening or closing a message of its own.
func inklingText(s string) string {
	r := strings.NewReplacer(
		"<|end_message|>", "&lt;|end_message|&gt;",
		"<|message_system|>", "&lt;|message_system|&gt;", "<|message_user|>", "&lt;|message_user|&gt;",
		"<|message_model|>", "&lt;|message_model|&gt;", "<|message_tool|>", "&lt;|message_tool|&gt;",
		"<|content_text|>", "&lt;|content_text|&gt;", "<|content_thinking|>", "&lt;|content_thinking|&gt;",
	)
	return r.Replace(s)
}
