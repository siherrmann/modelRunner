package templates

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestSmolVLMTemplate_Name(t *testing.T) {
	t.Run("name", func(t *testing.T) { assert.Equal(t, "smolvlm", SmolVLMTemplate{}.Name()) })
}

func TestSmolVLMTemplate_Format(t *testing.T) {
	for name, c := range map[string][2]string{
		"one user turn":     {"hi", "<|im_start|>User: hi<end_of_utterance>\nAssistant:"},
		"an image":          {IMAGE_MARK + "what is it?", "<|im_start|>User:" + IMAGE_MARK + "what is it?<end_of_utterance>\nAssistant:"},
		"formatted already": {"<|im_start|>User: hi<end_of_utterance>\nAssistant:", "<|im_start|>User: hi<end_of_utterance>\nAssistant:"},
		"raw":               {"<raw>hi", "hi"},
	} {
		t.Run(name, func(t *testing.T) { assert.Equal(t, c[1], SmolVLMTemplate{}.Format(c[0])) })
	}
}

func TestSmolVLMTemplate_FormatMessages(t *testing.T) {
	t.Run("named speakers", func(t *testing.T) {
		assert.Equal(t, "<|im_start|>System: You are a helpful AI.<end_of_utterance>\nUser: What is 2+2?<end_of_utterance>\nAssistant: 4<end_of_utterance>\nUser: Add 3 to it.<end_of_utterance>\nAssistant:",
			SmolVLMTemplate{}.FormatMessages(convo))
	})
}
