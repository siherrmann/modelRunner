package templates

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestOpensReasoning(t *testing.T) {
	t.Run("a template that opens it", func(t *testing.T) {
		assert.True(t, OpensReasoning(Qwen4Template{}.Format("Hello")))
	})
	t.Run("a template that leaves it to the model", func(t *testing.T) {
		assert.False(t, OpensReasoning(ChatMLTemplate{}.Format("Hello")))
		assert.False(t, OpensReasoning(FlintTemplate{}.Format("Hello")))
	})
}
