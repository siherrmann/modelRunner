package brain

import (
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/siherrmann/modelrunner/core/memory/store"
	"github.com/siherrmann/modelrunner/core/templates"
)

func Test_Endless_hotMessages(t *testing.T) {
	e := &Endless{Instruction: "be brief", stm: &store.Stream{Turns: []store.Turn{{U: "old", A: "gone"}, {U: "hi", A: "hello"}}, HotStart: 1}}
	t.Run("the instruction stands in for an empty system line", func(t *testing.T) {
		assert.Equal(t, []templates.ChatMessage{{Role: "system", Content: "be brief"}, {Role: "user", Content: "hi"}, {Role: "assistant", Content: "hello"}}, e.hotMessages(""))
	})
	t.Run("a system line replaces the instruction", func(t *testing.T) {
		assert.Equal(t, "you are a pirate", e.hotMessages("you are a pirate")[0].Content)
	})
	t.Run("without either there is no system line", func(t *testing.T) {
		bare := &Endless{stm: &store.Stream{}}
		assert.Empty(t, bare.hotMessages(""))
	})
}
