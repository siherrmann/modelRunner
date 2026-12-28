package brain

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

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

func Test_stripThinking(t *testing.T) {
	t.Run("keeps what follows the last reasoning block", func(t *testing.T) {
		assert.Equal(t, "Paris", stripThinking("<think>a</think> b </think>\n Paris \n"))
	})
	t.Run("an answer cut inside the reasoning is empty", func(t *testing.T) {
		assert.Empty(t, stripThinking(" <think> hmm"))
	})
	t.Run("a plain answer is trimmed", func(t *testing.T) {
		assert.Equal(t, "Paris", stripThinking(" Paris\n"))
	})
}

func Test_commonPrefixLen(t *testing.T) {
	t.Run("stops at the first difference and at the shorter end", func(t *testing.T) {
		assert.Equal(t, 2, commonPrefixLen([]int32{1, 2, 3}, []int32{1, 2, 4}))
		assert.Equal(t, 2, commonPrefixLen([]int32{1, 2}, []int32{1, 2, 4}))
		assert.Zero(t, commonPrefixLen(nil, []int32{1}))
	})
}

func TestEndless_histBoundary(t *testing.T) {
	t.Run("is where the prompts of two different last messages part", func(t *testing.T) {
		e := tinyMemory(t)
		require.NoError(t, e.AppendTurns("alice", [][2]string{{"hello", "world"}}))
		prompt := func(msg string) []int32 {
			toks, err := e.MR.Tokenizer.Encode(templates.FormatChat(e.tmpl, append(e.hotMessages(""), templates.ChatMessage{Role: "user", Content: msg})), true, true)
			require.NoError(t, err)
			return toks
		}
		a, b := prompt("first question"), prompt("second one")
		assert.Equal(t, commonPrefixLen(a, b), e.histBoundary(a, "", "first question"))
		assert.Greater(t, e.histBoundary(a, "", "first question"), len("helloworld"))
	})
}
