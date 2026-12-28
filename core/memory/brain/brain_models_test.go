package brain

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/templates"
)

func Test_thinkSuffix(t *testing.T) {
	mr := tinyFlint(t)
	t.Run("a model without a reasoning token gets no block", func(t *testing.T) {
		assert.Empty(t, thinkSuffix(mr, true))
	})
	t.Run("a model with one gets the closed block only when asked", func(t *testing.T) {
		vocab := append(make([]string, 0, 4), "<unk>", "<think>", "a", "b")
		thinking := &llm.ModelRunner{Tokenizer: newTokenizer(t, vocab)}
		assert.Equal(t, "<think>\n\n</think>\n\n", thinkSuffix(thinking, true))
		assert.Empty(t, thinkSuffix(thinking, false))
	})
}

func Test_oneShot(t *testing.T) {
	mr := tinyFlint(t)
	tmpl := templates.DetectTemplate("flint", mr.Tokenizer)
	t.Run("the answer is reproducible, bounded and reported", func(t *testing.T) {
		var st llm.BatchedStats
		a, err := oneShot(context.Background(), mr, tmpl, "hello", "", false, 3, &st)
		require.NoError(t, err)
		b, err := oneShot(context.Background(), mr, tmpl, "hello", "", false, 3, nil)
		require.NoError(t, err)
		assert.NotEmpty(t, a)
		assert.Equal(t, a, b)
		assert.Positive(t, st.PrefillTokens+st.CachedTokens)
		assert.LessOrEqual(t, st.DecodeTokens, 3)
	})
	t.Run("the prefill is part of the prompt", func(t *testing.T) {
		var plain, filled llm.BatchedStats
		_, err := oneShot(context.Background(), mr, tmpl, "hello", "", false, 1, &plain)
		require.NoError(t, err)
		_, err = oneShot(context.Background(), mr, tmpl, "hello", "summary", false, 1, &filled)
		require.NoError(t, err)
		assert.Greater(t, filled.PrefillTokens+filled.CachedTokens, plain.PrefillTokens+plain.CachedTokens)
	})
	t.Run("a cancelled call is an error without text", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		out, err := oneShot(ctx, mr, tmpl, "hello", "", false, 3, nil)
		assert.ErrorIs(t, err, context.Canceled)
		assert.Empty(t, out)
	})
}

func TestScratchGen_Generate(t *testing.T) {
	t.Run("a throw-away generation leaves no trace in the active stream", func(t *testing.T) {
		e := tinyMemory(t)
		require.NoError(t, e.AppendTurns("alice", [][2]string{{"hello", "world"}}))
		before := append([]int32(nil), e.streamLog()...)
		out, err := scratchGen{e}.Generate(context.Background(), "summarize this", "Summary:", 3)
		require.NoError(t, err)
		assert.NotEmpty(t, out)
		assert.Equal(t, before, e.streamLog())
		assert.Equal(t, "alice", e.ActingUser())
		assert.Positive(t, e.LastStats.DecodeTokens)
	})
}

func TestNewReplayer(t *testing.T) {
	t.Run("detects the template of the loaded model", func(t *testing.T) {
		mr := tinyFlint(t)
		r, ok := NewReplayer(mr, 7, true).(replayer)
		require.True(t, ok)
		assert.Equal(t, "flint", r.tmpl.Name())
		assert.Equal(t, 7, r.maxNew)
		assert.True(t, r.noThink)
	})
}

func TestReplayer_Replay(t *testing.T) {
	r := NewReplayer(tinyFlint(t), 3, false)
	t.Run("the same question under the same excerpts gives the same answer", func(t *testing.T) {
		a, err := r.Replay(context.Background(), []string{"the harbour opens at nine"}, "when")
		require.NoError(t, err)
		b, err := r.Replay(context.Background(), []string{"the harbour opens at nine"}, "when")
		require.NoError(t, err)
		assert.NotEmpty(t, a)
		assert.Equal(t, a, b)
	})
	t.Run("a cancelled replay is an error", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := r.Replay(ctx, nil, "when")
		assert.ErrorIs(t, err, context.Canceled)
	})
}

func TestPoolSlots_Load(t *testing.T) {
	t.Run("a role without an active adapter loads nothing", func(t *testing.T) {
		p := poolSlots{llm.NewAdapterSlotsFor(&fakeTarget{rank: 8}, "fp")}
		require.NoError(t, p.Load(emptyRegistry(t), "principal:user:alice"))
		assert.Empty(t, p.Loaded())
	})
}
