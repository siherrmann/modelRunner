package filler

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

func TestTextBlock(t *testing.T) {
	t.Run("copies the tokens", func(t *testing.T) {
		toks := []int32{1, 2, 3}
		b := TextBlock(toks)
		toks[0] = 9
		assert.Equal(t, []int32{1, 2, 3}, b.Tokens)
	})
}

func TestExchangeText(t *testing.T) {
	t.Run("renders user and assistant", func(t *testing.T) {
		assert.Equal(t, "User: hi\nAssistant: ho\n\n", ExchangeText("hi", "ho"))
	})
}

func Test_cut(t *testing.T) {
	t.Run("cuts into stream blocks with a short tail", func(t *testing.T) {
		toks := make([]int32, 2*models.StreamBlockTokens+5)
		out := cut([]*models.Block{TextBlock([]int32{7})}, toks)
		require.Len(t, out, 4)
		assert.Equal(t, 1, out[0].N())
		assert.Equal(t, models.StreamBlockTokens, out[1].N())
		assert.Equal(t, models.StreamBlockTokens, out[2].N())
		assert.Equal(t, 5, out[3].N())
	})
	t.Run("no tokens add no block", func(t *testing.T) {
		assert.Empty(t, cut(nil, nil))
	})
}

func TestFiller_ExchangeBlocks(t *testing.T) {
	// the exchange is rendered once, cut into stream blocks
	t.Run("blocks match the exchange text", func(t *testing.T) {
		f := &Filler{Enc: byteTok{}}
		u, a := strings.Repeat("q", 100), strings.Repeat("a", 120)
		bl, err := f.ExchangeBlocks(u, a)
		require.NoError(t, err)
		var all []int32
		for _, b := range bl {
			all = append(all, b.Tokens...)
		}
		require.Equal(t, ExchangeText(u, a), mustDecode(all))
		require.Len(t, bl, (len(ExchangeText(u, a))+models.StreamBlockTokens-1)/models.StreamBlockTokens)
	})
	t.Run("an encoder error is returned", func(t *testing.T) {
		f := &Filler{Enc: failTok{}}
		_, err := f.ExchangeBlocks(FAIL_MARK, "a")
		assert.ErrorIs(t, err, errTok)
	})
}

func TestFiller_Weave(t *testing.T) {
	// every chunk starts with the title header, no block is longer than a stream block, and nothing of the body is lost
	t.Run("header and blocks", func(t *testing.T) {
		f := &Filler{Enc: byteTok{}, ChunkTokens: 300}
		text := strings.Repeat("abcdefghij", 100) // 1000 tokens
		bl, err := f.Weave(models.Document{ID: "doc1", Text: text, Meta: map[string]string{"title": "T"}})
		require.NoError(t, err)
		// header "[T] " = 4 tokens, body per chunk 296: chunks of 300, 300, 300 and 116 tokens = blocks 128+128+44 three times, then 116
		total := 0
		for _, b := range bl {
			require.LessOrEqual(t, b.N(), models.StreamBlockTokens)
			total += b.N()
		}
		require.Equal(t, 1000+4*4, total)
		require.Len(t, bl, 10)
		for _, i := range []int{0, 3, 6, 9} {
			require.True(t, strings.HasPrefix(mustDecode(bl[i].Tokens), "[T] "), "chunk starting at block %d", i)
		}
	})
	t.Run("without a title the document id heads the chunks", func(t *testing.T) {
		f := &Filler{Enc: byteTok{}, ChunkTokens: 300}
		bl, err := f.Weave(models.Document{ID: "id9", Text: "x"})
		require.NoError(t, err)
		require.Equal(t, "[id9] x", mustDecode(bl[0].Tokens))
	})
	t.Run("does not observe", func(t *testing.T) {
		seen := false
		f := &Filler{Enc: byteTok{}, ObserveGlobal: func([]int32) { seen = true }}
		_, err := f.Weave(models.Document{ID: "d", Text: "x"})
		require.NoError(t, err)
		assert.False(t, seen)
	})
}

func TestFiller_weaveGlobal(t *testing.T) {
	t.Run("the global hook sees the body tokens", func(t *testing.T) {
		var seen []int32
		f := &Filler{Enc: byteTok{}, ObserveGlobal: func(toks []int32) { seen = append(seen, toks...) }}
		bl, err := f.weaveGlobal(models.Document{ID: "d", Text: "body"})
		require.NoError(t, err)
		assert.Equal(t, "body", mustDecode(seen))
		require.Len(t, bl, 1)
		assert.Equal(t, "[d] body", mustDecode(bl[0].Tokens))
	})
}

func TestFiller_weave(t *testing.T) {
	t.Run("a small chunk size keeps a stream block of body", func(t *testing.T) {
		f := &Filler{Enc: byteTok{}, ChunkTokens: 1}
		bl, err := f.weave(models.Document{ID: "d", Text: strings.Repeat("x", 2*models.StreamBlockTokens)}, nil)
		require.NoError(t, err)
		// two chunks of "[d] " + 128 body tokens, each cut into 128 + 4
		require.Len(t, bl, 4)
		assert.Equal(t, models.StreamBlockTokens, bl[0].N())
		assert.Equal(t, 4, bl[1].N())
	})
	t.Run("an empty text gives no block", func(t *testing.T) {
		f := &Filler{Enc: byteTok{}, ChunkTokens: 300}
		bl, err := f.weave(models.Document{ID: "d"}, nil)
		require.NoError(t, err)
		assert.Empty(t, bl)
	})
	t.Run("an error encoding the body is returned", func(t *testing.T) {
		f := &Filler{Enc: failTok{}, ChunkTokens: 300}
		_, err := f.weave(models.Document{ID: "d", Text: FAIL_MARK}, nil)
		assert.ErrorIs(t, err, errTok)
	})
	t.Run("an error encoding the header is returned", func(t *testing.T) {
		f := &Filler{Enc: failTok{}, ChunkTokens: 300}
		observed := false
		_, err := f.weave(models.Document{ID: FAIL_MARK, Text: "x"}, func([]int32) { observed = true })
		assert.ErrorIs(t, err, errTok)
		assert.True(t, observed, "the body was observed before the header failed")
	})
}
