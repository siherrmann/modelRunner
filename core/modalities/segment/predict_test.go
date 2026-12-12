package segment

import (
	"math"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/graph/prog"
)

func TestSplitWordsWithSpans(t *testing.T) {
	t.Run("empty string produces no words", func(t *testing.T) {
		assert.Empty(t, splitWordsWithSpans(""))
	})

	t.Run("all-whitespace string produces no words", func(t *testing.T) {
		assert.Empty(t, splitWordsWithSpans("   \t\n  "))
	})

	t.Run("single word", func(t *testing.T) {
		got := splitWordsWithSpans("hello")
		require.Len(t, got, 1)
		assert.Equal(t, WordSpan{Start: 0, End: 5, Text: "hello"}, got[0])
	})

	t.Run("multiple words separated by a single space", func(t *testing.T) {
		got := splitWordsWithSpans("hello world")
		require.Len(t, got, 2)
		assert.Equal(t, WordSpan{Start: 0, End: 5, Text: "hello"}, got[0])
		assert.Equal(t, WordSpan{Start: 6, End: 11, Text: "world"}, got[1])
	})

	t.Run("runs of mixed whitespace collapse between words", func(t *testing.T) {
		got := splitWordsWithSpans("a\t\t b\n\nc")
		require.Len(t, got, 3)
		assert.Equal(t, "a", got[0].Text)
		assert.Equal(t, "b", got[1].Text)
		assert.Equal(t, "c", got[2].Text)
	})

	t.Run("leading and trailing whitespace is not its own word", func(t *testing.T) {
		got := splitWordsWithSpans("  hello  ")
		require.Len(t, got, 1)
		assert.Equal(t, WordSpan{Start: 2, End: 7, Text: "hello"}, got[0])
	})

	t.Run("attached punctuation stays part of the word, not split out", func(t *testing.T) {
		got := splitWordsWithSpans("Dr. Smith works 9 hours.")
		want := []string{"Dr.", "Smith", "works", "9", "hours."}
		require.Len(t, got, len(want))
		for i, w := range want {
			assert.Equal(t, w, got[i].Text)
		}
	})

	t.Run("spans index the original byte offsets, not the collapsed word list", func(t *testing.T) {
		text := "foo  bar"
		got := splitWordsWithSpans(text)
		require.Len(t, got, 2)
		for _, w := range got {
			assert.Equal(t, w.Text, text[w.Start:w.End])
		}
	})

	t.Run("multi-byte UTF-8 words are split on byte offsets correctly", func(t *testing.T) {
		text := "café monde"
		got := splitWordsWithSpans(text)
		require.Len(t, got, 2)
		assert.Equal(t, "café", got[0].Text)
		assert.Equal(t, text[got[0].Start:got[0].End], got[0].Text)
		assert.Equal(t, "monde", got[1].Text)
	})
}

func TestLoadedSegment_BoundaryProbs(t *testing.T) {
	dir := newSyntheticSaTCheckpoint(t)
	g := newTestGpuer(t)
	s, err := LoadSegment(backend.DriverContext{Driver: g.Driver}, g.Engine, dir)
	require.NoError(t, err)
	defer s.Close()

	t.Run("empty text returns no words, no probs, no error", func(t *testing.T) {
		words, probs, err := s.BoundaryProbs("")
		require.NoError(t, err)
		assert.Nil(t, words)
		assert.Nil(t, probs)
	})

	t.Run("word spans match splitWordsWithSpans", func(t *testing.T) {
		text := "hello stop world"
		words, probs, err := s.BoundaryProbs(text)
		require.NoError(t, err)
		require.Len(t, words, 3)
		require.Len(t, probs, 3)
		assert.Equal(t, splitWordsWithSpans(text), words)
	})

	t.Run("the hand-crafted 'stop' embedding yields a saturating high probability", func(t *testing.T) {
		_, probs, err := s.BoundaryProbs("stop")
		require.NoError(t, err)
		require.Len(t, probs, 1)
		assert.Greater(t, probs[0], float32(0.999))
	})

	t.Run("the hand-crafted 'go' embedding yields a saturating low probability", func(t *testing.T) {
		_, probs, err := s.BoundaryProbs("go")
		require.NoError(t, err)
		require.Len(t, probs, 1)
		assert.Less(t, probs[0], float32(0.001))
	})

	t.Run("an all-zero vocabulary row yields exactly 0.5, formula-independent", func(t *testing.T) {
		_, probs, err := s.BoundaryProbs("hello")
		require.NoError(t, err)
		require.Len(t, probs, 1)
		assert.Equal(t, float32(0.5), probs[0])
	})

	t.Run("an out-of-vocabulary word falls back to [UNK] (also all-zero) -> exactly 0.5", func(t *testing.T) {
		_, probs, err := s.BoundaryProbs("zzzznotinvocab")
		require.NoError(t, err)
		require.Len(t, probs, 1)
		assert.Equal(t, float32(0.5), probs[0])
	})

	// forward runs one pass over the tokens with CLS and SEP and returns the content tokens' newline logits, or with
	// sigmoid their probabilities as the single-pass head computed them before windowing.
	forward := func(t *testing.T, tokens []int32, sigmoid bool) []float32 {
		t.Helper()
		ids := append(append([]int32{s.Model.ClsID()}, tokens...), s.Model.SepID())
		head, rec := "test-newline-logit", s.recordNewlineHead
		if sigmoid {
			head = "test-newline-prob"
			rec = func(p *prog.Plan, hidden backend.DevicePtr, seqLen int) (backend.DevicePtr, error) {
				out, err := s.recordNewlineHead(p, hidden, seqLen)
				p.Call("Sigmoid", out, out, seqLen)
				return out, err
			}
		}
		out, err := s.Model.ForwardHead(ids, make([]int32, len(ids)), head, rec, len(ids))
		require.NoError(t, err)
		return out[1 : len(out)-1]
	}
	words := func(n, stopAt int) ([]string, []int32) {
		w := make([]string, n)
		ids := make([]int32, n)
		for i := range w {
			w[i], ids[i] = "go", TEST_TOK_GO
		}
		w[stopAt], ids[stopAt] = "stop", TEST_TOK_STOP
		return w, ids
	}

	t.Run("a text that fits one pass gives the probabilities of that single pass", func(t *testing.T) {
		w, ids := words(s.block, 3)
		_, probs, err := s.BoundaryProbs(strings.Join(w, " "))
		require.NoError(t, err)
		want := forward(t, ids, true)
		require.Len(t, probs, len(want))
		for i := range want {
			assert.InDelta(t, want[i], probs[i], 1e-6, "word %d", i)
		}
	})

	t.Run("a boundary at the last token of the first window of a longer text is found", func(t *testing.T) {
		require.Equal(t, 14, s.block, "the fixture's 16 positions leave 14 tokens between CLS and SEP")
		w, _ := words(20, s.block-1)
		_, probs, err := s.BoundaryProbs(strings.Join(w, " "))
		require.NoError(t, err)
		require.Len(t, probs, 20)
		for i, p := range probs {
			if i == s.block-1 {
				assert.Greater(t, p, float32(0.999), "the stop word")
			} else {
				assert.Less(t, p, float32(0.001), "word %d", i)
			}
		}
	})

	t.Run("overlapping windows average the logits of every window covering a token", func(t *testing.T) {
		ws := *s
		ws.stride = 4
		w, ids := words(20, 13)
		_, probs, err := ws.BoundaryProbs(strings.Join(w, " "))
		require.NoError(t, err)

		// The windows wtpsplit's extract cuts 20 tokens into at block 14 and stride 4.
		sums, counts := make([]float64, 20), make([]float64, 20)
		for _, win := range [][2]int{{0, 14}, {4, 18}, {6, 20}} {
			logits := forward(t, ids[win[0]:win[1]], false)
			for i, l := range logits {
				sums[win[0]+i] += float64(l)
				counts[win[0]+i]++
			}
		}
		require.Len(t, probs, 20)
		for i := range probs {
			assert.InDelta(t, 1/(1+math.Exp(-sums[i]/counts[i])), float64(probs[i]), 1e-6, "word %d", i)
		}
	})
}

func TestSatWindows(t *testing.T) {
	// Every case is what wtpsplit's extract.extract cuts a text of n subword tokens into.
	for _, c := range []struct {
		name             string
		n, block, stride int
		want             []window
	}{
		{"a short text is one window of its own length", 5, satBlockSize, satStride, []window{{0, 5}}},
		{"a text of exactly one block is one window", 510, satBlockSize, satStride, []window{{0, 510}}},
		{"one token more takes a second window ending at the text's end", 511, satBlockSize, satStride, []window{{0, 510}, {1, 511}}},
		{"a long text steps by the stride and the last window ends at the text's end", 700, satBlockSize, satStride,
			[]window{{0, 510}, {64, 574}, {128, 638}, {190, 700}}},
		{"a stride as long as the block still covers the tail", 20, 14, 14, []window{{0, 14}, {6, 20}}},
	} {
		t.Run(c.name, func(t *testing.T) {
			assert.Equal(t, c.want, satWindows(c.n, c.block, c.stride))
		})
	}
}

func TestSigmoid(t *testing.T) {
	t.Run("zero is one half", func(t *testing.T) {
		assert.Equal(t, float32(0.5), sigmoid(0))
	})

	t.Run("is the logistic function and saturates without overflow", func(t *testing.T) {
		assert.InDelta(t, 1/(1+math.Exp(-2)), float64(sigmoid(2)), 1e-7)
		assert.Equal(t, float32(1), sigmoid(1000))
		assert.Equal(t, float32(0), sigmoid(-1000))
	})
}

func TestLoadedSegment_recordNewlineHead(t *testing.T) {
	dir := newSyntheticSaTCheckpoint(t)
	g := newTestGpuer(t)
	s, err := LoadSegment(backend.DriverContext{Driver: g.Driver}, g.Engine, dir)
	require.NoError(t, err)
	defer s.Close()

	drv := s.Model.Driver()

	classify := func(t *testing.T, hidden []float32, seqLen int) []float32 {
		t.Helper()
		p := prog.NewPlan(s.Model.Engine(), s.Model.Ctx())
		in := p.Input(int64(len(hidden)) * 4)
		out, err := s.recordNewlineHead(p, in, seqLen)
		require.NoError(t, err)
		c, err := p.Build()
		require.NoError(t, err)
		defer c.Release()
		require.NoError(t, drv.MemcpyH2D(c.Ptr(in), f32SliceToBytes(hidden)))
		require.NoError(t, c.Run())
		raw := make([]byte, seqLen*4)
		require.NoError(t, drv.MemcpyD2H(raw, c.Ptr(out)))
		return bytesToF32(raw)
	}

	t.Run("computes the logit hidden . classifierW0 + classifierB0 per row", func(t *testing.T) {
		const seqLen = 2
		hidden := make([]float32, seqLen*TEST_HIDDEN_DIM)
		hidden[0] = 1
		hidden[1*TEST_HIDDEN_DIM+1] = 1

		logits := classify(t, hidden, seqLen)
		require.Len(t, logits, seqLen)
		assert.InDelta(t, float64(TEST_AMPLIFIER), float64(logits[0]), 1e-3)
		assert.InDelta(t, 0, float64(logits[1]), 1e-3)
	})

	t.Run("all-zero hidden state produces all-zero logits (bias is zero in this fixture)", func(t *testing.T) {
		const seqLen = 3
		hidden := make([]float32, seqLen*TEST_HIDDEN_DIM)

		logits := classify(t, hidden, seqLen)
		require.Len(t, logits, seqLen)
		for _, v := range logits {
			assert.InDelta(t, 0, float64(v), 1e-6)
		}
	})
}
