package data

import (
	"errors"
	"math/rand"
	"testing"

	"github.com/siherrmann/modelrunner/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestPackKeepsSegmentsAndMasksFirstTokens(t *testing.T) {
	a := Example{Tokens: []int32{1, 2, 3}, Weights: []float32{1, 1, 1}}
	b := Example{Tokens: []int32{4, 5}, Weights: []float32{1, 1}}
	c := Example{Tokens: []int32{6, 7, 8, 9}, Weights: []float32{0, 0, 1, 1}}
	p := Pack([]Example{a, b, c}, 6)
	if len(p) != 2 || len(p[0].Tokens) != 5 || len(p[1].Tokens) != 4 {
		t.Fatalf("packing: %+v", p)
	}
	if got := p[0].SegStart; got[0] != 0 || got[2] != 0 || got[3] != 3 || got[4] != 3 {
		t.Fatalf("segment starts %v", got)
	}
	if p[0].Weights[3] != 0 || p[0].Weights[0] != 0 {
		t.Fatalf("first token of a segment must carry no loss: %v", p[0].Weights)
	}
	tr := p[0].Truncate(3, true)
	if tr.SegStart[0] != 0 || tr.SegStart[1] != 1 || tr.SegStart[2] != 1 {
		t.Fatalf("truncated segment starts %v", tr.SegStart)
	}
	if in := p[0].Inputs("ids", "t"); in[SegsInput] == nil || len(in[SegsInput].IDs) != 4 {
		t.Fatal("segment input missing")
	}
}

// byteEncoder is a tokenizer with one token per byte (BOS = 1000).
type byteEncoder struct{ err error }

func (b byteEncoder) Encode(text string, addBos, _ bool) ([]int32, error) {
	if b.err != nil {
		return nil, b.err
	}
	var out []int32
	if addBos {
		out = append(out, 1000)
	}
	for _, c := range []byte(text) {
		out = append(out, int32(c))
	}
	return out, nil
}

func TestFromSegments(t *testing.T) {
	t.Run("read segments weigh 0, trained ones their weight or 1", func(t *testing.T) {
		e := FromSegments(
			Segment{Tokens: []int32{1, 2}, Weight: 5},
			Segment{Tokens: []int32{3}, Train: true},
			Segment{Tokens: []int32{4, 5}, Train: true, Weight: 0.5},
		)
		assert.Equal(t, []int32{1, 2, 3, 4, 5}, e.Tokens)
		assert.Equal(t, []float32{0, 0, 1, 0.5, 0.5}, e.Weights)
	})
	t.Run("no segments give an empty example", func(t *testing.T) {
		assert.Equal(t, Example{}, FromSegments())
	})
}

func TestExample_Len(t *testing.T) {
	t.Run("counts tokens", func(t *testing.T) {
		assert.Equal(t, 3, Example{Tokens: []int32{7, 8, 9}}.Len())
		assert.Equal(t, 0, Example{}.Len())
	})
}

func TestExample_Validate(t *testing.T) {
	cases := []struct {
		name string
		e    Example
		err  string
	}{
		{"accepts ids inside the vocabulary", Example{Tokens: []int32{0, 9}, Weights: []float32{0, 1}}, ""},
		{"rejects a single token", Example{Tokens: []int32{1}, Weights: []float32{1}}, "at least 2 tokens, has 1"},
		{"rejects a weight count that differs", Example{Tokens: []int32{1, 2}, Weights: []float32{1}}, "1 weights for 2 tokens"},
		{"rejects an id equal to the vocabulary size", Example{Tokens: []int32{1, 10}, Weights: []float32{1, 1}}, "token 10 at position 1 outside vocab 10"},
		{"rejects a negative id", Example{Tokens: []int32{-1, 2}, Weights: []float32{1, 1}}, "token -1 at position 0"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			err := c.e.Validate(10)
			if c.err == "" {
				assert.NoError(t, err)
				return
			}
			assert.ErrorContains(t, err, c.err)
		})
	}
}

func TestExample_Truncate(t *testing.T) {
	e := Example{Tokens: []int32{1, 2, 3, 4}, Weights: []float32{0, 0.5, 1, 2}, Tag: "x"}
	t.Run("keeps an example that fits and one without a limit", func(t *testing.T) {
		assert.Equal(t, e, e.Truncate(4, true))
		assert.Equal(t, e, e.Truncate(0, true))
	})
	t.Run("cuts the back by default", func(t *testing.T) {
		assert.Equal(t, Example{Tokens: []int32{1, 2}, Weights: []float32{0, 0.5}, Tag: "x"}, e.Truncate(2, false))
	})
	t.Run("cuts the front when the tail matters", func(t *testing.T) {
		assert.Equal(t, Example{Tokens: []int32{3, 4}, Weights: []float32{1, 2}, Tag: "x"}, e.Truncate(2, true))
	})
}

func TestExample_TrainedTokens(t *testing.T) {
	t.Run("sums the weights of all targets but not of the first token", func(t *testing.T) {
		e := Example{Tokens: []int32{1, 2, 3, 4}, Weights: []float32{8, 0, 0.5, 2}}
		assert.Equal(t, 2.5, e.TrainedTokens())
	})
}

func TestExample_Inputs(t *testing.T) {
	e := Example{Tokens: []int32{1, 2, 3}, Weights: []float32{9, 0.5, 1}}
	t.Run("every token predicts the next one with the weight of the target", func(t *testing.T) {
		in := e.Inputs("ids", "targets")
		require.Len(t, in, 2)
		assert.Equal(t, []int32{1, 2}, in["ids"].IDs)
		assert.Equal(t, []int32{2, 3}, in["targets"].IDs)
		assert.Equal(t, []float32{0.5, 1}, in["targets"].Data)
		assert.Equal(t, []int{2}, in["targets"].Shape)
	})
	t.Run("segment starts belong to the reading rows", func(t *testing.T) {
		p := e
		p.SegStart = []int32{0, 1, 1}
		in := p.Inputs("ids", "targets")
		require.Contains(t, in, SegsInput)
		assert.Equal(t, []int32{0, 1}, in[SegsInput].IDs)
	})
}

func TestFromTrainExample(t *testing.T) {
	text := model.TrainSegment{Text: "ab"}
	tokens := model.TrainSegment{Tokens: []int32{5, 6}, Train: true, Weight: 2}
	cases := []struct {
		name string
		ex   model.TrainExample
		enc  Encoder
		want Example
		err  string
	}{
		{
			name: "text segments are tokenized with a leading BOS",
			ex:   model.TrainExample{Segments: []model.TrainSegment{text, {Text: "c", Train: true, Weight: 3}}, Tag: "chat"},
			enc:  byteEncoder{},
			want: Example{Tokens: []int32{1000, 'a', 'b', 'c'}, Weights: []float32{0, 0, 0, 3}, Tag: "chat"},
		},
		{name: "text segments need a tokenizer", ex: model.TrainExample{Segments: []model.TrainSegment{text}}, err: "no tokenizer"},
		{
			name: "a tokenizer error is passed on", ex: model.TrainExample{Segments: []model.TrainSegment{text}},
			enc: byteEncoder{err: errors.New("broken vocabulary")}, err: "broken vocabulary",
		},
		{
			name: "a token segment after a text segment is rejected",
			ex:   model.TrainExample{Segments: []model.TrainSegment{text, tokens}}, enc: byteEncoder{}, err: "mixes text segments",
		},
		{
			name: "a text segment after a token segment is rejected",
			ex:   model.TrainExample{Segments: []model.TrainSegment{tokens, text}}, enc: byteEncoder{}, err: "mixes text segments",
		},
		{
			name: "token segments need no tokenizer",
			ex:   model.TrainExample{Segments: []model.TrainSegment{{Tokens: []int32{4}}, tokens}, Tag: "tool"},
			want: Example{Tokens: []int32{4, 5, 6}, Weights: []float32{0, 2, 2}, Tag: "tool"},
		},
		{
			name: "stated weights are taken as they are",
			ex:   model.TrainExample{Tokens: []int32{1, 2}, Weights: []float32{0, 0.25}},
			want: Example{Tokens: []int32{1, 2}, Weights: []float32{0, 0.25}},
		},
		{name: "a weight count that differs is rejected", ex: model.TrainExample{Tokens: []int32{1, 2}, Weights: []float32{1}}, err: "weights length 1 != tokens 2"},
		{
			name: "a mask becomes weights of 0 and 1",
			ex:   model.TrainExample{Tokens: []int32{1, 2, 3}, Mask: []bool{false, true, true}},
			want: Example{Tokens: []int32{1, 2, 3}, Weights: []float32{0, 1, 1}},
		},
		{name: "a mask length that differs is rejected", ex: model.TrainExample{Tokens: []int32{1}, Mask: []bool{true, true}}, err: "mask length 2 != tokens 1"},
		{
			name: "tokens alone are all learned",
			ex:   model.TrainExample{Tokens: []int32{1, 2}},
			want: Example{Tokens: []int32{1, 2}, Weights: []float32{1, 1}},
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got, err := FromTrainExample(c.ex, c.enc, true)
			if c.err != "" {
				assert.ErrorContains(t, err, c.err)
				assert.Equal(t, Example{}, got)
				return
			}
			require.NoError(t, err)
			assert.Equal(t, c.want, got)
		})
	}
}

func TestFromTrainExamples(t *testing.T) {
	good := model.TrainExample{Tokens: []int32{1, 2}, Tag: "a"}
	t.Run("converts every example in order", func(t *testing.T) {
		got, err := FromTrainExamples([]model.TrainExample{good, {Tokens: []int32{3}, Weights: []float32{0.5}}}, nil, false)
		require.NoError(t, err)
		assert.Equal(t, []Example{
			{Tokens: []int32{1, 2}, Weights: []float32{1, 1}, Tag: "a"},
			{Tokens: []int32{3}, Weights: []float32{0.5}},
		}, got)
	})
	t.Run("names the failing example", func(t *testing.T) {
		_, err := FromTrainExamples([]model.TrainExample{good, {Tokens: []int32{1}, Mask: []bool{true, false}}}, nil, false)
		assert.ErrorContains(t, err, "example 1: ")
	})
}

func TestShuffled(t *testing.T) {
	ds := make([]Example, 20)
	for i := range ds {
		ds[i] = Example{Tokens: []int32{int32(i)}}
	}
	orig := append([]Example(nil), ds...)
	t.Run("returns a permutation and leaves the input alone", func(t *testing.T) {
		got := Shuffled(ds, rand.New(rand.NewSource(1)))
		assert.ElementsMatch(t, orig, got)
		assert.NotEqual(t, orig, got)
		assert.Equal(t, orig, ds)
	})
	t.Run("repeats for the same seed", func(t *testing.T) {
		assert.Equal(t, Shuffled(ds, rand.New(rand.NewSource(7))), Shuffled(ds, rand.New(rand.NewSource(7))))
	})
}

func TestPack(t *testing.T) {
	long := Example{Tokens: []int32{1, 2, 3, 4}, Weights: []float32{1, 1, 1, 1}, Tag: "long"}
	short := Example{Tokens: []int32{5, 6}, Weights: []float32{1, 1}, Tag: "short"}
	t.Run("an example over the limit stays whole and alone", func(t *testing.T) {
		got := Pack([]Example{long, short}, 3)
		require.Len(t, got, 2)
		assert.Equal(t, long.Tokens, got[0].Tokens)
		assert.Equal(t, short.Tokens, got[1].Tokens)
		assert.Equal(t, []int32{0, 0}, got[1].SegStart)
	})
	t.Run("nothing packs to nothing", func(t *testing.T) {
		assert.Empty(t, Pack(nil, 8))
	})
}
