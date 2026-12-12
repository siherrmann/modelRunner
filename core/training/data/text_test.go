package data_test

import (
	"strings"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/data"
)

// spEncoder mimics a SentencePiece tokenizer: words are tokens, and every string
// it is given starts with a space marker, the behaviour that corrupts
// segment-by-segment encoding.
type spEncoder struct{}

func (spEncoder) Encode(text string, bos, _ bool) ([]int32, error) {
	var out []int32
	if bos {
		out = append(out, 1)
	}
	out = append(out, 100) // the prefix space marker
	for _, w := range strings.Fields(text) {
		id := int32(1000)
		for _, r := range w {
			id += int32(r)
		}
		out = append(out, id)
	}
	return out, nil
}

func TestFromTextMatchesWholeStringEncoding(t *testing.T) {
	prompt, answer := "user hello model ", "the answer"
	e, err := data.FromText(spEncoder{}, true,
		data.TextSegment{Text: prompt},
		data.TextSegment{Text: answer, Train: true})
	if err != nil {
		t.Fatal(err)
	}
	whole, _ := spEncoder{}.Encode(prompt+answer, true, true)
	if len(e.Tokens) != len(whole) {
		t.Fatalf("got %d tokens, want %d", len(e.Tokens), len(whole))
	}
	for i := range whole {
		if e.Tokens[i] != whole[i] {
			t.Fatalf("token %d: %d vs whole-string %d", i, e.Tokens[i], whole[i])
		}
	}
	// the answer carries weight, the prompt none, and no stray prefix token sits at the boundary
	for i, w := range e.Weights {
		want := float32(0)
		if i >= len(whole)-2 {
			want = 1
		}
		if w != want {
			t.Fatalf("weight[%d] = %v, want %v", i, w, want)
		}
	}
	// the naive per-segment encoding is what this guards against
	naive, _ := spEncoder{}.Encode(answer, false, true)
	if naive[0] != 100 {
		t.Fatal("test encoder lost its prefix-marker behaviour")
	}
}

type mergingEncoder struct{}

func (mergingEncoder) Encode(text string, _, _ bool) ([]int32, error) {
	// the last character merges with its predecessor depending on what follows
	out := []int32{}
	for i := range text {
		out = append(out, int32(text[i]))
	}
	if strings.HasSuffix(text, "ab") {
		return []int32{int32('A')}, nil
	}
	return out, nil
}

func TestFromTextReportsBoundaryInsideToken(t *testing.T) {
	_, err := data.FromText(mergingEncoder{}, false, data.TextSegment{Text: "a"}, data.TextSegment{Text: "b", Train: true})
	if err == nil {
		t.Fatal("a boundary inside a token must be reported")
	}
}
