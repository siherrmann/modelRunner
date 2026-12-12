package data

import "testing"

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
