package models

import "testing"

func TestAffinitySpec(t *testing.T) {
	a := DefaultAffinity()
	if err := a.Validate(); err != nil {
		t.Fatal(err)
	}
	want := []float64{1, 0.6, 0.5, 0}
	for i, w := range a.HandWeights().W {
		if w != want[i] {
			t.Fatalf("hand weight %d = %v", i, w)
		}
	}
	if a.MaxDeg != 32 || a.KNN != 4 || a.RareDF != 6 || a.PostCap != 8 || a.MinSim != 0.25 {
		t.Fatalf("defaults drifted from the emergent configuration: %+v", a)
	}
	g := a.NewGraph()
	g.Grow(3)
	g.Add(0, 1, AffSeq, 1)
	g.Add(0, 1, AffSim, 0.5)
	g.Add(1, 2, AffUse, 1) // weight 0: recorded, score 0
	v := g.Snapshot()
	if w := v.Weight(0, 1); w < 1.299 || w > 1.301 {
		t.Fatalf("A(0,1) = %v, want 1.3", w)
	}
	if len(v.Channels(1, 2)) != AffChannels || v.Channels(1, 2)[AffUse] != 1 {
		t.Fatal("use value not recorded on a zero-weight edge")
	}
	c := a.NewCombiner()
	if len(c.Names) != AffChannels {
		t.Fatal("combiner channels")
	}
	bad := a
	bad.Hand = []float64{1, 2}
	if bad.Validate() == nil {
		t.Fatal("invalid spec accepted")
	}
}
