package models

import (
	"bytes"
	"math/rand"
	"testing"

	"github.com/siherrmann/gpuer/core/agg"
)

func randHead(s HeadSpec, rng *rand.Rand, units int) Head {
	h := s.Identity()
	cent := make([]float32, s.Dim)
	for i := 0; i < units; i++ {
		for j := range cent {
			cent[j] = float32(rng.NormFloat64()) / 8
		}
		terms := make([]uint64, rng.Intn(5))
		for j := range terms {
			terms[j] = uint64(rng.Intn(1000))
		}
		s.AddUnit(&h, 50+rng.Intn(200), int64(rng.Intn(1000)), cent, rng.Intn(20)-3, terms)
	}
	for i := 0; i < 12; i++ {
		s.NearAgg().Add(&h.Near, uint64(rng.Intn(40)), uint64(1+rng.Intn(100)))
	}
	return h
}

func TestHeadBudget(t *testing.T) {
	s := DefaultHeadSpec()
	if err := s.Validate(); err != nil {
		t.Fatal(err)
	}
	if w := s.Width(); w != 255 {
		t.Fatalf("head width %d, want 255", w)
	}
	sum := 1
	for _, f := range s.Fields() {
		sum += f.Width
		t.Logf("%-9s %3d B", f.Name, f.Width)
	}
	if sum != s.Width() {
		t.Fatalf("fields %d != width %d", sum, s.Width())
	}
	b := s
	b.Dim = 70
	if b.Validate() == nil {
		t.Fatal("a 70-dim f16 head must exceed the 256 B budget")
	}
}

func TestHeadRoundTrip(t *testing.T) {
	s := DefaultHeadSpec()
	rng := rand.New(rand.NewSource(1))
	for _, n := range []int{0, 1, 40, 300} {
		h := randHead(s, rng, n)
		b := s.Encode(nil, h)
		if len(b) != s.Width() {
			t.Fatalf("encoded %d B, want %d", len(b), s.Width())
		}
		g, used, err := s.Decode(append(b, 9, 9))
		if err != nil || used != len(b) {
			t.Fatalf("decode: %v used %d", err, used)
		}
		if g.Units() != uint64(n) || g.Tokens != h.Tokens || g.Epochs != h.Epochs {
			t.Fatalf("scalars differ: %+v vs %+v", g, h)
		}
		if b2 := s.Encode(nil, g); !bytes.Equal(b, b2) {
			t.Fatal("encode(decode(b)) != b")
		}
	}
	b := s.Encode(nil, s.Identity())
	b[0] = 7
	if _, _, err := s.Decode(b); err != ErrHeadLayout {
		t.Fatalf("foreign layout: %v", err)
	}
	if _, _, err := s.Decode(b[:100]); err == nil {
		t.Fatal("short input accepted")
	}
}

// TestHeadMerge: the head of a union equals the merge of the heads of the parts in any order (Tokens, Epochs, Cent.N, Src, Terms exact; Cent.Sum up to fp32).
func TestHeadMerge(t *testing.T) {
	s := DefaultHeadSpec()
	rng := rand.New(rand.NewSource(2))
	for trial := 0; trial < 50; trial++ {
		a, b, c := randHead(s, rng, 30), randHead(s, rng, 20), randHead(s, rng, 5)
		x := s.Clone(a)
		s.Merge(&x, b)
		s.Merge(&x, c)
		y := s.Clone(c)
		s.Merge(&y, s.Clone(a))
		s.Merge(&y, b)
		if x.Tokens != y.Tokens || x.Epochs != y.Epochs || x.Units() != 55 || y.Units() != 55 {
			t.Fatalf("merge order changes scalars")
		}
		for i := range x.Src {
			if x.Src[i] != y.Src[i] {
				t.Fatal("histogram")
			}
		}
		for i := range x.Terms {
			if x.Terms[i] != y.Terms[i] {
				t.Fatal("bloom")
			}
		}
		for i := range x.Cent.Sum {
			if d := x.Cent.Sum[i] - y.Cent.Sum[i]; d > 1e-3 || d < -1e-3 {
				t.Fatalf("centroid sum differs by %g", d)
			}
		}
	}
	id := s.Identity()
	h := randHead(s, rng, 9)
	z := s.Clone(h)
	s.Merge(&z, id)
	if !bytes.Equal(s.Encode(nil, z), s.Encode(nil, h)) {
		t.Fatal("identity is not neutral")
	}
	var _ agg.Range = h.Epochs
}
