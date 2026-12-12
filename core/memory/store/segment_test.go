package store

import (
	"math/rand"
	"testing"
)

func TestTokenizeSpansMatchTokenize(t *testing.T) {
	s := "func Foo(a, b int) {\n\treturn a_b + 12\n}"
	tk, sp := Tokenize(s), TokenizeSpans(s)
	if len(tk) != len(sp) {
		t.Fatalf("%d vs %d", len(tk), len(sp))
	}
	for i := range tk {
		if s[sp[i].Start:sp[i].End] != tk[i] {
			t.Fatalf("token %d", i)
		}
	}
}

// TestBigramTableMatchesMapBelowCapacity: while fewer distinct bigrams than the capacity occur, the bounded table counts exactly like the Go map it
// replaced (the segmentation of small streams is unchanged), including across the growth of its slot array.
func TestBigramTableMatchesMapBelowCapacity(t *testing.T) {
	tb := newBigramTable(1 << 14)
	ref := map[uint64]uint32{}
	r := rand.New(rand.NewSource(3))
	for i := 0; i < 40000; i++ {
		k := uint64(r.Intn(100))<<32 | uint64(r.Intn(100))
		if r.Intn(4) == 0 {
			k = uint64(r.Intn(20))<<32 | uint64(r.Intn(20)) // hot bigrams
		}
		tb.inc(k)
		ref[k]++
		if i%997 == 0 {
			for kk, v := range ref {
				if tb.get(kk) != v {
					t.Fatalf("step %d: bigram %x counts %d, want %d", i, kk, tb.get(kk), v)
				}
				break
			}
		}
	}
	if len(ref) > tb.cap {
		t.Skipf("the stream has %d distinct bigrams (capacity %d)", len(ref), tb.cap)
	}
	if tb.n != len(ref) {
		t.Fatalf("table holds %d bigrams, the map %d", tb.n, len(ref))
	}
	for k, v := range ref {
		if tb.get(k) != v {
			t.Fatalf("bigram %x counts %d, want %d", k, tb.get(k), v)
		}
	}
}

// TestBigramTableAges: beyond its capacity the table stays bounded (counts are halved, zeros dropped); frequent bigrams survive, one-offs go.
func TestBigramTableAges(t *testing.T) {
	tb := newBigramTable(1000)
	for i := 0; i < 50; i++ {
		tb.inc(7<<32 | 9) // a frequent bigram
	}
	for i := 0; i < 20000; i++ {
		tb.inc(uint64(i+100)<<32 | uint64(i)) // one-offs
		if tb.n > tb.cap {
			t.Fatalf("table holds %d bigrams, capacity %d", tb.n, tb.cap)
		}
		if i%50 == 0 {
			tb.inc(7<<32 | 9) // the frequent bigram keeps occurring
		}
	}
	if got := tb.get(7<<32 | 9); got == 0 {
		t.Fatal("the frequent bigram was forgotten")
	}
	if len(tb.keys) > tb.maxSize {
		t.Fatalf("slot array %d above the maximum %d", len(tb.keys), tb.maxSize)
	}
}
