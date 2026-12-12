package store

import (
	"fmt"
	"math/rand"
	"testing"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

// TestVocabularyMatchesMap: the compact vocabulary behaves like the map + slice it replaces under interning, blanking, resetting and growth.
func TestVocabularyMatchesMap(t *testing.T) {
	v := newVocabulary()
	ref := map[string]uint32{}
	var words []string
	r := rand.New(rand.NewSource(2))
	for i := 0; i < 30000; i++ {
		w := fmt.Sprintf("w%d_%d", r.Intn(12000), r.Intn(3))
		if r.Intn(40) == 0 {
			w = fmt.Sprintf("long%0*d", 50+r.Intn(200), i)
		}
		id, added := v.intern(w)
		rid, ok := ref[w]
		if added == ok {
			t.Fatalf("%q: added=%v but known=%v", w, added, ok)
		}
		if !ok {
			rid = uint32(len(words))
			ref[w] = rid
			words = append(words, w)
		}
		if id != rid {
			t.Fatalf("%q: id %d, want %d", w, id, rid)
		}
		if r.Intn(500) == 0 && len(words) > 10 { // blank a random word
			b := uint32(r.Intn(len(words)))
			if words[b] != "" {
				delete(ref, words[b])
				words[b] = ""
				v.blank(b)
			}
		}
		if r.Intn(900) == 0 && len(words) > 10 { // restore a blanked word under its id (a run that sets it again)
			b := uint32(r.Intn(len(words)))
			nw := fmt.Sprintf("again%d", i)
			if words[b] != "" {
				delete(ref, words[b])
			}
			words[b] = nw
			ref[nw] = b
			v.set(b, nw)
		}
	}
	if v.n() != len(words) {
		t.Fatalf("%d ids, want %d", v.n(), len(words))
	}
	for id, w := range words {
		if v.word(uint32(id)) != w {
			t.Fatalf("word %d is %q, want %q", id, v.word(uint32(id)), w)
		}
	}
	for w, id := range ref {
		if got, ok := v.lookup(w); !ok || got != id {
			t.Fatalf("lookup %q = %d,%v want %d", w, got, ok, id)
		}
	}
	if _, ok := v.lookup("never seen"); ok {
		t.Fatal("found a word that was never added")
	}
	cp := v.from(100)
	if len(cp) != len(words)-100 || cp[0] != words[100] {
		t.Fatal("from")
	}
}

// TestHashIndexMatchesMap: the compact dedup index behaves like the map it replaced under inserts, replacements, conditional deletes and growth.
func TestHashIndexMatchesMap(t *testing.T) {
	keys := map[uint32]uint64{} // id -> key, the role of the block table
	h := newHashIndex(0, func(id uint32) uint64 { return keys[id] })
	ref := map[uint64]uint32{}
	r := rand.New(rand.NewSource(8))
	for i := 0; i < 60000; i++ {
		k := r.Uint64()
		if r.Intn(5) == 0 && len(ref) > 0 { // reuse a key
			for kk := range ref {
				k = kk
				break
			}
		}
		id := uint32(1 + r.Intn(1<<30))
		switch r.Intn(4) {
		case 0, 1:
			keys[id] = k
			h.put(k, models.BlockID(id))
			ref[k] = id
		case 2:
			if v, ok := ref[k]; ok { // delete with the right id
				h.del(k, models.BlockID(v))
				delete(ref, k)
			}
		case 3:
			h.del(k, models.BlockID(id)) // wrong id: nothing happens (unless it is the stored one)
			if ref[k] == id {
				delete(ref, k)
			}
		}
		if i%1000 == 0 {
			if h.len() != len(ref) {
				t.Fatalf("step %d: %d entries, want %d", i, h.len(), len(ref))
			}
		}
	}
	for k, v := range ref {
		if got, ok := h.get(k); !ok || uint32(got) != v {
			t.Fatalf("key %x: %d,%v want %d", k, got, ok, v)
		}
	}
	if _, ok := h.get(12345); ok {
		t.Fatal("found an absent key")
	}
	keys[5] = 777
	c := h.clone(func(id uint32) uint64 { return keys[id] })
	c.put(777, 5)
	if _, ok := h.get(777); ok {
		t.Fatal("the clone shares its slots with the original")
	}
	if c.len() != h.len()+1 {
		t.Fatal("clone size")
	}
}
