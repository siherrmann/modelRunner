package store

import (
	"unsafe"

	"github.com/siherrmann/modelrunner/core/intconv"
)

// vocab.go (W3.5): the vocabulary of a structure in a compact form. The Go map[string]uint32 + []string it replaces cost ~100 bytes per word (two string
// headers, map buckets, one allocation per word); here a word is 16 bytes of index + its bytes in one arena + 8 bytes of hash slots. The vocabulary is
// O(distinct words), not O(tokens), but for a store of a few million tokens it was the largest part of the resident structure.
//
// The arena only grows and its bytes are never modified, so a string handed out by word (a view into the arena) stays valid for the life of the process.
// A purge blanks a word (its string is gone for lookups and for the files written afterwards); the bytes of a blanked word stay in the arena of the running
// process until it exits.
type vocabulary struct {
	arena []byte
	start []uint32 // per word: offset in the arena
	size  []uint32 // per word: length in bytes (0 for a blanked word)
	slots []uint32 // open addressing: word id + 1, 0 = empty, tomb = deleted
	used  int      // slots in use (words + tombstones)
	live  int      // words with a string
}

const tomb = ^uint32(0)

func newVocabulary() *vocabulary { return &vocabulary{slots: make([]uint32, 1024)} }

func vocabHash(s string) uint64 {
	h := uint64(14695981039346656037)
	for i := 0; i < len(s); i++ {
		h ^= uint64(s[i])
		h *= 1099511628211
	}
	h ^= h >> 32
	return h
}

// n is the number of word ids (blanked words included).
func (v *vocabulary) n() int { return len(v.start) }

// word returns the string of id as a view into the arena ("" for a blanked word).
func (v *vocabulary) word(id uint32) string {
	n := v.size[id]
	if n == 0 {
		return ""
	}
	return unsafe.String(&v.arena[v.start[id]], int(n)) // #nosec G103 -- the arena is append only, a word is never overwritten
}

func (v *vocabulary) eq(id uint32, s string) bool {
	n := int(v.size[id])
	if n != len(s) {
		return false
	}
	return n == 0 || string(v.arena[v.start[id]:int(v.start[id])+n]) == s
}

// lookup returns the id of s.
func (v *vocabulary) lookup(s string) (uint32, bool) {
	if s == "" {
		return 0, false
	}
	mask := intconv.To[uint64](len(v.slots) - 1)
	for i := vocabHash(s) & mask; ; i = (i + 1) & mask {
		switch e := v.slots[i]; e {
		case 0:
			return 0, false
		case tomb:
		default:
			if v.eq(e-1, s) {
				return e - 1, true
			}
		}
	}
}

// intern returns the id of s, adding the word (id = n) if it is new; added reports that.
func (v *vocabulary) intern(s string) (id uint32, added bool) {
	if id, ok := v.lookup(s); ok {
		return id, false
	}
	return v.append(s), true
}

// append adds s under the next id without looking it up (the caller knows it is absent, or that the empty string stands for a blanked word).
func (v *vocabulary) append(s string) uint32 {
	id := intconv.To[uint32](len(v.start))
	v.start = append(v.start, intconv.To[uint32](len(v.arena)))
	v.size = append(v.size, intconv.To[uint32](len(s)))
	v.arena = append(v.arena, s...)
	if s != "" {
		v.live++
		v.insert(id, s)
	}
	return id
}

func (v *vocabulary) insert(id uint32, s string) {
	if (v.used+1)*2 > len(v.slots) {
		v.rehash()
	}
	mask := intconv.To[uint64](len(v.slots) - 1)
	for i := vocabHash(s) & mask; ; i = (i + 1) & mask {
		if e := v.slots[i]; e == 0 || e == tomb {
			if e == 0 {
				v.used++
			}
			v.slots[i] = id + 1
			return
		}
	}
}

func (v *vocabulary) rehash() {
	size := len(v.slots)
	for (v.live+1)*5 > size*2 { // at most 2/5 full after the rebuild (it was 1/4: 4 bytes per slot are a quarter of a megabyte per 16 k words)
		size *= 2
	}
	v.slots = make([]uint32, size)
	v.used = 0
	mask := intconv.To[uint64](size - 1)
	for id := range v.start {
		if v.size[id] == 0 {
			continue
		}
		s := v.word(uint32(id))
		for i := vocabHash(s) & mask; ; i = (i + 1) & mask {
			if v.slots[i] == 0 {
				v.slots[i] = uint32(id) + 1
				v.used++
				break
			}
		}
	}
}

// set replaces the string of an existing id (a run that blanks or restores a word at load time); the empty string blanks it.
func (v *vocabulary) set(id uint32, s string) {
	if old := v.word(id); old != "" {
		v.remove(id, old)
	}
	v.start[id] = intconv.To[uint32](len(v.arena))
	v.size[id] = intconv.To[uint32](len(s))
	v.arena = append(v.arena, s...)
	if s != "" {
		v.live++
		v.insert(id, s)
	}
}

// blank removes the string of id.
func (v *vocabulary) blank(id uint32) {
	if old := v.word(id); old != "" {
		v.remove(id, old)
		v.size[id] = 0
	}
}

func (v *vocabulary) remove(id uint32, s string) {
	mask := intconv.To[uint64](len(v.slots) - 1)
	for i := vocabHash(s) & mask; ; i = (i + 1) & mask {
		switch e := v.slots[i]; e {
		case 0:
			return
		case id + 1:
			v.slots[i] = tomb
			v.live--
			return
		}
	}
}

// from returns copies of the strings of the ids [from, n).
func (v *vocabulary) from(from int) []string {
	out := make([]string, 0, v.n()-from)
	for id := from; id < v.n(); id++ {
		out = append(out, string(v.arena[v.start[id]:v.start[id]+v.size[id]]))
	}
	return out
}

// trim copies the arrays to their exact size (after a load: append leaves up to a quarter of slack in each).
func (v *vocabulary) trim() {
	v.arena = append(make([]byte, 0, len(v.arena)), v.arena...)
	v.start = append(make([]uint32, 0, len(v.start)), v.start...)
	v.size = append(make([]uint32, 0, len(v.size)), v.size...)
}
