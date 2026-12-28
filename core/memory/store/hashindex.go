package store

import (
	"github.com/siherrmann/modelrunner/core/memory/models"

	"github.com/siherrmann/modelrunner/core/intconv"
)

// hashindex.go (W3.5, W9): the dedup index of the sealed blocks (first 64 bits of the content hash -> block id) as an open-addressing table. The Go map it replaces
// cost ~52 bytes per block (measured, 10 M tokens: 4.07 MB for 78 144 blocks). W3.5 made it two flat arrays (key + id, 12 bytes per slot, ~19 bytes per block);
// W9 drops the key array: the key of an entry is the h1 of the block it points to, which the resident block table (baseInfo) holds anyway, so a slot is 4
// bytes and a block ~6 bytes (open heap after the open: -1.0 MB at 10 M tokens). Block ids start at 1 and stay below 2^31, so id 0 marks an empty slot and
// ^0 a deleted one. The table never holds two entries with the same key (put replaces).
type hashIndex struct {
	ids  []uint32
	key  func(id uint32) uint64 // the key of the entry that points to the block id
	n    int                    // live entries
	used int                    // live entries + deleted slots
}

const hashDeleted = ^uint32(0)

// newHashIndex creates a table for about capacity entries; key gives the key of a block id (valid for every id the table holds).
func newHashIndex(capacity int, key func(id uint32) uint64) *hashIndex {
	size := 16
	for size*5 < capacity*8 {
		size <<= 1
	}
	return &hashIndex{ids: make([]uint32, size), key: key}
}

func (h *hashIndex) len() int {
	if h == nil {
		return 0
	}
	return h.n
}

// bytes is the memory of the table.
func (h *hashIndex) bytes() int64 {
	if h == nil {
		return 0
	}
	return int64(len(h.ids)) * 4
}

func (h *hashIndex) slot(k uint64) uint64 { return bigramHash(k) & intconv.To[uint64](len(h.ids)-1) }

// get returns the id stored under k.
func (h *hashIndex) get(k uint64) (models.BlockID, bool) {
	mask := intconv.To[uint64](len(h.ids) - 1)
	for i := h.slot(k); ; i = (i + 1) & mask {
		switch id := h.ids[i]; id {
		case 0:
			return 0, false
		case hashDeleted:
		default:
			if h.key(id) == k {
				return models.BlockID(id), true
			}
		}
	}
}

// put sets k -> id (replacing an earlier entry of k). The block id must already be in the table the key function reads.
func (h *hashIndex) put(k uint64, id models.BlockID) {
	if (h.used+1)*8 > len(h.ids)*5 {
		h.grow()
	}
	mask := intconv.To[uint64](len(h.ids) - 1)
	free := -1
	for i := h.slot(k); ; i = (i + 1) & mask {
		switch e := h.ids[i]; e {
		case 0:
			if free >= 0 {
				i = uint64(free)
			} else {
				h.used++
			}
			h.ids[i] = intconv.To[uint32](id)
			h.n++
			return
		case hashDeleted:
			if free < 0 {
				free = intconv.To[int](i)
			}
		default:
			if e != intconv.To[uint32](id) && h.key(e) == k {
				h.ids[i] = intconv.To[uint32](id)
				return
			}
			if e == intconv.To[uint32](id) {
				return // the same entry again
			}
		}
	}
}

// del removes the entry of the block id that was stored under k.
func (h *hashIndex) del(k uint64, id models.BlockID) {
	mask := intconv.To[uint64](len(h.ids) - 1)
	for i := h.slot(k); ; i = (i + 1) & mask {
		switch e := h.ids[i]; e {
		case 0:
			return
		case hashDeleted:
		default:
			if e == intconv.To[uint32](id) {
				h.ids[i] = hashDeleted
				h.n--
				return
			}
		}
	}
}

func (h *hashIndex) grow() {
	oi := h.ids
	size := 16
	for (h.n+1)*8 > size*3 { // the smallest table that is at most 3/8 full after the rebuild (deleted slots are dropped)
		size <<= 1
	}
	h.ids, h.n, h.used = make([]uint32, size), 0, 0
	for _, id := range oi {
		if id != 0 && id != hashDeleted {
			h.put(h.key(id), models.BlockID(id))
		}
	}
}

// clone returns an independent copy that reads its keys through key (a sealed base is immutable; readers keep the old one).
func (h *hashIndex) clone(key func(id uint32) uint64) *hashIndex {
	return &hashIndex{ids: append([]uint32(nil), h.ids...), key: key, n: h.n, used: h.used}
}
