package store

import (
	"crypto/sha256"
	"encoding/binary"
	"hash/fnv"
	"sync"
	"sync/atomic"

	"github.com/siherrmann/gpuer/storage/lsm"
	"github.com/siherrmann/gpuer/storage/page"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// cs_types.go: the data types of the store/2 content engine (memory V2, W4.4). One contentStore owns ONE memory directory:
//
//	FORMAT  LOCK  CURRENT manifest-*.json  runs/<id>/...  wal/*.seg  side files of the layers above
//
// What a state consists of:
//
//	runs   immutable files written by Seal (blocks.pg + meta/refs/dead/prov/post/src/stream sorted runs + the structure files of struct.go)
//	base   the resident tables derived from the runs at open (block info, dedup index, source index): immutable once built, replaced at Seal
//	tail   everything committed after the last Seal: the decoded WAL batches (models.WALBatch) plus the derived lookup tables
//
// A generation (gen) bundles runs, base and tail. Readers pin a gen (and the lsm runs) and filter the append-only tail by epoch, so a Snapshot is
// stable while writers commit and while Seal/Compact swap the generation (design 3.1: RCU by pointer swap).

// blockInfo is the resident record of one block (40 bytes). n == 0 means: no such block.
type blockInfo struct {
	n      uint16 // tokens
	level  uint8
	flags  uint8
	ver    uint32 // version of the primary source
	src    uint64 // primary source id
	pos0   uint64 // stream position of the first token (session blocks)
	h1, h2 uint64 // content hash (dedup): h1 keys the index, h2 completes the 128 bits
}

// baseInfo is the resident record of a sealed block (32 bytes): blockInfo without the stream position, which only the blocks of a personal stream have (baseTables.pos).
type baseInfo struct {
	n      uint16
	level  uint8
	flags  uint8
	ver    uint32
	src    uint64
	h1, h2 uint64
}

func (b baseInfo) info(pos0 uint64) blockInfo {
	return blockInfo{n: b.n, level: b.level, flags: b.flags, ver: b.ver, src: b.src, pos0: pos0, h1: b.h1, h2: b.h2}
}

func (b blockInfo) base() baseInfo {
	return baseInfo{n: b.n, level: b.level, flags: b.flags, ver: b.ver, src: b.src, h1: b.h1, h2: b.h2}
}

// srcEntry is one reference of a source to a block (the primary one or a dedup re-write).
type srcEntry struct {
	id  uint32 // block ids stay below 2^31 (cb.addBlock refuses more), so 8 bytes per entry instead of 16
	ver uint32
}

func mkSrc(id models.BlockID, ver uint32) srcEntry { return srcEntry{intconv.To[uint32](id), ver} }

// tailBlk is the info of a block created after the last Seal, with its creation epoch.
type tailBlk struct {
	blockInfo
	birth models.Epoch
}

type tailRef struct {
	id    models.BlockID
	src   uint64
	ver   uint32
	epoch models.Epoch
}

// provEntry is one provenance record with the position it was written at (epoch, index inside the batch).
type provEntry struct {
	epoch models.Epoch
	i     uint32
	rec   models.ProvRec
}

// tailX is the content-level data of the tail, next to the WAL-derived *Tail (postings, blocks, tombstones). Append-only; readers filter by epoch.
type tailX struct {
	info    map[models.BlockID]tailBlk
	byHash  map[uint64]models.BlockID
	bySrc   map[uint64][]srcEntry
	refs    []tailRef
	prov    []provEntry
	srcName map[uint64]string
	toks    map[models.BlockID][]int32
	order   []models.BlockID // blocks in creation order
	stream  []streamEv       // stream events (struct.go / stream.go)
	nextID  models.BlockID
}

func newTailX() *tailX {
	return &tailX{info: map[models.BlockID]tailBlk{}, byHash: map[uint64]models.BlockID{}, bySrc: map[uint64][]srcEntry{},
		srcName: map[uint64]string{}, toks: map[models.BlockID][]int32{}}
}

// baseTables are the resident tables of the sealed runs. Immutable after construction.
type baseTables struct {
	blk     []baseInfo                // index = block id
	pos     map[models.BlockID]uint64 // stream position of the blocks that have one (personal streams)
	dead    []uint64                  // bitmap, bit id: killed by a tombstone
	nLive   int64
	tokens  int64      // live tokens
	byHash  *hashIndex // content hash -> block id (compact open addressing)
	bySrc   map[uint64][]srcEntry
	srcName map[uint64]string
	maxID   models.BlockID // highest id ever assigned in the runs (dead ones included)
}

func newBase() *baseTables {
	return &baseTables{pos: map[models.BlockID]uint64{}, byHash: newHashIndex(0, nil), bySrc: map[uint64][]srcEntry{}, srcName: map[uint64]string{}}
}

func (b *baseTables) info(id models.BlockID) (blockInfo, bool) {
	if uint64(id) >= uint64(len(b.blk)) || b.blk[id].n == 0 {
		return blockInfo{}, false
	}
	return b.blk[id].info(b.pos[id]), true
}

func (b *baseTables) isDead(id models.BlockID) bool {
	w := uint64(id) >> 6
	return w < uint64(len(b.dead)) && b.dead[w]>>(uint64(id)&63)&1 == 1
}

// runMeta is Run.Meta of a content run.
type runMeta struct {
	MinBlock  uint64 `json:"minBlock"` // first block id with data in blocks.pg (0 = none)
	MaxBlock  uint64 `json:"maxBlock"` // highest block id ever assigned up to this run (dead ones included)
	Blocks    int64  `json:"blocks"`
	Tokens    int64  `json:"tokens"`
	Units     int64  `json:"units,omitempty"`
	MinUnit   int64  `json:"minUnit,omitempty"`
	UnitHi    int64  `json:"unitHi,omitempty"` // exclusive upper bound of the unit ids of the unit pages (ids below MinUnit that were purged leave holes)
	Words     int64  `json:"words,omitempty"`  // structure vocabulary words in this run
	HasStr    bool   `json:"struct,omitempty"`
	UDeadDone bool   `json:"udeadDone,omitempty"` // the units listed in udead.run were dropped from every file of the structure (a full merge)
}

// runSet is an opened run: its files, reference counted (the generation and every Snapshot that pins it hold one reference).
type runSet struct {
	cs   *contentStore
	run  lsm.Run
	dir  string
	meta runMeta
	refs atomic.Int32

	mu    sync.Mutex
	files map[string]*lsm.RunReader
	fhs   map[string]lsm.File
	pg    map[string]*page.Reader
}

func (r *runSet) retain() *runSet { r.refs.Add(1); return r }

func (r *runSet) release() {
	if r.refs.Add(-1) == 0 {
		r.closeAll()
	}
}

func (r *runSet) closeAll() {
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, f := range r.fhs {
		_ = f.Close()
	}
	for _, p := range r.pg {
		_ = p.Close()
	}
	r.files, r.fhs, r.pg = nil, nil, nil
}

// gen is one generation of the visible state.
type gen struct {
	runs  []*runSet
	base  *baseTables
	tail  *Tail
	tx    *tailX
	man   *lsm.Manifest
	extra models.StoreExtra
}

// ---- hashing, ids ----

// sourceID is the numeric id of a source string (document id, "stream", ...). Deterministic, so a restart finds the same id.
func sourceID(name string) uint64 {
	h := fnv.New64a()
	_, _ = h.Write([]byte(name))
	return h.Sum64()
}

// blockHash is the dedup key of a block: the zone (global knowledge / personal session), the level, the stream position for session blocks (the same
// tokens at another position are another block) and the tokens. 128 bits of SHA-256.
func blockHash(kind models.Kind, level uint8, pos0 uint64, toks []int32) (h1, h2 uint64) {
	h := sha256.New()
	var b [8]byte
	b[0], b[1] = byte(kind), level
	h.Write(b[:2])
	if kind != models.Global {
		binary.LittleEndian.PutUint64(b[:], pos0)
		h.Write(b[:])
	}
	var t [4]byte
	for _, x := range toks {
		binary.LittleEndian.PutUint32(t[:], uint32(x))
		h.Write(t[:])
	}
	s := h.Sum(nil)
	return binary.LittleEndian.Uint64(s), binary.LittleEndian.Uint64(s[8:])
}
