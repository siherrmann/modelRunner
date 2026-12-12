package models

import "strconv"

// Epoch is the commit counter of one memory (memory V2, W4.3; design 3.4). It is per memory, strictly monotonic and assigned by the single writer
// when a batch is committed: the batch with epoch E is the E-th commit. Epoch 0 means "nothing committed". (The V1 provenance sequence counted records
// and one mark per turn; the epoch counts commits, so `rollback --to-epoch N` changes its meaning with store/2, risk R6.)
type Epoch uint64

// Next is the epoch after e.
func (e Epoch) Next() Epoch { return e + 1 }

func (e Epoch) String() string { return strconv.FormatUint(uint64(e), 10) }

// BlockID and UnitID are the LOGICAL, stable ids of the store/2 content blocks and structure units (a re-layout changes only the translation table
// logical id -> (page, slot), never an id).
type (
	BlockID uint64
	UnitID  uint64
)

// WALPos addresses a position in the content WAL: segment number and byte offset inside the segment. It is stored in Manifest.Extra as "the first
// WAL byte that is not yet part of the runs"; replay starts there.
type WALPos struct {
	Seg uint32 `json:"seg"`
	Off uint64 `json:"off"`
}

// Less orders positions in write order.
func (p WALPos) Less(q WALPos) bool { return p.Seg < q.Seg || (p.Seg == q.Seg && p.Off < q.Off) }

func (p WALPos) String() string {
	return strconv.FormatUint(uint64(p.Seg), 10) + ":" + strconv.FormatUint(p.Off, 10)
}
