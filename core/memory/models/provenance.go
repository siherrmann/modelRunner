package models

import (
	"fmt"
)

// PromotionRequest is what the approve callback sees.
type PromotionRequest struct {
	User   string
	From   string // principal id of the source
	To     string // "global" or a principal id
	Blocks []PromotionBlock
}

// PromotionBlock is one block proposed for a broader scope.
type PromotionBlock struct {
	Ref    Ref
	Tokens []int32
}

// ProvKind is the kind of one provenance record.
type ProvKind uint8

const (
	ProvNew  ProvKind = 1
	ProvDup  ProvKind = 2
	ProvDel  ProvKind = 3
	ProvMark ProvKind = 4 // a turn / import boundary: Ref carries the stream position (tokens) after it; gives every turn its own write epoch
)

// ProvRec is one provenance record.
type ProvRec struct {
	Kind   ProvKind
	Member uint32 // compact member id (Manager.MemberID); 0 = system
	Seq    uint64 // write epoch
	Ref    Ref
	TimeMs int64
}

// ReattrEvent is one kept write of a re-attributed unit.
type ReattrEvent struct {
	Kind   uint8  `json:"k"`
	Member uint32 `json:"m"`
	Seq    uint64 `json:"s"`
	TimeMs int64  `json:"t"`
}

// ReattrUnit lists the kept writes of one surviving unit.
type ReattrUnit struct {
	Ref    uint64        `json:"ref"`
	Events []ReattrEvent `json:"events"`
}

// UnitProv is the provenance of one live unit.
type UnitProv struct {
	Ref    Ref
	Seq    uint64 // write epoch of the creating write
	Member uint32
	TimeMs int64
	Writes int // creating write + deduplicated re-writes in the current lifetime
}

// SourceMeta describes where a block came from.
type SourceMeta struct {
	Source    string
	Version   uint32
	Pos0      int
	Level     uint8
	CtxTokens []int32
	Children  []uint64
	// Writer is the compact member id (Manager.MemberID) recorded as the author in the provenance log (0 = system).
	Writer uint32
}

// Ref identifies a block across the whole manager and is stable across seals,
// compactions and restarts: scope number (20 bits) | block id within the scope (44 bits; Parts splits the id into a 20-bit shard and a 24-bit local part).
type Ref uint64

// Parts unpacks a reference.
func (r Ref) Parts() (scopeNum, shard, local uint64) {
	return uint64(r) >> 44, uint64(r) >> 24 & 0xfffff, uint64(r) & 0xffffff
}

func (r Ref) String() string {
	a, b, c := r.Parts()
	return fmt.Sprintf("%d/%d/%d", a, b, c)
}

// RefOf is the Ref of block id in scope number scopeNum (store/2: the shard bits of a Ref are the upper bits of the 44-bit block id).
func RefOf(scopeNum uint64, id BlockID) Ref { return Ref(scopeNum<<44 | uint64(id)&(1<<44-1)) }

// Block is the logical block id of the Ref inside its scope.
func (r Ref) Block() BlockID { return BlockID(uint64(r) & (1<<44 - 1)) }

// Scope is the scope number of the Ref.
func (r Ref) Scope() uint64 { return uint64(r) >> 44 }
