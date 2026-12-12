package models

import (
	"time"
)

// CompactStats reports one compaction pass.
type CompactStats struct {
	Runs        int // runs merged (0: nothing to do)
	Dropped     int // blocks physically removed (killed by tombstones)
	BytesBefore int64
	BytesAfter  int64
}

// LexHits is the lexical (BM25) result of one scope of the context.
type LexHits struct {
	Principal string // "" = global
	Kind      Kind
	Level     int
	Hits      []LexHit
}

// LexHit is one lexical candidate.
type LexHit struct {
	Ref   Ref
	Score float64
}

// ForgetSink is told which blocks no longer exist after an exact deletion: the hook for derived indexes that keep pointers to blocks.
type ForgetSink interface {
	// Forgotten reports blocks that no longer exist; the sink must drop every pointer to them.
	Forgotten(ids []uint64)
}

// Result is one candidate block of a retrieval over the scopes of a context.
type Result struct {
	Ref       Ref
	Kind      Kind
	Level     int     // specificity level of the scope inside the Context (0 global, then acting groups, personal last)
	Principal string  // principal id ("" = global)
	Score     float32 // the ranking score the producer assigned (BM25 for the lexical stage)
}

// Stats summarises a scope.
type Stats struct {
	Blocks, Tokens int64
	Runs           int // sealed runs
	TailBatches    int // committed batches not yet sealed
	TailUnits      int64
	ResidentBytes  int64 // resident tables of the runs (block info, dedup and source index)
	DiskBytes      int64 // runs + WAL
	WALBytes       int64
	Epoch          uint64
	LastSeal       time.Duration
	Tombstones     int64
}

// Note is one excerpt presented with a question and the principal it came from ("" = global).
type Note struct {
	Text      string
	Principal string
	Role      string  // NoteShared | NoteExcerpt | NoteCards ("" = a note of unknown role)
	Value     float64 // NoteExcerpt: the retrieval value of the excerpt (the idf share of the question's words it contains)
}

// Roles of a Note: the shared text in front of the excerpts (summaries, maps), a retrieved excerpt, the exact aggregates of the question.
const (
	NoteShared  = "shared"
	NoteExcerpt = "excerpt"
	NoteCards   = "cards"
)
