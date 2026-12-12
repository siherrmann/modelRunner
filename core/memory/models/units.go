package models

// Unit is one node of the unified graph: an emergent segment of the word stream, or a summary (Start == End == -1, Text set). A unit is
// self-contained (W3.5): its word ids, the blocks its words come from, its centroid and its rare words are part of its record, so a unit is
// read from a unit page without the stream log it was cut from. Its edges live in the graph of the structure.
type Unit struct {
	ID         int32
	Start, End int // word range [Start, End) in the stream of the structure (-1, -1 for a summary)
	Cent       []float32
	Rare       []uint32 // ids of the rare words (df <= RareDF when the unit was linked)
	Words      []uint32 // word ids of the unit (nil for a summary)
	Blocks     []uint64 // keys of the blocks the words come from, in stream order (a summary: the blocks of its members are found through its edges)
	BlockOff   []int32  // per block: the offset in Words of the first word that comes from it (0 for a block that began before the unit); block i spans Words[BlockOff[i]:BlockOff[i+1]]
	Text       string   // summaries only
}

// SegConfig controls the content-driven boundary detection (EM-LLM style:
// surprise + representation drift, then a local modularity-like refinement).
type SegConfig struct {
	Window     int     // tokens on each side of a candidate boundary (W)
	MinUnit    int     // minimal unit length
	MaxUnit    int     // forced split length
	Gamma      float64 // threshold = mean + Gamma*std of the boundary signal
	SurpriseW  float64 // weight of the surprise z-score in the signal
	RefineR    int     // refinement radius (0 = off)
	DriftOnly  bool
	BlankPrior float64 // tiny prior: extra signal after a run of >= 2 newline tokens (0 = none)
	SurpriseOn bool
	// SurpriseCap bounds the bigram table of the surprise model (distinct bigrams kept; when it overflows all counts are halved and the zeros dropped).
	// 0 = DefaultSurpriseCap.
	SurpriseCap int
}

// Span is a token's byte range.
type Span struct{ Start, End int }

// BlockHit is a retrieved block and its activation.
type BlockHit struct {
	Key   uint64
	Score float32
	Seed  bool // the block overlaps a seed unit (directly matched), not only a neighbour reached by spreading
}

// SummaryRec is a summary unit in storable form: its text and the blocks of the units it summarises.
type SummaryRec struct {
	Text    string   `json:"text"`
	Members []uint64 `json:"members"`
}

// MapEntry is one line of the orientation prefix.
type MapEntry struct {
	Kind  string // MapDir (a source directory counter) or MapTopic (a community of units)
	Node  int32  // community id (topics)
	Level int
	Unit  int32 // the unit the text comes from (topics; -1 if none)
	Size  int   // units of the community (topics); sources of the directory (dirs)
	Text  string
}

// Kinds of MapEntry.
const (
	MapDir   = "dir"
	MapTopic = "topic"
)

// SeedOpts controls one retrieval step. Everything is bounded:
// O(units) for the seed scan (a flat scan here, the device scan in the
// engine), then O(Steps * Keep * MaxDeg) for the propagation.
type SeedOpts struct {
	Seeds    int     // similarity seeds
	Budget   int     // returned units
	Steps    int     // propagation rounds (0 = similarity only)
	Decay    float32 // per-round decay
	Keep     int     // active nodes kept per round
	Lex      bool    // add rare-token (lexical) seeds
	SeedTemp float32
	// Spread, when set, replaces the graph's spreading activation as the expansion operator (Steps must still be > 0).
	Spread func(seeds map[int32]float32) map[int32]float32
}

// UnitHit is one retrieved unit.
type UnitHit struct {
	ID    int32
	Score float32
	Seed  bool
}

// DirStat is the exact aggregate of one directory of the sources (a path prefix): how many distinct sources, blocks and tokens live below it and when they were written.
type DirStat struct {
	Path    string
	Sources int
	Blocks  int64
	Tokens  int64
	FirstMs int64 // time of the first and the last write of a block of the directory (unix ms; 0 = unknown)
	LastMs  int64
}

// Topic is a community of units: a theme of the memory.
type Topic struct {
	ID      int32
	Units   int
	Text    string // its summary if it has one, else the text of its most central unit
	Summary bool
	Central int32
}

// Overview is the answer to "what is in this memory": exact provenance counters (from the aggregates of the content store, no unit is read) and
// the topics of the structure (from the communities of the unit graph and their summaries).
type Overview struct {
	Epoch     uint64
	FirstMs   int64 // time of the first and the last write of a live block of the scope (unix ms; 0 = unknown)
	LastMs    int64
	Sources   int
	Blocks    int64
	Tokens    int64
	Units     int
	Dirs      []DirStat // directories by tokens, descending (sources without a directory are only in the totals)
	Topics    []Topic   // communities by size, descending
	Pending   int       // communities waiting for a summary
	Summaries int
}
