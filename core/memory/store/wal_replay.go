package store

import (
	"fmt"
	"sort"

	"github.com/siherrmann/gpuer/storage/seglog"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// WAL replay of store/2 (memory V2, W4.3; design 3.6). Used by cs_engine.go openContent (the structure deltas are applied by struct*.go).
//
// Replay applies ONLY what the WAL stores: blocks, final units with their centroid and rare terms, edges, vocabulary, marks, tombstones and the filler
// checkpoint. It NEVER links units: it never calls the segmenter, the linker, the embedder or the emergent Memory (W4.0 measured the linking at
// 12-30 us/token, >99 % of today's open time). What is derived from the stored tail - the lexicon postings and the aggregate counters - is derived from
// the BLOCKS in O(tail tokens) (~0.1 us/token). store/wal_replay_test.go enforces the rule by scanning this file's identifiers.

// ReplayResult describes one replay.
type ReplayResult struct {
	Batches   int          // batches handed to the callback
	Skipped   int          // intact batches with an epoch <= after (already contained in the runs)
	Before    int          // intact records before the start position (skipped without decoding)
	Last      models.Epoch // epoch of the last applied batch (0 if none)
	End       models.WALPos
	TornBytes int64 // bytes after the last intact record of a segment (a torn or damaged tail)
}

// Replay scans the WAL, skips every record before from and every batch with epoch <= after, and calls fn for each following batch in epoch order.
// The epochs must continue without a hole at after+1 (ErrWALGap otherwise); a torn or damaged tail record simply ends its segment (seglog.Scan), and
// such a batch was never acknowledged. fn may be nil. A callback error stops the replay. After a successful Replay Append is allowed.
func (w *WAL) Replay(from models.WALPos, after models.Epoch, fn func(*models.WALBatch) error) (ReplayResult, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	var res ReplayResult
	res.End = from
	expect := after + 1
	var cbErr error
	goodEnd := map[uint32]int64{}
	err := w.log.Scan(func(r seglog.Record) bool {
		goodEnd[r.Loc.Seg] = intconv.To[int64](r.Loc.Off) + r.Loc.Span(1)
		pos := models.WALPos{Seg: r.Loc.Seg, Off: r.Loc.Off}
		if pos.Less(from) {
			res.Before++
			return true
		}
		if r.Kind != models.WALKindBatch {
			cbErr = fmt.Errorf("%w: record %s has kind %d", ErrWALBadRecord, r.Loc, r.Kind)
			return false
		}
		b, err := models.DecodeWALBatch(r.Payload)
		if err != nil {
			cbErr = fmt.Errorf("%w: record %s: %v", ErrWALBadRecord, r.Loc, err)
			return false
		}
		ep := b.Begin.Epoch
		if ep <= after {
			res.Skipped++
			return true
		}
		if ep != expect {
			cbErr = fmt.Errorf("%w: record %s has epoch %d, expected %d", ErrWALGap, r.Loc, ep, expect)
			return false
		}
		if fn != nil {
			if err := fn(b); err != nil {
				cbErr = err
				return false
			}
		}
		res.Batches++
		res.Last = ep
		res.End = models.WALPos{Seg: r.Loc.Seg, Off: intconv.To[uint64](goodEnd[r.Loc.Seg])}
		expect++
		return true
	})
	if err == nil {
		err = cbErr
	}
	if err != nil {
		return res, err
	}
	for _, si := range w.log.Segments() {
		if d := si.Size - goodEnd[si.Seg]; d > 0 {
			res.TornBytes += d
		}
	}
	w.last = after
	if res.Last > 0 {
		w.last = res.Last
	}
	w.recovered = true
	return res, nil
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------

// TailPosting is one entry of the lexicon postings of the tail: block and term frequency.
type TailPosting struct {
	Block models.BlockID
	TF    uint32
	Epoch models.Epoch // epoch of the batch that wrote the block (a view at epoch E ignores later postings)
}

// TailMark is a turn boundary with the epoch of its batch.
type TailMark struct {
	Epoch models.Epoch
	Pos   uint64
}

// TailTombstone is a tombstone with the epoch from which it hides content.
type TailTombstone struct {
	Epoch models.Epoch
	models.WALTombstone
}

// TailAgg are the head aggregates of the tail, derived at replay (design 3.4: not stored in the WAL).
type TailAgg struct {
	Batches, Blocks, Units, Edges, Tokens uint64
	Lo, Hi                                models.Epoch // epoch range of the applied batches
}

// Tail is the in-memory state of the not yet sealed batches: the stored data in write order plus the data derived from the blocks (postings).
// It is built by Apply, once per replayed batch, and by the writer for every batch it commits (Live == Replay). Not safe for concurrent writes.
type Tail struct {
	Blocks     []models.WALBlock
	Units      []models.WALUnit
	Edges      []models.WALEdge
	Vocab      []string // words VocabBase, VocabBase+1, ...
	VocabBase  uint32
	Marks      []TailMark
	Tombstones []TailTombstone
	Ckpt       []byte // the newest filler checkpoint
	Sources    map[uint64]models.Source
	Epoch      models.Epoch       // epoch of the last applied batch
	Batches    []*models.WALBatch // every applied batch in order (the run writer and the structure replay read them)
	hasStruct  bool               // a batch carried structure records

	lex  map[int32][]TailPosting
	agg  TailAgg
	dead map[models.BlockID]models.Epoch
}

// NewTail starts an empty tail; vocabNext is the number of words already in the runs (the next word id).
func NewTail(vocabNext uint32) *Tail {
	return &Tail{VocabBase: vocabNext, Sources: map[uint64]models.Source{}, lex: map[int32][]TailPosting{}, dead: map[models.BlockID]models.Epoch{}}
}

// Apply adds one batch. It copies the stored records and derives the postings from the block tokens; nothing is linked or recomputed.
func (t *Tail) Apply(b *models.WALBatch) error {
	ep := b.Begin.Epoch
	if ep <= t.Epoch {
		return fmt.Errorf("store: tail got epoch %d after %d", ep, t.Epoch)
	}
	next := t.VocabBase + intconv.To[uint32](len(t.Vocab))
	for _, v := range b.Vocab {
		if v.First != next {
			return fmt.Errorf("store: tail vocabulary of epoch %d starts at word %d, expected %d", ep, v.First, next)
		}
		t.Vocab = append(t.Vocab, v.Words...)
		next += intconv.To[uint32](len(v.Words))
	}
	t.Sources[b.Begin.Source.ID] = b.Begin.Source
	for i := range b.Blocks {
		blk := b.Blocks[i]
		t.Blocks = append(t.Blocks, blk)
		t.agg.Tokens += uint64(len(blk.Tokens))
		tf := map[int32]uint32{}
		for _, tok := range blk.Tokens {
			tf[tok]++
		}
		terms := make([]int32, 0, len(tf))
		for term := range tf {
			terms = append(terms, term)
		}
		sort.Slice(terms, func(a, c int) bool { return terms[a] < terms[c] })
		for _, term := range terms {
			t.lex[term] = append(t.lex[term], TailPosting{Block: blk.ID, TF: tf[term], Epoch: ep})
		}
	}
	t.Batches = append(t.Batches, b)
	t.Units = append(t.Units, b.Units...)
	t.Edges = append(t.Edges, b.Edges...)
	for _, m := range b.Marks {
		t.Marks = append(t.Marks, TailMark{Epoch: ep, Pos: m.Pos})
	}
	for _, ts := range b.Tombstones {
		t.Tombstones = append(t.Tombstones, TailTombstone{Epoch: ep, WALTombstone: ts})
		for _, r := range ts.Refs {
			if _, ok := t.dead[r]; !ok {
				t.dead[r] = ep
			}
		}
	}
	if b.HasCkpt {
		t.Ckpt = append(t.Ckpt[:0], b.Ckpt...)
	}
	t.Epoch = ep
	t.agg.Batches++
	t.agg.Blocks += uint64(len(b.Blocks))
	t.agg.Units += uint64(len(b.Units))
	t.agg.Edges += uint64(len(b.Edges))
	if t.agg.Lo == 0 {
		t.agg.Lo = ep
	}
	t.agg.Hi = ep
	return nil
}

// Postings is the posting list of term in the tail (blocks in write order).
func (t *Tail) Postings(term int32) []TailPosting { return t.lex[term] }

// DF is the number of tail blocks that contain term.
func (t *Tail) DF(term int32) int { return len(t.lex[term]) }

// Dead reports the epoch from which a block is hidden by a tombstone that names it.
func (t *Tail) Dead(id models.BlockID) (models.Epoch, bool) {
	e, ok := t.dead[id]
	return e, ok
}

// Agg returns the head aggregates of the tail.
func (t *Tail) Agg() TailAgg { return t.agg }

// ReplayTail replays the WAL into a fresh Tail (the open path of W4.4): batches after `after`, starting at from, vocabulary continuing at vocabNext.
func (w *WAL) ReplayTail(from models.WALPos, after models.Epoch, vocabNext uint32) (*Tail, ReplayResult, error) {
	t := NewTail(vocabNext)
	res, err := w.Replay(from, after, t.Apply)
	return t, res, err
}
