package worker

import (
	"time"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// affinity.go (W6, P5b): the cheap half of learning from use -- applying a principal's outcome log to its structure. It replaces the Hebbian feedback that
// the caller used to apply inside the turn: the caller now only WRITES recall records (caller/outcomes.go), and this runs at every idle tick of the worker.
//
// Incremental by construction: the position behind the last record handled is kept as a watermark inside the log directory (store.WatermarkAffinity), so
// a tick reads only what was appended since, whatever the size of the log. A rollback that rewrote the log starts a new generation; the stale watermark is
// recognised, what was learned is undone (store.Maintenance.ResetLearning) and the surviving log is learned again from its beginning -- the only full
// scan, and only after a rollback.

// AffinityReport says what one ApplyOutcomes call did.
type AffinityReport struct {
	Scanned int               // log records read (all kinds)
	Events  int               // co-retrieval events among them
	Reset   bool              // the log had been rewritten: learning restarted from its beginning
	Learn   store.LearnReport // summed over the batches (Version and Weights are those of the last)
	Took    time.Duration
}

// applyBatch bounds the events one combiner call sees (and so the size of the sample set).
const applyBatch = 256

// ApplyOutcomes reads the recall records of the principal's outcome log after the affinity watermark, applies them as co-retrieval events and advances
// the watermark. The watermark moves only after the structure accepted the events (at-least-once; the use channel saturates, see store/learn.go).
func ApplyOutcomes(pm *store.Memory, o store.LearnOpts) (AffinityReport, error) {
	t0 := time.Now()
	var rep AffinityReport
	ol := pm.OutcomeLog()
	var events []models.CoRetrieval
	next, reset, err := ol.Scan(ol.Watermark(store.WatermarkAffinity), func(r models.Outcome) bool {
		rep.Scanned++
		if co, ok := r.CoRetrieval(); ok {
			events = append(events, co)
		}
		return true
	})
	if err != nil {
		return rep, err
	}
	rep.Events, rep.Reset = len(events), reset
	if reset {
		if err := pm.Maintenance().ResetLearning(); err != nil {
			return rep, err
		}
	}
	for i := 0; i < len(events); i += applyBatch {
		lr, err := pm.Maintenance().ApplyCoRetrieval(events[i:min(i+applyBatch, len(events))], o)
		if err != nil {
			return rep, err
		}
		rep.Learn.Events += lr.Events
		rep.Learn.Grounded += lr.Grounded
		rep.Learn.Samples += lr.Samples
		rep.Learn.UseEdges += lr.UseEdges
		if i == 0 {
			rep.Learn.LossBefore = lr.LossBefore
		}
		rep.Learn.LossAfter, rep.Learn.Version, rep.Learn.Weights, rep.Learn.Moved = lr.LossAfter, lr.Version, lr.Weights, lr.Moved
	}
	if rep.Scanned > 0 || reset {
		if err := ol.SetWatermark(store.WatermarkAffinity, next); err != nil {
			return rep, err
		}
	}
	rep.Took = time.Since(t0)
	return rep, nil
}
