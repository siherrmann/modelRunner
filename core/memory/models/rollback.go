package models

import (
	"time"
)

// RollbackSpec selects what to roll back. Exactly one of ToEpoch (HasEpoch), ToTime, Contributor must be set.
type RollbackSpec struct {
	Principal   string    `json:"principal"`
	ToEpoch     uint64    `json:"toEpoch,omitempty"`
	HasEpoch    bool      `json:"hasEpoch,omitempty"`
	ToTime      time.Time `json:"toTime,omitempty"`      // keep everything written at or before this time
	Contributor string    `json:"contributor,omitempty"` // remove what this member wrote ...
	Since       time.Time `json:"since,omitempty"`       // ... at or after this time (zero = ever)
	Reason      string    `json:"reason,omitempty"`
}

// RollbackPlan is the resolved selection and the write-ahead record of its execution.
type RollbackPlan struct {
	ID      string       `json:"id"`
	Spec    RollbackSpec `json:"spec"`
	Actor   string       `json:"actor"`
	Created int64        `json:"created"`
	PID     string       `json:"pid"`

	HasCut    bool   `json:"hasCut"`    // epoch cut: writes with epoch > CutSeq are selected
	CutSeq    uint64 `json:"cutSeq"`    // the epoch that stays
	CutPos    uint64 `json:"cutPos"`    // stream position (tokens) of the last kept mark; 0 if none
	CutTimeMs int64  `json:"cutTimeMs"` // time of the newest record at or before the cut (derived logs newer than this go)
	Member    uint32 `json:"member"`    // contributor mode: the member's compact id
	SinceMs   int64  `json:"sinceMs"`   // contributor mode: writes at or after this time

	Refs         []uint64       `json:"refs"` // the units to remove
	Blocks       int            `json:"blocks"`
	Tokens       int64          `json:"tokens"`
	ByMember     map[string]int `json:"byMember"`
	Promoted     int            `json:"promotedRetracted"`      // copies promoted from removed units that were retracted from global / groups
	TokenHashes  []string       `json:"tokenHashes,omitempty"`  // hashes of the removed units' tokens (kept so promoted copies can be found after the units are gone)
	Reattr       []ReattrUnit   `json:"reattr,omitempty"`       // surviving units whose creating write was removed: their kept writes are re-recorded
	PromotedRefs []uint64       `json:"promotedRefs,omitempty"` // the retracted promoted copies (global / other groups): their derived index files are cleaned too

	Stage     string   `json:"stage"` // last completed stage
	StageDone []string `json:"stageDone"`
	Finished  int64    `json:"finished,omitempty"`
	Resumed   int      `json:"resumed,omitempty"`
}

// RollbackStage is a unit of work of the layers above the store (rebuild derived indexes, restore adapters, trim logs). Run must be
// idempotent: it is re-run after a crash.
type RollbackStage struct {
	Name string
	Run  func(p *RollbackPlan) error
}

// RemovedSet is the set of removed refs.
func (p *RollbackPlan) RemovedSet() map[Ref]bool {
	m := make(map[Ref]bool, len(p.Refs))
	for _, r := range p.Refs {
		m[Ref(r)] = true
	}
	return m
}

// Done reports whether a stage completed.
func (p *RollbackPlan) Done(stage string) bool {
	for _, s := range p.StageDone {
		if s == stage {
			return true
		}
	}
	return false
}
