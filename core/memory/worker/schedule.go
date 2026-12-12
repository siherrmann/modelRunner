package worker

import (
	"fmt"
	"time"
)

// SchedulePolicy decides WHEN a learning cycle (training + gate) may start. It is evaluated by an idle-time hook; the job itself runs in a separate
// process (the trainer), is checkpointed and can be killed at any moment without effect (nothing is promoted before the gate passed). The cheap
// part of learning (applying the outcome log to the affinity, learn.go) is not scheduled: it runs at every idle tick and costs O(new records).
type SchedulePolicy struct {
	MinIdle          time.Duration // no turn for this long
	MinNew           int           // verified tool outcomes added since the last cycle
	MinInterval      time.Duration // between two cycles of one principal
	MaxPerDay        int
	NeedGPUFree      bool // another heavy process (e.g. a Flint run) holds the GPU slot
	BackoffAfterFail time.Duration
}

// DefaultSchedule: after 10 minutes idle, at least 20 new verified outcomes, at most 2 cycles a day per principal.
func DefaultSchedule() SchedulePolicy {
	return SchedulePolicy{MinIdle: 10 * time.Minute, MinNew: 20, MinInterval: 6 * time.Hour, MaxPerDay: 2, NeedGPUFree: true, BackoffAfterFail: 12 * time.Hour}
}

// ScopeState is the bookkeeping of one principal's learning cycles.
type ScopeState struct {
	LastJob     time.Time
	LastFailure time.Time
	JobsToday   int
	DayStart    time.Time
	PendingNew  int // verified outcomes not yet trained on
}

// Decision explains a scheduling verdict.
type Decision struct {
	Run    bool
	Reason string
}

// Decide applies the policy.
func (p SchedulePolicy) Decide(s ScopeState, lastActivity, now time.Time, gpuBusy bool) Decision {
	switch {
	case now.Sub(lastActivity) < p.MinIdle:
		return Decision{false, fmt.Sprintf("active %s ago, wait for %s idle", now.Sub(lastActivity).Round(time.Second), p.MinIdle)}
	case s.PendingNew < p.MinNew:
		return Decision{false, fmt.Sprintf("%d new verified outcomes, need %d", s.PendingNew, p.MinNew)}
	case !s.LastJob.IsZero() && now.Sub(s.LastJob) < p.MinInterval:
		return Decision{false, "last job too recent"}
	case !s.LastFailure.IsZero() && now.Sub(s.LastFailure) < p.BackoffAfterFail:
		return Decision{false, "backing off after a failed job"}
	case p.MaxPerDay > 0 && s.JobsToday >= p.MaxPerDay && now.Sub(s.DayStart) < 24*time.Hour:
		return Decision{false, "daily job limit reached"}
	case p.NeedGPUFree && gpuBusy:
		return Decision{false, "GPU slot is busy"}
	}
	return Decision{true, "idle, enough new verified outcomes"}
}
