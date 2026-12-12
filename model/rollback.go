package model

import "time"

// Rollback is an exact, crash-safe rollback of a principal: it removes what
// was written after a cut (an epoch or a time) or what one contributor wrote,
// with everything derived from it. Create fills ID, Removed, Tokens and
// Created; a dry run only Removed and Tokens.
//
// Validation tags: cre (roll back).
//
// Parameters:
//   - Principal: the principal to roll back.
//   - ToEpoch: keep the commits up to this epoch (nil: no epoch cut).
//   - ToTime: keep what was written at or before this time.
//   - Contributor, Since: remove what this member wrote (since Since).
//   - User: act as this user (group admin or the person; "" = the system
//     administrator).
//   - Reason: recorded in the audit log.
//   - DryRun: report what would be removed and change nothing.
//   - Removed, Tokens: the units removed (or that would be) and their tokens.
type Rollback struct {
	ID          string    `json:"id,omitempty"`
	Principal   string    `json:"principal" cre:"min1"`
	ToEpoch     *uint64   `json:"toEpoch,omitempty"`
	ToTime      time.Time `json:"toTime,omitempty"`
	Contributor string    `json:"contributor,omitempty"`
	Since       time.Time `json:"since,omitempty"`
	User        string    `json:"user,omitempty"`
	Reason      string    `json:"reason,omitempty"`
	DryRun      bool      `json:"dryRun,omitempty"`
	Removed     int       `json:"removed"`
	Tokens      int64     `json:"tokens"`
	Created     int64     `json:"created,omitempty"` // unix ms
}

// RollbackFilter narrows ListRollback.
//
// Validation tags: lst (list).
//
// Parameters:
//   - Principal: the principal whose finished rollbacks to list.
type RollbackFilter struct {
	Principal string `json:"principal" lst:"min1"`
}
