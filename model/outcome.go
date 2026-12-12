package model

// The classes of Outcome.Class.
const (
	CLASS_OK           = "ok"           // the call did what the task asked and the check held
	CLASS_EMPTY        = "empty"        // it ran, but the result was empty
	CLASS_ERROR        = "error"        // the call failed
	CLASS_MISSING_PATH = "missing-path" // the call named a path that does not exist
	CLASS_TEST_RED     = "test-red"     // build or tests ran and failed
)

// The kinds of Outcome.Kind.
const (
	OUTCOME_TOOL   = "tool"   // a verified tool call (CreateOutcome writes these)
	OUTCOME_RECALL = "recall" // a turn of the memory: the blocks it showed and used
)

// Outcome is one record of a principal's outcome log, what learning from use
// reads: a verified tool call with the task it was for, or a turn of the
// memory with the blocks it was shown.
//
// Validation tags: cre (append the record).
//
// Parameters:
//   - Principal: the principal whose log it is.
//   - Kind: OUTCOME_TOOL or OUTCOME_RECALL (filled by create and list).
//   - Task, Call: the task as the user worded it and the tool call (a recall
//     record: Task is the hash of the question).
//   - Class: CLASS_OK, ...; empty on create: derived from Exit and Output.
//   - Refs: the stored blocks the call was based on, or the turn was shown.
//   - Seq, Time, Judgement: its position in the log, when it was written
//     (unix seconds) and the user's last verdict ("good", "bad" or "").
type Outcome struct {
	Principal string   `json:"principal" cre:"min1"`
	Kind      string   `json:"kind,omitempty"`
	Task      string   `json:"task" cre:"min1"`
	Call      string   `json:"call" cre:"min1"`
	Class     string   `json:"class,omitempty" cre:"max0 || frmok,empty,error,missing-path,test-red"`
	Exit      *int     `json:"exit,omitempty"`
	Output    string   `json:"output,omitempty"`
	Refs      []uint64 `json:"refs,omitempty"`
	Seq       uint64   `json:"seq,omitempty"`
	Time      int64    `json:"time,omitempty"`
	Judgement string   `json:"judgement,omitempty"`
}

// OutcomeFilter narrows ListOutcome.
//
// Validation tags: lst (list).
//
// Parameters:
//   - Principal: the principal whose log to read.
//   - Limit: the newest records only (0 = all).
type OutcomeFilter struct {
	Principal string `json:"principal" lst:"min1"`
	Limit     int    `json:"limit,omitempty" lst:"min0"`
}
