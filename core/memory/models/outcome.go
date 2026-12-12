package models

import (
	"strings"
)

// outcome.go (W6, P5b): the record types of the outcome log of a principal -- the only source of "learning from real use". Three kinds of records are
// appended to one log (store.OutcomeLog):
//
//   - OutcomeRecall: a turn put retrieved blocks in front of a question; Refs are the blocks shown, Grounded those of them whose rare words the answer
//     used. The pair structure of the shown blocks (the co-retrieval) is the label the affinity weights and the use channel learn from.
//   - OutcomeTool: a task was answered by a tool call and the result was verified (Class): did the file exist, did the search hit, did the build
//     and the tests pass. Task is the user's wording, Call the normalised call, Refs the stored blocks the call was based on.
//   - OutcomeJudge: the user's /good or /bad about an earlier record (Of; 0 = the newest record before it).
//
// The log holds the task text and the calls (the user's own words, like the golden log), never model output beyond the call, and is kept per principal
// next to the data it describes: rollback by epoch, time or contributor and the deletion of the principal remove it with the rest.

// OutcomeKind is the kind of an Outcome.
type OutcomeKind uint8

const (
	OutcomeRecall OutcomeKind = 1
	OutcomeTool   OutcomeKind = 2
	OutcomeJudge  OutcomeKind = 3
)

func (k OutcomeKind) String() string {
	switch k {
	case OutcomeRecall:
		return "recall"
	case OutcomeTool:
		return "tool"
	case OutcomeJudge:
		return "judge"
	}
	return "?"
}

// OutcomeClass is the verified class of a tool result.
type OutcomeClass string

const (
	ClassOK          OutcomeClass = "ok"           // the call did what the task asked and the check held (file exists, hit found, build green)
	ClassEmpty       OutcomeClass = "empty"        // ran, but the result was empty (a search without a hit)
	ClassError       OutcomeClass = "error"        // the call failed (non-zero exit, usage error, unknown flag)
	ClassMissingPath OutcomeClass = "missing-path" // the call named a path that does not exist
	ClassTestRed     OutcomeClass = "test-red"     // build or tests ran and failed
)

// Valid reports whether c is one of the known classes.
func (c OutcomeClass) Valid() bool {
	switch c {
	case ClassOK, ClassEmpty, ClassError, ClassMissingPath, ClassTestRed:
		return true
	}
	return false
}

// Success reports a verified success (the only class that is ever trained on as a positive example).
func (c OutcomeClass) Success() bool { return c == ClassOK }

// Hard reports a hard failure (a wrong call, as opposed to an empty result).
func (c OutcomeClass) Hard() bool {
	return c == ClassError || c == ClassMissingPath || c == ClassTestRed
}

// Outcome is one record of the outcome log. Seq, T, Epoch and Member are provenance filled by the log when Append is called (the caller may set them
// to replay an old record).
type Outcome struct {
	Seq    uint64       `json:"s"`
	Kind   OutcomeKind  `json:"k"`
	T      int64        `json:"t"`           // unix seconds
	Epoch  uint64       `json:"e,omitempty"` // commit epoch of the principal's store when the record was written
	Member uint32       `json:"m,omitempty"` // contributor (writer id) of the request
	Q      string       `json:"q,omitempty"` // recall: hash of the question (the text is not logged)
	Refs   []uint64     `json:"r,omitempty"` // blocks shown (recall) or consulted (tool)
	Ground []uint64     `json:"g,omitempty"` // recall: the shown blocks the answer used
	Task   string       `json:"a,omitempty"` // tool: the task as the user worded it
	Call   string       `json:"c,omitempty"` // tool: the normalised tool call
	Class  OutcomeClass `json:"x,omitempty"` // tool: the verified result class
	Judge  int8         `json:"j,omitempty"` // judge: +1 good, -1 bad
	Of     uint64       `json:"o,omitempty"` // judge: Seq of the record that is judged (0 = the newest earlier record)
}

// CoRetrieval is the label of the use channel: the blocks one answer was shown together (Blocks, in the order they were shown) and the subset the answer
// was grounded in (Used). Pairs of used blocks are what "these were useful together" is made of; a used block paired with a shown-but-unused one is the
// counter-example.
type CoRetrieval struct {
	Seq    uint64
	Blocks []uint64
	Used   []uint64
}

// Grounded reports whether the answer used at least one of the shown blocks.
func (c CoRetrieval) Grounded() bool { return len(c.Used) > 0 }

// CoRetrieval returns the co-retrieval event of a recall record (ok = false for other kinds or fewer than two blocks).
func (o Outcome) CoRetrieval() (CoRetrieval, bool) {
	if o.Kind != OutcomeRecall || len(o.Refs) < 2 {
		return CoRetrieval{}, false
	}
	return CoRetrieval{Seq: o.Seq, Blocks: o.Refs, Used: o.Ground}, true
}

// Touches reports whether the record is based on a block of the removed set (rollback: a record whose evidence was removed goes with it).
func (o Outcome) Touches(removed map[Ref]bool) bool {
	for _, r := range o.Refs {
		if removed[Ref(r)] {
			return true
		}
	}
	return false
}

// NormalizeCall brings a tool call into the form the log compares and trains on: code fences and a shell prompt are stripped, runs of white space
// outside quotes collapse to one space, and a trailing newline goes. Case is kept (paths and flags are case-sensitive).
func NormalizeCall(s string) string {
	s = strings.TrimSpace(s)
	if strings.HasPrefix(s, "```") {
		s = strings.TrimPrefix(s, "```")
		if i := strings.IndexByte(s, '\n'); i >= 0 {
			s = s[i+1:]
		}
		s = strings.TrimSpace(strings.TrimSuffix(strings.TrimSpace(s), "```"))
	}
	s = strings.TrimSpace(strings.Trim(s, "`"))
	s = strings.TrimSpace(strings.TrimPrefix(strings.TrimPrefix(s, "$ "), "> "))
	var b strings.Builder
	var quote rune
	space := false
	for _, r := range s {
		switch {
		case quote != 0:
			b.WriteRune(r)
			if r == quote {
				quote = 0
			}
		case r == '"' || r == '\'':
			quote = r
			if space {
				b.WriteByte(' ')
				space = false
			}
			b.WriteRune(r)
		case r == ' ' || r == '\t' || r == '\n' || r == '\r':
			space = b.Len() > 0
		default:
			if space {
				b.WriteByte(' ')
				space = false
			}
			b.WriteRune(r)
		}
	}
	return b.String()
}

// ClassifyResult derives the class of a tool result from its exit code and output when the tool does not state one: exit 0 with output is ok, exit 0
// without output is empty, a failed run that talks about a missing file or directory is missing-path, one that reports failing tests or a failed build
// is test-red, every other failure is an error.
func ClassifyResult(exit int, out string) OutcomeClass {
	low := strings.ToLower(out)
	missing := strings.Contains(low, "no such file") || strings.Contains(low, "cannot find") || strings.Contains(low, "does not exist") ||
		strings.Contains(low, "not found") || strings.Contains(low, "enoent")
	red := strings.Contains(out, "--- FAIL") || strings.Contains(out, "FAIL\t") || strings.Contains(low, "build failed") || strings.Contains(low, "tests failed") ||
		strings.Contains(low, "test failed") || strings.Contains(low, "compilation failed")
	switch {
	case exit == 0 && strings.TrimSpace(out) == "":
		return ClassEmpty
	case exit == 0:
		return ClassOK
	case missing:
		return ClassMissingPath
	case red:
		return ClassTestRed
	}
	return ClassError
}
