package templates

import "strings"

// THINK_OPEN and THINK_CLOSE enclose the reasoning of a model that writes it in front of its answer.
const (
	THINK_OPEN  = "<think>"
	THINK_CLOSE = "</think>"
)

// OpensReasoning reports whether a formatted prompt already opened the reasoning of the answer, as the template of
// some models does. What the model generates then starts inside it: its text has THINK_CLOSE in it, but no THINK_OPEN.
func OpensReasoning(prompt string) bool { return strings.HasSuffix(prompt, THINK_OPEN) }

// ReplyTokenizer is implemented by templates whose models structure an answer with control tokens: ReplyTokens names
// the text they stand for.
type ReplyTokenizer interface {
	ReplyTokens() map[string]string
}
