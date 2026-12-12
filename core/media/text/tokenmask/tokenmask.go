// Package tokenmask holds what a constrained decoder needs from a grammar: the
// shape of an automaton over tokens (see Automaton) and the two ways to choose a
// token among the legal ones (see Pick and PickFromCandidates).
//
// It exists for tool calling. A model asked to invoke a command line tool has to
// spell the grammar of that tool exactly, and a small model frequently does not:
// it invents a subcommand, drops a flag dashes, leaves out an argument. Every
// one of those costs a generation, a refusal and a retry. Constraining the
// decoder removes the failure instead of detecting it, so an invalid command is
// not refused, it is unrepresentable.
//
// The package deliberately knows nothing about where a grammar came from. The
// command line grammar the coder uses is built in modalities/llm from tool
// definitions; any other automaton can sit in the same batch.
package tokenmask

// State is a position in an automaton. The zero State is the start.
type State int32

const (
	START State = 0 // TODO: add info
)
