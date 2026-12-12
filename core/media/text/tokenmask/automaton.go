package tokenmask

// Automaton is the shape Constrainer needs from a row grammar: the legal next
// tokens from a state, how a token advances it, and whether a state may legally
// end the grammar there.
//
// Allowed must be sorted ascending and must not be modified by the caller. A
// state that is not terminal and allows nothing is a dead end, and the row is
// then decoded freely rather than stalled.
type Automaton interface {
	Allowed(state State) []int32
	Step(state State, token int32) (State, bool)
	Terminal(state State) bool
}
