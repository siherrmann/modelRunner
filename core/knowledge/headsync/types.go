package headsync

// Atom is one unit of text with the content hash that identifies it. Equal texts share one hash; the hash is the identity the head knows the atom by.
type Atom struct {
	Hash string
	Text string // may be empty for an atom the head already holds (live or returning)
}

// State is what a head store holds, readable without a device.
type State struct {
	// ModelSig identifies the model the places belong to (Signature).
	ModelSig string
	// Live are the hashes of the atoms whose places are in the head; Dead the ones that are known but taken back (they come back without being read again).
	Live, Dead map[string]bool
	// Places is the number of live places.
	Places int
}

// Counts returns the live atoms and places.
func (s *State) Counts() (atoms, places int) {
	if s == nil {
		return 0, 0
	}
	return len(s.Live), s.Places
}

// Delta is what a Sync would do for a wanted set.
type Delta struct {
	Add, Restore, Remove []string // atom hashes, sorted
}

// Empty reports whether nothing changes.
func (d Delta) Empty() bool { return len(d.Add)+len(d.Restore)+len(d.Remove) == 0 }

// Result is what one Sync did.
type Result struct {
	Added, Restored, Removed, Kept int
	Places                         int  // places written
	Skipped                        int  // atoms without a place (shorter than two tokens)
	LeftOut                        int  // atoms that did not fit (Options.MaxPlaces)
	Compacted                      bool // the store was rewritten smaller
	Current                        bool // nothing had to change: the model was not even loaded
	LiveAtoms, LivePlaces          int  // the table after the call
}
