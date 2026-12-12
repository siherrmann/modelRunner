package models

import "context"

// source.go: what the memory's TEXT store asks of whoever feeds it. The memory defines this contract itself and knows nothing about the feeder: plain values only (strings,
// ints, maps), no type of the miner or of any other module. The feeder -- today the miner's catalog, wired in by miner/cmd/kb -- implements AtomSource or just calls
// brain.Endless.SyncAtoms with the complete wanted set.

// SourceAtom is one unit of text the memory should hold.
type SourceAtom struct {
	// Hash is the content hash of the atom (stable: equal texts have equal hashes). The difference between two syncs is computed from it, so an unchanged atom is never
	// woven again and a vanished one is taken back.
	Hash string
	Text string
	// Scope is the target: "global" (or "") for the shared corpus, otherwise a principal id (group:<id> or user:<id>).
	Scope string
	// Origin is the source document the atom belongs to (a path, a URL, a ticket id): the atoms of one origin are woven together as one document, in Seq order.
	Origin string
	// Seq is the position of the atom inside its origin.
	Seq int
	// Meta is optional free metadata (title, ...). The first atom of an origin that has "title" names the document.
	Meta map[string]string
}

// AtomSource delivers the COMPLETE wanted set (not a delta): everything that should be in the text store. Whatever was synced before and is missing now is taken back
// (the same convention as the memory head's Sync(want)).
type AtomSource interface {
	Atoms(ctx context.Context) ([]SourceAtom, error)
}

// AtomSyncReport is what one sync did.
type AtomSyncReport struct {
	Origins   int // documents wanted
	Added     int // new origins woven
	Replaced  int // origins whose atoms changed (the old version is replaced exactly)
	Unchanged int // origins left alone
	Removed   int // origins taken back
	AtomsNew  int // atom hashes that were not in the store before
	AtomsGone int // atom hashes that left with a replaced or removed origin
	Ingest    IngestStats
}
