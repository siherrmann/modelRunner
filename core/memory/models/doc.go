// Package models holds the data types shared by the parts of the memory (store, filler, caller, worker, brain, cli): identities and rights, addresses and
// provenance, content blocks, query results, structure units, statistics, and the contract types of the store/2 format (epochs, the WAL record codec,
// FORMAT, page heads, affinity). It is a LEAF: it imports only the standard library and gpuer/** (memory V2, W2), owns no locks and no files, and its
// methods are pure functions of the value.
//
// It began as core/kvformat; the K/V block record, ModelSpec/LayerSpec/RopeSpec and the zone helpers of the removed device reader were deleted with
// store/2 (W4.5, archived in _quarantine/archived-V2/W4.5/models): a Block is now its token ids.
package models
