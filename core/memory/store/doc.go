// Package store is the one memory package of modelrunner (memory V2, W2.4): the union of the former core/principals (multi-tenant scopes, lexicon,
// provenance, rollback), core/store, filler/emergent (the emergent structure, the block index, summaries), filler/segment (tokenizer, Segmenter) and
// filler/ingest (bulk document ingest, moved to memory/filler in W5.1). It imports memory/models and gpuer only; filler, caller and worker parts import store + models and never each
// other. The file headers say which former package a file came from.
//
// # Format store/2 (memory V2, W4.4/W4.5)
//
// store/2 is the ONLY directory format; there is no reader for format 1, no converter and no switch (a directory without a FORMAT file is refused with a
// *models.FormatError). A memory directory holds FORMAT, LOCK (exclusive process lock), CURRENT + manifest-*.json and runs/<id>/ (gpuer/storage/lsm),
// wal/*.seg (gpuer/storage/seglog, one record per batch) and the side files of the layers above. The pieces:
//
//   - cs_engine.go   open, batches, commit = WAL append then apply, visible epoch only after the append
//   - cs_seal.go     Seal: WAL rotate -> run files -> one manifest edit {epoch, WAL position} -> WAL truncate
//   - cs_runs.go     the files of a run, the resident tables loaded at open (never a token)
//   - cs_read.go     epoch-bounded views (Snapshot): pinned runs + tail filtered by epoch, BM25, provenance, blocks
//   - cs_compact.go  k-way merge of runs (lsm.MergeRuns), tombstoned blocks leave the disk, conditional manifest replace
//   - struct*.go     the emergent structure (units, graph rows, words, postings, checkpoint) in the WAL and in the run files; open loads the vocabulary and the checkpoint only, units, rows and postings stay on disk (struct_disk.go)
//   - structure.go   the Structure: the emergent units, the affinity graph, the retrieval (seeds, spreading); overview.go communities, summaries, orientation; overview_prov.go provenance counters
//   - memory_stream.go the endless stream of a person as WAL events
//   - lock.go        the exclusive per-directory process lock
//
// # Access
//
// Since W2.5 the per-principal state that the brain kept lives here too: Memory (memory_index.go) with the structure Index, the side files
// (titles, summaries), the endless Stream, the OutcomeLog (outcomes.go: what learning from use reads, learn.go: how the affinity is learned from it) and the rollback stage Maintenance.Revert. The emergent segmenter type of V1/V2.W3, which had the name Memory, is the Structure now.
//
// The structure index is reached ONLY through three access types of a Memory (memory_access.go): Writer (exclusive lease; Begin/Block/Mark/
// Commit/Seal), Snapshot (read view: pins the runs of the content store (lease) and the tail at its epoch; the settle of the open unit happens when it is
// taken, SnapOpts{Settle}) and Maintenance (ApplyCoRetrieval, ResetLearning, AddSummary, RunSummaries, Revert, Compact, GC). Reading never writes. A Snapshot is
// taken per read phase and closed before any Maintenance write of the same memory (design R4; checked by the epoch comparison,
// StaleSnapshotReads, and by the lease of the pinned runs).
package store
