// Package filler is the WRITE side of the memory (memory V2 W5.1): it turns the text of a conversation turn or of a document into token blocks and puts them
// into the store through the public store API (Scope/Context appends, Memory.Writer/Batch for the structure index). It owns the stream layout of a turn
// ("User: ...\nAssistant: ...\n\n"), the cutting of a stream into 128-token blocks, the document weave (title header + chunks), the bulk ingest and the sharing of an
// exchange into a group.
//
// Imports: the standard library, gpuer, memory/models and memory/store; never caller, worker, llm, brain or cli (memory/depguard_test.go). The model enters
// through the two small interfaces Encoder and Detokenizer, which memory/brain implements with the loaded tokenizer.
//
// What stays in store although it is "writing": the segmenter and the linker of the emergent structure (Segmenter, bigram table, similarity/rare-word
// edges) are one state with the structure checkpoint and the sealed unit pages (Structure); the title book and the ingest hook that feeds the structure are
// part of the Memory. They are reached by the filler through Memory.Writer/Batch.Block, not duplicated here.
package filler
