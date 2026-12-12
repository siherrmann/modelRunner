package brain

import (
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// memory_endless_struct.go: the emergent structure of the two scopes in the live path. Every stored block (user stream block or global document
// block) is also fed, as text, to the emergent structure (store.Structure) of its scope (write side: memory/filler; read side: memory/caller, which fuses
// the structure candidates with the BM25 candidates by reciprocal rank). Nothing in the structure is typed: the same code serves code, documents,
// histories and chat.
//
// Since W2.5 the structure index of a principal belongs to its store.Memory (one Scope + index pair per principal); since W2.6 it is reached through Snapshot
// (reads; the settle of the open unit happens when the snapshot is taken), Writer and Maintenance.

// uidx is the memory of the active user that has a structure index (nil = structure off).
func (e *Endless) uidx() *store.Memory { return e.view().UserIndex() }

// structText renders block tokens as the text fed to the structure index ("" on a decode error); it is the Text hook of the Memories set.
func (e *Endless) structText(toks []int32) string {
	s, err := e.MR.Tokenizer.Decode(toks)
	if err != nil {
		return ""
	}
	return s
}

// ensureStruct attaches the structure index of the global scope (loaded from the store, not rebuilt) and registers the ingest hook.
func (e *Endless) ensureStruct() error { return e.mem.OpenGlobalIndex() }
