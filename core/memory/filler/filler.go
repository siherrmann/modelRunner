package filler

import (
	"sync"
	"time"

	"github.com/siherrmann/modelrunner/core/memory/store"
)

// Encoder turns text into the token ids the store keeps (plain: no BOS, no special tokens). memory/brain implements it with the loaded tokenizer.
type Encoder interface {
	Encode(s string) ([]int32, error)
}

// Detokenizer renders token ids as the text fed to the structure index (the Memory side files and the structure see text, the store keeps ids).
type Detokenizer interface {
	Decode(toks []int32) (string, error)
}

// Filler writes the text of turns and documents into the store of the principals of one Manager. It is safe for concurrent use; the
// callers (memory/brain) serialise whole turns themselves.
type Filler struct {
	Mgr *store.Manager
	Mem *store.Memories // per-principal memories (structure index, side files, stream)
	Enc Encoder
	Dec Detokenizer
	// Roles are the roles of the acting principal (global ingest adds the global-writer role).
	Roles []string
	// ChunkTokens: a document is woven in chunks of at most this many tokens (the title header counts), at least models.StreamBlockTokens of body.
	ChunkTokens int
	// TurnTokens is the length of an exchange rendered with the model's chat template (the hot-window accounting of Turn.N); nil = 0.
	TurnTokens func(u, a string) int
	// Observe gets the tokens appended to the active user's stream, ObserveGlobal the tokens of every ingested global document (the draft index; nil = nobody).
	Observe, ObserveGlobal func(toks []int32)

	mu    sync.Mutex
	stats Stats
}

// Stats are counters of the write side (diagnostics, evaluation).
type Stats struct {
	BlocksAppended, GlobalBlocks int
	AppendNanos                  int64
}

// Stats returns a copy of the counters.
func (f *Filler) Stats() Stats {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.stats
}

// text renders block tokens for the structure index ("" when the tokenizer cannot decode them).
func (f *Filler) text(toks []int32) string {
	s, err := f.Dec.Decode(toks)
	if err != nil {
		return ""
	}
	return s
}

func (f *Filler) addAppended(d time.Duration) {
	f.stats.BlocksAppended++
	f.stats.AppendNanos += int64(d)
}
