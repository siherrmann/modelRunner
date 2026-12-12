// Package caller is the READ side of the memory (memory V2 W5.2): it answers a question from the stores of the scopes a request may see. It runs on the
// store API only (Snapshot views of the structure index and of the lexical store, Context for the ACL door), in four parts:
//
//   - retrieve.go  the candidates of a question: BM25 of every visible scope + the emergent structure + the second hop, fused by reciprocal rank
//   - present.go   what the model sees: excerpt windows, the notes block, the mental map and the summaries (the prompt text)
//   - draft.go     the Brain as a draft source of speculative decoding (gpuer/core/spec/draftindex over the stored token streams)
//   - outcomes.go  what a turn leaves behind for learning: the outcome log (recall records: shown and used blocks; verified tool results; judgements)
//
// Imports: the standard library, gpuer, memory/models and memory/store; never filler, worker, llm, brain or cli (memory/depguard_test.go). The model enters
// through the small interface Tokenizer, which memory/brain implements with the loaded tokenizer.
package caller

import (
	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// Tokenizer is the part of the model's tokenizer the read side needs (plain: no BOS, no special tokens).
type Tokenizer interface {
	Encode(s string) ([]int32, error)
	Decode(toks []int32) (string, error)
}

// Config are the knobs of the read side. Zero fields mean "off" (AdmitK and RecallWindow: see the field docs).
type Config struct {
	AdmitK          int  // candidates per turn
	RecallWindow    int  // tokens of the matching window per recalled block (0 = the whole block)
	RecallText      int  // blocks recalled as text in front of the question
	RecallSummaries int  // summaries the question activates, per scope
	Orientation     int  // word budget of the mental map (0 = off)
	Hops            int  // follow the best user fact into the global scope
	Struct          bool // the emergent structure candidates join the BM25 candidates
}

// RecallOn reports whether the turn puts retrieved text in front of the question.
func (c Config) RecallOn() bool {
	return c.RecallText > 0 || c.RecallSummaries > 0 || c.Orientation > 0
}

// Caller answers questions. It holds no per-turn state: the outcome of a retrieval is the Recall it returns.
type Caller struct {
	Tok Tokenizer
	Cfg Config
}

// text renders block tokens for the structure index ("" when the tokenizer cannot decode them).
func (c *Caller) text(toks []int32) string {
	s, err := c.Tok.Decode(toks)
	if err != nil {
		return ""
	}
	return s
}

// View is what a request sees: the memories of the scopes, the request context of the active user (the ACL door) and the user's stream. memory/brain
// builds one per read phase from the active user.
type View struct {
	Mem     *store.Memories
	Ctx     *store.Context // nil = no active user
	User    string
	UserMem *store.Memory // the active user's memory (nil = none)
	Stream  *store.Stream // the active user's stream (nil = none)
	Acting  []string      // group principals the request acts as
	Struct  bool          // the structure index is on
}

// GlobalIndex is the memory of the global scope when it has a structure index (nil = structure off).
func (v View) GlobalIndex() *store.Memory {
	if g := v.Mem.Global(); g.HasIndex() {
		return g
	}
	return nil
}

// UserIndex is the memory of the active user when it has a structure index (nil = structure off).
func (v View) UserIndex() *store.Memory {
	if v.UserMem.HasIndex() {
		return v.UserMem
	}
	return nil
}

// GroupSides returns the memories of the acting groups the user may read RIGHT NOW (membership is re-checked every turn: a member who was removed stops
// seeing the group at once).
func (v View) GroupSides() []*store.Memory {
	if v.Ctx == nil {
		return nil
	}
	var out []*store.Memory
	for _, pid := range v.Acting {
		if _, err := v.Ctx.ScopeOf(pid); err != nil {
			continue
		}
		if g := v.Mem.CachedGroup(pid); g != nil {
			out = append(out, g)
		} else if v.Struct {
			if g, err := v.Mem.Group(v.Ctx, pid); err == nil {
				out = append(out, g)
			}
		}
	}
	return out
}

// HasStored reports whether any block is stored in a visible scope.
func (v View) HasStored() bool {
	n := blocksOf(v.Mem.Global())
	if v.Ctx != nil && v.Ctx.UserScope() != nil {
		n += blocksOf(v.UserMem)
	}
	for _, g := range v.GroupSides() {
		n += blocksOf(g)
	}
	return n > 0
}

func blocksOf(pm *store.Memory) int64 {
	sn := pm.LexView()
	defer sn.Close()
	return sn.Blocks()
}

// StreamLog is the token log of the active user's stream (nil = none).
func (v View) StreamLog() []int32 {
	if v.Stream == nil {
		return nil
	}
	return v.Stream.Log
}

// StreamBlockTokens returns the tokens of a block of the active user's stream from the in-memory token log (no store read).
func (v View) StreamBlockTokens(r models.Result) ([]int32, bool) {
	if r.Kind != models.User {
		return nil, false
	}
	ord, ok := v.Stream.Ord(r.Ref)
	log := v.StreamLog()
	if !ok || (ord+1)*models.StreamBlockTokens > len(log) {
		return nil, false
	}
	return log[ord*models.StreamBlockTokens : (ord+1)*models.StreamBlockTokens], true
}
