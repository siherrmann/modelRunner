package brain

import (
	"sync"
	"sync/atomic"

	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/templates"

	"github.com/siherrmann/modelrunner/core/memory/caller"
	"github.com/siherrmann/modelrunner/core/memory/filler"
	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
	"github.com/siherrmann/modelrunner/core/memory/worker"
)

// Endless is the two-scope infinite-context runtime (text reader, any model):
//
//   - every user has exactly ONE endless conversation stream. Its tokens are stored once, in 128-token blocks, in the user's scope on SSD
//     (a block holds its token ids; the store is "tokens + lexicon + structure");
//   - one GLOBAL scope (shared corpus, e.g. medical knowledge) is filled by IngestGlobal;
//   - a turn shows the model the recent turns of the conversation through its NORMAL context (hot turns, rendered with the model's chat
//     template, prefix-cache reuse so only the new turns are prefilled) and everything older as retrieved TEXT excerpts in front of the question
//     (BM25 + emergent structure candidates of both scopes, memory_endless_text.go).
//
// The earlier KV/device reader (Recursive Flint memory attention, FlintMemory, far-field attention) was removed in W1 of memory V2
// (plans/memory-v2-master.md): the text reader runs on every model.
type Endless struct {
	MR  *llm.ModelRunner
	Cfg EndlessConfig

	mgr       *store.Manager
	mem       *store.Memories  // per-principal memory state (structure indexes; W2.5)
	fill      *filler.Filler   // the write side (W5.1): turns, blocks, documents, sharing
	dr        caller.Drafter   // the draft index of the Brain (W5.2)
	compactor worker.Compactor // compaction of the stores in idle time (brain_work.go)

	mu        sync.Mutex
	user      string
	uctx      *store.Context
	acting    []string          // group principal ids the active context acts as (memory_principals.go)
	adSlots   *llm.AdapterSlots // brain_work.go
	adReg     *worker.AdapterRegistry
	exch      worker.ExchangeLog // golden entries and groundedness (brain_work.go)
	lastNotes []models.Note
	upm       *store.Memory // memory of the active (or last active) user: structure index, side files, stream, outcomes
	stm       *store.Stream // the active user's stream (log, turns, hot window, block refs); empty before the first Activate

	Stats EndlessStats
	// LastStats are the engine statistics of the last generation call (prefill/decode durations, token counts).
	LastStats llm.BatchedStats
	// Instruction is a system line put in front of every turn (empty = none).
	Instruction string
	// RecallText: the tokens of the best RecallText candidates are put in front of the question as real text (hot window).
	RecallText int
	// RecallSummaries: summaries (written by Idle) the question activates, per scope; Orientation: word budget of the mental map put in front (0 = off).
	RecallSummaries, Orientation int

	last    *caller.Recall // the last retrieval (candidates, question, top lexical hits); nil before the first one
	NoLearn bool           // learning from use is off: the outcome log is still written, but nothing is applied to the affinity and no cycle is scheduled (the "learning off" control arm)
	// LearnTrainer starts a training cycle of the active user when the schedule allows (nil: the affinity is learned, adapters are not trained); LearnPolicy is
	// that schedule (zero: worker.DefaultSchedule).
	LearnTrainer worker.Trainer
	LearnPolicy  worker.SchedulePolicy
	// SummarizerOverride replaces the model as the summariser of Idle (tests).
	SummarizerOverride store.Summarizer
	NoThink            bool       // the turn starts with an empty reasoning block (fast answers; evaluation)
	turnMu             sync.Mutex // one model user at a time: turns, appends, ingests and idle-time summaries take it
	lastActive         atomic.Int64
	// IdleFactLines: Idle also asks the model for the concrete facts of every group and stores them in the same summary unit.
	IdleFactLines bool
	// Hops: follow the best user fact into the global scope (multi-hop questions that mix both scopes).
	Hops int

	tmpl templates.ChatTemplate // chat template of the model (renders the hot turns)

	// Speculative, DraftTokens: decode strategy of the turns (e.g. "brain"; empty = the engine default).
	Speculative []string
	DraftTokens int

	head *memHeadState // the memory head, read side (memhead.go); nil = off

	// Struct: the emergent structure candidates join the BM25 and summary candidates (see memory_endless_struct.go).
	Struct bool
}

// EndlessStats are counters of the runtime (diagnostics, evaluation).
type EndlessStats struct {
	Turns, ProbePasses            int
	ProbeNanos                    int64
	TTFTNanosLast                 int64
	PromptTokens, GeneratedTokens int
}

// EndlessConfig configures Endless. Zero fields take defaults.
type EndlessConfig struct {
	Dir             string       // root of the scope manager (memory graph directory)
	AdmitK          int          // candidates per turn (default 48)
	Admit           bool         // retrieve stored blocks for the question (default true via DefaultEndlessConfig)
	ChunkTokens     int          // global documents are woven in chunks of at most this many tokens (default 1024)
	Roles           []string     // roles of the acting principal
	Quota           models.Quota // per-user quota
	Struct          bool         // emergent structure candidates (on in DefaultEndlessConfig)
	RecallText      int          // retrieved blocks recalled as text in front of the question (default 1)
	NoThink         bool         // every turn starts with an empty reasoning block
	RecallSummaries int
	Orientation     int
	RecallWindow    int // tokens of the matching window put into the turn per recalled block (0 = whole block)
	HotTokens       int // cap of the recent turns kept in the prompt (0 = what the context allows)
}

// DefaultEndlessConfig returns the defaults with the retrieval pipeline on.
func DefaultEndlessConfig(dir string) EndlessConfig {
	return EndlessConfig{Dir: dir, Admit: true, Struct: true, RecallText: 3}
}

func (c EndlessConfig) withDefaults() EndlessConfig {
	if c.AdmitK <= 0 {
		c.AdmitK = 48
	}
	if c.RecallWindow == 0 {
		c.RecallWindow = 80
	}
	if c.ChunkTokens <= 0 {
		c.ChunkTokens = 1024
	}
	return c
}

// userDirOf is the per-user state directory (stream log, block refs, turn records).
func (e *Endless) userDirOf(user string) string { return store.UserStateDir(e.Cfg.Dir, user) }

// ---- users: activation, persistence ----

// Activate makes user the active stream: the previous one is suspended (saved), this one's log, block refs and turn records are loaded.
func (e *Endless) Activate(user string) error { return e.activateText(user) }

// Suspend saves the active user's state; the next Activate restores it.
func (e *Endless) Suspend() error { return e.suspendText() }

// ---- wiring of the memory parts (W5): the brain implements the model interfaces and hands the parts the state of the active user ----

// newFiller builds the write side of the open memory.
func (e *Endless) newFiller() *filler.Filler {
	tok := plainTok{e.MR}
	return &filler.Filler{
		Mgr: e.mgr, Mem: e.mem, Enc: tok, Dec: tok, Roles: e.Cfg.Roles, ChunkTokens: e.Cfg.ChunkTokens,
		TurnTokens:    e.turnTokens,
		Observe:       func(toks []int32) { e.dr.ObserveUser(e.user, toks) },
		ObserveGlobal: e.dr.ObserveGlobal,
	}
}

// turnTokens is the length of an exchange rendered with the model's chat template (the hot-window accounting of a turn record).
func (e *Endless) turnTokens(u, a string) int {
	rt, err := e.MR.Tokenizer.Encode(templates.FormatChat(e.tmpl, []templates.ChatMessage{{Role: "user", Content: u}, {Role: "assistant", Content: a}}), false, true)
	if err != nil {
		return 0
	}
	return len(rt)
}

// session is the write handle of the active user's stream.
func (e *Endless) session() *filler.Session { return e.fill.Session(e.uctx, e.upm, e.stm) }

// reader is the read side with the current settings (the exported knobs of Endless may change between turns).
func (e *Endless) reader() *caller.Caller {
	return &caller.Caller{Tok: plainTok{e.MR}, Cfg: caller.Config{AdmitK: e.Cfg.AdmitK, RecallWindow: e.Cfg.RecallWindow, RecallText: e.RecallText,
		RecallSummaries: e.RecallSummaries, Orientation: e.Orientation, Hops: e.Hops, Struct: e.Struct}}
}

// view is what the active request sees (the state of the active user).
func (e *Endless) view() caller.View {
	return caller.View{Mem: e.mem, Ctx: e.uctx, User: e.user, UserMem: e.upm, Stream: e.stm, Acting: e.acting, Struct: e.Struct}
}

// WriteStats are the counters of the write side (blocks appended to the streams, blocks of ingested global documents, append time).
func (e *Endless) WriteStats() filler.Stats { return e.fill.Stats() }
