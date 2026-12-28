package brain

import (
	"context"
	"os"
	"time"

	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// ---- generation ----

// ChatOptions are the per-turn settings.
type ChatOptions struct {
	MaxTokens int                  // generated tokens (default 256)
	Sampling  *text.SamplingConfig // default greedy
	OnToken   func(piece string)   // streamed text
	NoAdmit   bool                 // skip the retrieval (the turn sees only the hot turns)
	Ephemeral bool                 // the turn leaves no trace: nothing is appended to the stream (evaluation, what-if questions)
	// Groups names the group principals the turn acts as; nil keeps the current acting set of the active user.
	Groups []string
	// ShareTo lists group principals the exchange is also written to as units (the user needs the writer role there).
	ShareTo []string
	// System is the system line of this turn ("": Endless.Instruction).
	System string
	// Speculative and DraftTokens are the decode strategy of this turn and its draft window (nil: Endless.Speculative and Endless.DraftTokens).
	// "brain" drafts only once EnableDrafting ran.
	Speculative []string
	DraftTokens int
}

// ChatResult is the outcome of a turn.
type ChatResult struct {
	Answer      string
	NewTokens   int // tokens of this turn's message (the only text prefilled; independent of the history length)
	Probed      bool
	Admitted    int
	TTFT, Total time.Duration
	Probe       time.Duration
	Prefilled   int // prompt tokens actually prefilled (the rest came from the prefix cache)
	Cached      int // prompt tokens taken from the prefix cache
	Prompt      int // prompt tokens in total
	// Stats are the engine statistics of the turn's generation (Endless.LastStats of this turn).
	Stats llm.BatchedStats
}

var greedyCfg = text.SamplingConfig{Temperature: 0, TopP: 1}

// Chat runs one turn of the user's endless conversation.
func (e *Endless) Chat(ctx context.Context, user, message string, o ChatOptions) (ChatResult, error) {
	return e.chatText(ctx, user, message, o)
}

// ChatTokens is Chat for an already tokenized turn.
func (e *Endless) ChatTokens(ctx context.Context, user string, toks []int32, o ChatOptions) (ChatResult, error) {
	s, err := e.MR.Tokenizer.Decode(toks)
	if err != nil {
		return ChatResult{}, err
	}
	return e.chatText(ctx, user, s, o)
}

// ---- global corpus ----

// IngestGlobal stores documents in the global scope (versioned, exact replace): tokens only, the model is not involved (so ingest runs at
// tokenizer speed).
func (e *Endless) IngestGlobal(ctx context.Context, docs []models.Document) (models.IngestStats, error) {
	e.turnMu.Lock()
	defer e.turnMu.Unlock()
	return e.fill.IngestGlobal(ctx, docs)
}

// ---- management ----

// DeleteConversation deletes the user's whole stream: blocks, indexes, token log (exact deletion).
func (e *Endless) DeleteConversation(user string) error {
	if e.user == user {
		e.mu.Lock()
		e.user, e.uctx, e.acting = "", nil, nil
		e.mu.Unlock()
		e.stm.Reset()
	}
	if _, err := e.mgr.DeleteUser(models.Principal{Roles: []string{models.RoleAdmin}}, user); err != nil {
		return err
	}
	return os.RemoveAll(e.userDirOf(user))
}

// Manager exposes the scope manager (stats, retrieval experiments).
func (e *Endless) Manager() *store.Manager { return e.mgr }

// Close suspends the active user and closes the stores.
func (e *Endless) Close() error {
	err := e.closeMemHead(e.Suspend())
	if cerr := e.mgr.Close(); err == nil {
		err = cerr
	}
	return err
}
