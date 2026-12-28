package brain

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"github.com/siherrmann/modelrunner/core/modalities/llm"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
	"github.com/siherrmann/modelrunner/core/templates"
)

// memory_endless_text.go: the memory reader (the only reader since W1 of memory V2; it runs on every model). The per-user stream and the
// global scope on SSD, the BM25 lexicon, the emergent structure index, summaries, excerpt windows, persistence, exact deletion and export
// are the Brain (memory_endless*.go). The model sees the recent turns of the user's one conversation through its NORMAL context
// (hot turns, rendered with the model's chat template, prefix-cache reuse so only the new turns are prefilled), and everything older
// as retrieved TEXT excerpts in front of the question. History is never prefilled again; blocks are stored with their token ids only
//.
//

// ReaderText is the name of the (only) reader. Memory directories of an older format (store/1, including those the removed KV reader wrote) are refused
// on open by the FORMAT check of the store (*models.FormatError).
const ReaderText = "text"

func tokenizerFingerprint(mr *llm.ModelRunner) (string, error) {
	ids, err := mr.Tokenizer.Encode("The quick brown fox jumps over 13 lazy dogs. Überall — 日本語, x=y_z;\n\tend", false, false)
	if err != nil {
		return "", err
	}
	h := sha256.New()
	for _, id := range ids {
		var b [4]byte
		binary.LittleEndian.PutUint32(b[:], uint32(id))
		h.Write(b[:])
	}
	return fmt.Sprintf("%x", h.Sum(nil)[:12]), nil
}

// OpenEndlessText builds the memory with the text reader on any loaded model.
func OpenEndlessText(mr *llm.ModelRunner, cfg EndlessConfig) (*Endless, error) {
	cfg = cfg.withDefaults()
	if mr == nil || mr.Extractor == nil || mr.Tokenizer == nil {
		return nil, fmt.Errorf("endless memory: no model runner")
	}
	tfp, err := tokenizerFingerprint(mr)
	if err != nil {
		return nil, err
	}
	mgr, err := store.OpenManager(cfg.Dir, store.Config{Tokenizer: tfp, Quota: cfg.Quota})
	if err != nil {
		return nil, err
	}
	tmpl := templates.DetectTemplate(mr.Extractor.GetModelConfig().Architecture, mr.Tokenizer)
	e := &Endless{MR: mr, Cfg: cfg, mgr: mgr, mem: store.NewMemories(mgr, cfg.Dir, nil), stm: &store.Stream{}, tmpl: tmpl}
	e.exch.Mgr = mgr
	e.mem.Text = e.structText
	e.fill = e.newFiller()
	e.Struct = cfg.Struct
	e.RecallText, e.RecallSummaries, e.Orientation = cfg.RecallText, cfg.RecallSummaries, cfg.Orientation
	e.NoThink = cfg.NoThink
	if err := e.initRollback(); err != nil { // finishes a rollback that a crash interrupted
		_ = mgr.Close()
		return nil, err
	}
	if cfg.Struct {
		if err := e.ensureStruct(); err != nil {
			_ = mgr.Close()
			return nil, err
		}
	}
	return e, nil
}

// Backend names the reader of the open memory.
func (e *Endless) Backend() string { return ReaderText }

// streamLog is the token log of the active user's stream.
func (e *Endless) streamLog() []int32 { return e.stm.Log }

// StreamTokens is the length of the active user's stream in tokens.
func (e *Endless) StreamTokens() int { return len(e.stm.Log) }

// StoredBlocks is the number of blocks of the active user's stream in the store.
func (e *Endless) StoredBlocks() int { return e.stm.Blocks() }

func (e *Endless) plainEnc(s string) ([]int32, error) { return plainTok{e.MR}.Encode(s) }

// ---- activation, persistence ----

func (e *Endless) activateText(user string) error { return e.activateTextAs(user, nil, false) }

// activateTextAs activates user acting as the given group principals (explicit: the call names the acting set; otherwise the
// current set is kept for the same user and empty for a new one).
func (e *Endless) activateTextAs(user string, groups []string, explicit bool) error {
	if user == "" {
		return fmt.Errorf("activate: no user: %w", models.ErrDenied)
	}
	e.mu.Lock()
	cur := e.user
	e.mu.Unlock()
	groups = normGroups(groups)
	if cur == user && e.uctx != nil {
		if !explicit || sameStrings(groups, e.acting) {
			return nil
		}
		ctx, err := e.mgr.Context(models.Principal{User: user, Roles: e.Cfg.Roles, Acting: groups})
		if err != nil {
			return err
		}
		e.mu.Lock()
		e.uctx, e.acting = ctx, groups
		e.mu.Unlock()
		return e.setupGroupSides()
	}
	if cur != "" {
		if err := e.suspendText(); err != nil {
			return err
		}
	}
	ctx, err := e.mgr.Context(models.Principal{User: user, Roles: e.Cfg.Roles, Acting: groups})
	if err != nil {
		return err
	}
	pm := e.mem.Person(user)
	if err := pm.Stream.Load(ctx.UserScope()); err != nil {
		return err
	}
	e.mu.Lock()
	e.user, e.uctx, e.upm, e.stm = user, ctx, pm, pm.Stream
	e.acting = groups
	e.mu.Unlock()
	upm, err := e.mem.AttachPerson(user, ctx.UserScope(), e.Struct)
	if err != nil {
		return err
	}
	e.upm = upm
	if err := e.setupGroupSides(); err != nil {
		return err
	}
	return e.session().Seal() // crash recovery: complete blocks of the log that are not in the store yet
}

func (e *Endless) suspendText() error {
	if e.user == "" {
		return nil
	}
	if err := e.stm.Persist(); err != nil {
		return err
	}
	e.mu.Lock()
	e.user, e.uctx, e.acting = "", nil, nil
	e.mu.Unlock()
	e.stm.Reset()
	return nil
}

// AppendTurns imports whole exchanges (history import, evaluation); the newest stay in the hot context.
func (e *Endless) AppendTurns(user string, turns [][2]string) error {
	e.turnMu.Lock()
	defer e.turnMu.Unlock()
	if err := e.Activate(user); err != nil {
		return err
	}
	for _, t := range turns {
		if err := e.session().AppendTurn(t[0], t[1]); err != nil {
			return err
		}
	}
	return nil
}
