package filler

import (
	"errors"
	"fmt"
	"time"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// Session is the write handle of the ACTIVE user's endless stream: the request context (ACL door), the user's Memory (structure index, side files)
// and the Stream (token log, turn records, block refs). memory/brain builds one per write phase from the active user.
type Session struct {
	F      *Filler
	Ctx    *store.Context
	Mem    *store.Memory
	Stream *store.Stream
}

// Session binds the filler to an active user.
func (f *Filler) Session(ctx *store.Context, mem *store.Memory, stm *store.Stream) *Session {
	return &Session{F: f, Ctx: ctx, Mem: mem, Stream: stm}
}

// AppendTurn adds one exchange to the user's stream: turn record, token log, draft-index feed, persistence, and every complete 128-token block into
// the store (and the structure index).
func (s *Session) AppendTurn(u, a string) error {
	f := s.F
	toks, err := f.Enc.Encode(ExchangeText(u, a))
	if err != nil {
		return err
	}
	n := 0
	if f.TurnTokens != nil {
		n = f.TurnTokens(u, a)
	}
	rec := store.Turn{U: u, A: a, Off: len(s.Stream.Log), N: n}
	if err := s.Stream.AppendTurn(rec); err != nil {
		return err
	}
	s.Stream.Log = append(s.Stream.Log, toks...)
	if f.Observe != nil {
		f.Observe(toks)
	}
	return s.finish()
}

// AppendRaw imports already tokenized history into the stream (no model involved).
func (s *Session) AppendRaw(toks []int32) error {
	if len(toks) == 0 {
		return nil
	}
	if s.F.Observe != nil {
		s.F.Observe(toks)
	}
	s.Stream.Log = append(s.Stream.Log, toks...)
	return s.finish()
}

// finish persists the stream, stores the complete blocks and marks the end of the write.
func (s *Session) finish() error {
	if err := s.Stream.Persist(); err != nil {
		return err
	}
	if err := s.Seal(); err != nil {
		return err
	}
	return s.mark()
}

// Seal stores every complete 128-token block of the stream log that is not stored yet (also the crash recovery at activation).
func (s *Session) Seal() error {
	for {
		ord := s.Stream.Blocks()
		if (ord+1)*models.StreamBlockTokens > len(s.Stream.Log) {
			return nil
		}
		if err := s.target(ord, TextBlock(s.Stream.Log[ord*models.StreamBlockTokens:(ord+1)*models.StreamBlockTokens])); err != nil {
			return err
		}
	}
}

// target stores a sealed block of the active user's stream.
func (s *Session) target(ordinal int, blk *models.Block) error {
	f := s.F
	t0 := time.Now()
	refs, err := s.Ctx.AppendStream([]*models.Block{blk})
	if err != nil {
		return err
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	ok, aerr := s.Stream.AddRef(ordinal, refs[0])
	if !ok {
		return aerr
	}
	if s.Mem.HasIndex() {
		w := s.Mem.AcquireWriter()
		b := w.Begin(s.Ctx.Member())
		b.Block(refs[0], f.text(blk.Tokens))
		_, err = b.Commit()
		w.Close()
	}
	f.addAppended(time.Since(t0))
	return errors.Join(aerr, err)
}

// mark records the end of a write in the provenance log of the personal scope: every turn gets its own write epoch and the stream position after it,
// so a rollback to that epoch cuts the stream exactly there.
func (s *Session) mark() error {
	if s.Ctx != nil && s.Ctx.UserScope() != nil && s.Mem != nil {
		w := s.Mem.AcquireWriter()
		b := w.Begin(s.Ctx.Member())
		b.Mark(uint64(len(s.Stream.Log)))
		_, err := b.Commit()
		w.Close()
		return err
	}
	return nil
}

// Share writes one exchange as units into the target principal (a group the active user has the writer role in), attributed to the active user. The
// structure side of the target is updated when withIndex is set.
func (s *Session) Share(target, u, a string, withIndex bool) error {
	f := s.F
	if s.Ctx == nil {
		return fmt.Errorf("endless memory: Share needs an active user")
	}
	pid := store.NormPrincipal(target)
	blocks, err := f.ExchangeBlocks(u, a)
	if err != nil {
		return err
	}
	refs, err := s.Ctx.AppendStreamTo(pid, blocks)
	if err != nil {
		return err
	}
	if g, err := f.Mem.Group(s.Ctx, pid); err == nil && withIndex {
		w := g.AcquireWriter()
		b := w.Begin(s.Ctx.Member())
		for i, r := range refs {
			b.Block(r, f.text(blocks[i].Tokens))
		}
		_, err := b.Commit()
		w.Close()
		return err
	}
	return nil
}
