package brain

import (
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/memory/headstore"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// memhead.go: the READ side of the memory head (flag --mem-head-store DIR). The head (gpuer/memhead.TwoScale, backend.MemoryHead, docs/memory-head-contract.md) corrects the
// next-token distribution of the frozen model from stored PLACES on the device, between the LM head and the sampler: no training, no text in the prompt. The brain never writes
// it: places are written, replaced and taken back by ONE path, `miner index` (miner/kb/headidx -> headstore.Sync, keyed by atom content hash); the text stores are fed by
// SyncAtoms only. DIR is the `memhead/` directory of a knowledge workspace.
//
// OpenMemHead opens the head store in dir for the model of mr and makes every decode call of mr read it (`runner text --mem-head-store`); the returned func frees it.
func OpenMemHead(mr *llm.ModelRunner, dir string) (func() error, error) {
	s, err := headstore.Open(mr, headstore.Options{Dir: dir})
	if err != nil {
		return nil, err
	}
	mr.MemHead = s.Head()
	return func() error { mr.MemHead = nil; return s.Close() }, nil
}

// memHeadState is the opened store.
type memHeadState struct{ s *headstore.Store }

// attachMemHead opens the head store in dir for the runner's model; "" attaches nothing.
func (e *Endless) attachMemHead(dir string) error {
	if dir == "" {
		return nil
	}
	s, err := headstore.Open(e.MR, headstore.Options{Dir: dir})
	if err != nil {
		return err
	}
	e.head = &memHeadState{s: s}
	return nil
}

// closeMemHead frees the head; err is the error so far.
func (e *Endless) closeMemHead(err error) error {
	if e.head == nil {
		return err
	}
	if cerr := e.head.s.Close(); err == nil {
		err = cerr
	}
	e.head = nil
	return err
}

// MemHead returns the attached head (nil: off, or a store without live places).
func (e *Endless) MemHead() backend.MemoryHead {
	if e.head == nil {
		return nil
	}
	return e.head.s.Head()
}
