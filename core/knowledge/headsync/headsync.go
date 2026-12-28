// Package headsync fills the memory head of a decoding model from atoms given as plain values: the places of the head are the model's states at the atoms, and the ONLY way
// places enter or leave is Sync(want): the caller hands over the complete set of atoms that should be live (content hash + text), the difference to what the store holds is
// computed by modelrunner/memory/headstore (the one writer: new atoms are written, live ones are not touched, vanished ones are taken back exactly -- Retract -- and returning
// ones are restored) and nothing else writes the head.
//
// This package adds what the application needs around the store: the device-free state and difference (ReadState, Pending), the model-signature check, the "nothing to do ->
// the model is never loaded" and "nothing wanted any more -> the store is deleted without a model" shortcuts, and the one-shot SyncHead. It knows no document, catalog or
// miner type; where the atoms come from is the caller's business. It carries over the reconciliation of the former miner package headidx (Run) so that a caller gets the same
// behaviour.
package headsync

import (
	"context"
	"errors"
	"fmt"
	"os"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/knowledge"
	"github.com/siherrmann/modelrunner/core/memory/headstore"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// ErrModelChanged is returned (wrapped) when the store was written for another model and Options.Reset is not set.
var ErrModelChanged = errors.New("headsync: the head was written for another model (open with Reset to rebuild it)")

// Signature identifies a model file (what State.ModelSig is compared with).
func Signature(model string) (string, error) { return headstore.SigOfFile(model) }

// ReadState reads the store in dir without touching the device; (nil, nil) when there is none.
func ReadState(dir string) (*State, error) {
	t, err := headstore.ReadTable(dir)
	if err != nil || t == nil {
		return nil, err
	}
	return stateOf(t), nil
}

func stateOf(t *headstore.Table) *State {
	s := &State{ModelSig: t.ModelSig, Live: map[string]bool{}, Dead: map[string]bool{}}
	for h, e := range t.Atoms {
		if e.Live {
			s.Live[h] = true
			s.Places += e.Places
		} else {
			s.Dead[h] = true
		}
	}
	return s
}

// Diff compares a state (nil: none) with the wanted atom hashes.
func Diff(s *State, want map[string]bool) Delta {
	t := &headstore.Table{Atoms: map[string]*headstore.Entry{}}
	if s != nil {
		for h := range s.Live {
			t.Atoms[h] = &headstore.Entry{Live: true}
		}
		for h := range s.Dead {
			t.Atoms[h] = &headstore.Entry{}
		}
	}
	d := headstore.Diff(t, want)
	return Delta{Add: d.Add, Restore: d.Restore, Remove: d.Remove}
}

// Pending reports what a SyncHead for the atoms with these hashes would do, without a device.
func Pending(dir string, hashes []string) (Delta, *State, error) {
	st, err := ReadState(dir)
	if err != nil {
		return Delta{}, nil, err
	}
	return Diff(st, hashSet(hashes)), st, nil
}

func hashSet(hs []string) map[string]bool {
	m := make(map[string]bool, len(hs))
	for _, h := range hs {
		m[h] = true
	}
	return m
}

// Head is an open head store on a loaded model.
type Head struct {
	st  *headstore.Store
	mr  *llm.ModelRunner
	own bool // the runner was opened here (Close closes it)
}

// Open loads the model and opens the store in o.Dir for writing. A store written for another model is an error wrapping ErrModelChanged unless o.Reset.
func Open(ctx context.Context, o Options) (*Head, error) {
	if o.Model == "" || o.Dir == "" {
		return nil, fmt.Errorf("headsync: Options.Model and Options.Dir are required")
	}
	sig, err := Signature(o.Model)
	if err != nil {
		return nil, err
	}
	return openWith(o, sig)
}

func openWith(o Options, sig string) (*Head, error) {
	mr, own := o.Runner, false
	if mr == nil {
		kv := o.KVBudgetBytes
		if kv <= 0 {
			kv = 2 << 30
		}
		var err error
		if mr, err = knowledge.OpenRunner(o.Model, o.Platform, kv); err != nil {
			return nil, err
		}
		own = true
	}
	st, err := headstore.Open(mr, headstore.Options{Dir: o.Dir, ModelSig: sig, Reset: o.Reset, BatchAtoms: o.BatchAtoms, MaxPlaces: o.MaxPlaces})
	if err != nil {
		if own {
			_ = mr.Close()
		}
		if errors.Is(err, headstore.ErrModelChanged) {
			return nil, errors.Join(ErrModelChanged, err)
		}
		return nil, err
	}
	return &Head{st: st, mr: mr, own: own}, nil
}

// State is the table after the calls so far.
func (h *Head) State() *State { return stateOf(h.st.Table()) }

// MemHead is the head to hand to a decoding run that should read it (nil when the store holds no live place: the model alone). It is valid until Close.
func (h *Head) MemHead() backend.MemoryHead { return h.st.Head() }

// Sync makes exactly the atoms of want live: new ones are written, returning ones restored, the ones missing from want retracted. An atom that has to be written needs its Text.
func (h *Head) Sync(ctx context.Context, want []Atom) (Result, error) {
	live := make(map[string]bool, len(want))
	for _, a := range want {
		live[a.Hash] = true
	}
	need := hashSet(Diff(h.State(), live).Add)
	atoms := make([]headstore.Atom, len(want))
	for i, a := range want {
		if need[a.Hash] && a.Text == "" {
			return Result{}, fmt.Errorf("headsync: atom %s is new to the head but has no text", a.Hash)
		}
		atoms[i] = headstore.Atom{Hash: a.Hash, Text: a.Text}
	}
	r, err := h.st.Sync(ctx, atoms)
	res := Result{Added: r.Added, Restored: r.Restored, Removed: r.Removed, Kept: r.Kept, Places: r.Places, Skipped: r.Skipped, LeftOut: r.LeftOut, Compacted: r.Compacted}
	res.LiveAtoms, res.LivePlaces = h.State().Counts()
	return res, err
}

// Close frees the head first, then the model runner it was opened on.
func (h *Head) Close() error {
	err := h.st.Close()
	if h.own {
		if cerr := h.mr.Close(); err == nil {
			err = cerr
		}
	}
	return err
}

// SyncHead is the one-shot form: it makes the head in o.Dir hold exactly atoms.
//
//   - nothing to change (every wanted atom live, nothing live that is not wanted) and no Reset: nothing is loaded, Result.Current is set;
//   - nothing wanted any more: the store directory is deleted without loading the model (exact: the places leave with it);
//   - otherwise the model is loaded and Head.Sync runs. A store of another model is an error wrapping ErrModelChanged unless o.Reset.
func SyncHead(ctx context.Context, o Options, atoms []Atom) (Result, error) {
	if o.Dir == "" {
		return Result{}, fmt.Errorf("headsync: Options.Dir is required")
	}
	want := map[string]bool{}
	for _, a := range atoms {
		want[a.Hash] = true
	}
	state, err := ReadState(o.Dir)
	if err != nil {
		return Result{}, err
	}
	sig := ""
	if o.Model != "" {
		if sig, err = Signature(o.Model); err != nil {
			return Result{}, err
		}
	}
	if state != nil && sig != "" && state.ModelSig != sig && !o.Reset {
		return Result{}, fmt.Errorf("%w: %s holds places of %q, the model is %q", ErrModelChanged, o.Dir, state.ModelSig, sig)
	}
	delta := Diff(state, want)
	if o.Reset && state != nil {
		delta = Diff(nil, want)
	}
	if delta.Empty() && !o.Reset {
		a, p := state.Counts()
		return Result{Current: true, Kept: a, LiveAtoms: a, LivePlaces: p}, nil
	}
	if len(want) == 0 && state != nil {
		if err := os.RemoveAll(o.Dir); err != nil {
			return Result{}, err
		}
		return Result{Removed: len(delta.Remove)}, nil
	}
	if o.Model == "" {
		return Result{}, fmt.Errorf("headsync: the head has to change (+%d new, +%d returning, -%d gone atoms): Options.Model (the decoding model) is required", len(delta.Add), len(delta.Restore), len(delta.Remove))
	}
	h, err := openWith(o, sig)
	if err != nil {
		return Result{}, err
	}
	defer h.Close()
	return h.Sync(ctx, atoms)
}
