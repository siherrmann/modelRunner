// Package headstore is the persistent store behind the memory head (gpuer/memhead.TwoScale) of the knowledge workspace: the places of the head are the model's states at the
// atoms of the miner's graph, and the ONLY way places enter or leave is Sync(want): the caller (miner/kb/headidx) hands over the complete set of atoms that should be live
// (content hash + text), the store computes the difference to what it holds and writes the new atoms, takes the vanished ones back (Retract) and brings returning ones back
// (Restore). Nothing else writes the head: there is no ingest path, no per-document id, no corpus file loader here.
//
// An atom is identified by its content hash (the one the miner gave it: equal texts share one hash), so re-indexing is idempotent (an atom that is live is not touched, not
// even run through the model) and deleting exact (the table atom hash -> tag is persisted next to the head; Retract takes back everything written under that tag, the monoid
// structure of the head makes this exact up to float rounding). One atom is one tag and one fresh context (BOS first): its places are the head inputs at every position of
// the text with the following token as value.
//
// Files in the directory: head.bin (memhead.TwoScale.Marshal(Live): only live places are ever written, so the keys of a deleted atom do not stay on disk), atoms.json (the table
// plus the model signature and the size of head.bin it belongs to), params.json (optional memhead.Params).
//
// headstore is an app part like brain: it wires the head to the model runner (modalities/llm); the head itself and its kernels live in gpuer/memhead.
package headstore

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"hash/fnv"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/memhead"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// Atom is one unit of text with the content hash that identifies it.
type Atom struct {
	Hash string
	Text string
}

// Entry is the head's bookkeeping of one atom.
type Entry struct {
	Tag    uint64 `json:"tag"`    // the tag its places were written under (0: the atom has no place: too short)
	Places int    `json:"places"` // number of places written
	Live   bool   `json:"live"`
}

// Table is atoms.json: which atom is in the head, under which tag, for which model.
type Table struct {
	Version   int               `json:"version"`
	ModelSig  string            `json:"model"`
	Dim       int               `json:"dim"`
	Vocab     int               `json:"vocab"`
	HeadBytes int64             `json:"head_bytes"`
	Atoms     map[string]*Entry `json:"atoms"`
}

const tableVersion = 1

// MaxPlaces bounds the head: the keys live on the device ((Dim+2)*4 bytes per place: 10 KB per place for Gemma-4-E4B), so 400k places are 4 GB (baseline/W13-report.md).
var MaxPlaces = 400000

// ErrModelChanged is returned by Open when the directory was written for another model: places are states of one model and mean nothing for another.
var ErrModelChanged = errors.New("headstore: the head was written for another model (open with Reset to rebuild it from the graph)")

// ReadTable reads atoms.json of dir without touching the device; (nil, nil) when there is none.
func ReadTable(dir string) (*Table, error) {
	b, err := os.ReadFile(filepath.Join(dir, "atoms.json")) // #nosec G304 -- a file of the memory directory the caller opened
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var t Table
	if err := json.Unmarshal(b, &t); err != nil {
		return nil, fmt.Errorf("headstore: %s: %w", filepath.Join(dir, "atoms.json"), err)
	}
	if t.Version != tableVersion {
		return nil, fmt.Errorf("headstore: %s has version %d, want %d (delete the directory; the next index run rebuilds it from the graph)", dir, t.Version, tableVersion)
	}
	if t.Atoms == nil {
		t.Atoms = map[string]*Entry{}
	}
	return &t, nil
}

// Delta is what Sync would do for a wanted set.
type Delta struct {
	Add, Restore, Remove []string // atom hashes
}

// Empty reports whether nothing changes.
func (d Delta) Empty() bool { return len(d.Add)+len(d.Restore)+len(d.Remove) == 0 }

// Diff compares a table with the wanted atom hashes (no device needed: the miner asks it first and loads the model only when the delta is not empty).
func Diff(t *Table, want map[string]bool) Delta {
	var d Delta
	for h := range want {
		e := t.entry(h)
		switch {
		case e == nil:
			d.Add = append(d.Add, h)
		case !e.Live:
			d.Restore = append(d.Restore, h)
		}
	}
	if t != nil {
		for h, e := range t.Atoms {
			if e.Live && !want[h] {
				d.Remove = append(d.Remove, h)
			}
		}
	}
	sort.Strings(d.Add)
	sort.Strings(d.Restore)
	sort.Strings(d.Remove)
	return d
}

func (t *Table) entry(h string) *Entry {
	if t == nil {
		return nil
	}
	return t.Atoms[h]
}

// needsHead reports whether a live atom has places (so that there is a head to use and head.bin must exist).
func (t *Table) needsHead() bool {
	for _, e := range t.Atoms {
		if e.Live && e.Tag != 0 {
			return true
		}
	}
	return false
}

// Live counts the live atoms and places of the table.
func (t *Table) Live() (atoms, places int) {
	if t == nil {
		return
	}
	for _, e := range t.Atoms {
		if e.Live {
			atoms++
			places += e.Places
		}
	}
	return
}

// Options of Open.
type Options struct {
	Dir      string
	ModelSig string
	// Reset drops the directory first (a head of another model, or a rebuild).
	Reset bool
	// MaxPlaces overrides the package default (> 0).
	MaxPlaces int
	// BatchAtoms is the number of atoms run through the model in one call (default 32).
	BatchAtoms int
	// MaxAtomTokens cuts an atom's text (default 1024).
	MaxAtomTokens int
}

// Store is an open head with its table.
type Store struct {
	mr    *llm.ModelRunner
	o     Options
	drv   backend.GPUDriver
	ctx   backend.DriverContext
	h     *memhead.TwoScale
	t     *Table
	dirty bool
	full  bool
}

// SigOfFile identifies a model file: its base name and size.
func SigOfFile(path string) (string, error) {
	fi, err := os.Stat(path)
	if err != nil {
		return "", err
	}
	return fmt.Sprintf("%s|%d", filepath.Base(path), fi.Size()), nil
}

// newHead creates an empty head; explicit reports whether params.json names its parameters, which then override the ones stored in head.bin.
func newHead(mr *llm.ModelRunner, maxPlaces int, dir string) (h *memhead.TwoScale, ctx backend.DriverContext, explicit bool, err error) {
	hi := mr.HeadInfo()
	if hi.Dim <= 0 || hi.Vocab <= 0 {
		return nil, backend.DriverContext{}, false, fmt.Errorf("headstore: the model reports no LM-head geometry")
	}
	g := mr.Gpuer
	if g == nil || g.Driver == nil {
		return nil, backend.DriverContext{}, false, fmt.Errorf("headstore: the model has no device")
	}
	st, err := g.Driver.CreateStream()
	if err != nil {
		return nil, backend.DriverContext{}, false, err
	}
	ctx = backend.DriverContext{Driver: g.Driver, Stream: st}
	cfg := memhead.Config{Dim: hi.Dim, Vocab: hi.Vocab, Seed: 1, Softcap: hi.Softcap, Params: memhead.DefaultParams(), MaxPlaces: maxPlaces}
	if b, err := os.ReadFile(filepath.Join(dir, "params.json")); err == nil { // #nosec G304 -- a file of the memory directory the caller opened
		if err := json.Unmarshal(b, &cfg.Params); err != nil {
			return nil, ctx, false, fmt.Errorf("headstore: %s: %w", filepath.Join(dir, "params.json"), err)
		}
		explicit = true
	}
	h, err = memhead.New(g.Driver, g.Engine, cfg)
	return h, ctx, explicit, err
}

// Open opens the store of dir for the model of mr: it loads head.bin when there is one (its model signature must be o.ModelSig), else the store is empty.
func Open(mr *llm.ModelRunner, o Options) (*Store, error) {
	if o.Dir == "" {
		return nil, fmt.Errorf("headstore: no directory")
	}
	if o.MaxPlaces <= 0 {
		o.MaxPlaces = MaxPlaces
	}
	if o.BatchAtoms <= 0 {
		o.BatchAtoms = 32
	}
	if o.MaxAtomTokens <= 0 {
		o.MaxAtomTokens = 1024
	}
	if o.Reset {
		for _, f := range []string{"head.bin", "atoms.json"} {
			if err := os.Remove(filepath.Join(o.Dir, f)); err != nil && !errors.Is(err, os.ErrNotExist) {
				return nil, err
			}
		}
	}
	t, err := ReadTable(o.Dir)
	if err != nil {
		return nil, err
	}
	if t != nil && o.ModelSig != "" && t.ModelSig != o.ModelSig { // a reader that gives no signature (the runtime) is checked by dimension and vocabulary only
		return nil, fmt.Errorf("%w: %s holds %q, this is %q", ErrModelChanged, o.Dir, t.ModelSig, o.ModelSig)
	}
	h, ctx, explicit, err := newHead(mr, o.MaxPlaces, o.Dir)
	if err != nil {
		return nil, err
	}
	hi := mr.HeadInfo()
	s := &Store{mr: mr, o: o, drv: mr.Gpuer.Driver, ctx: ctx, h: h, t: t}
	if t == nil {
		s.t = &Table{Version: tableVersion, ModelSig: o.ModelSig, Dim: hi.Dim, Vocab: hi.Vocab, Atoms: map[string]*Entry{}}
		return s, nil
	}
	if t.Dim != hi.Dim || t.Vocab != hi.Vocab {
		_ = h.Close()
		return nil, fmt.Errorf("%w: dimension %d/%d vs %d/%d", ErrModelChanged, t.Dim, t.Vocab, hi.Dim, hi.Vocab)
	}
	f, err := os.Open(filepath.Join(o.Dir, "head.bin"))
	if err != nil {
		_ = h.Close()
		if !t.needsHead() { // a table without a head file and without a live place is an empty store
			return s, nil
		}
		return nil, fmt.Errorf("headstore: %s: the table lists live atoms but head.bin is missing (open with Reset to rebuild from the graph): %w", o.Dir, err)
	}
	defer f.Close()
	if fi, _ := f.Stat(); fi != nil && fi.Size() != t.HeadBytes {
		_ = h.Close()
		return nil, fmt.Errorf("headstore: %s: head.bin (%d bytes) does not belong to atoms.json (%d bytes): interrupted write; open with Reset to rebuild from the graph", o.Dir, fi.Size(), t.HeadBytes)
	}
	p := h.GetParams()
	if err := h.Unmarshal(ctx, f); err != nil {
		_ = h.Close()
		return nil, fmt.Errorf("headstore: load %s: %w (open with Reset to rebuild it from the graph)", o.Dir, err)
	}
	if explicit { // params.json is the operator's word; the numbers saved in head.bin are only what the head was built with
		h.SetParams(p)
	}
	return s, nil
}

// Head returns the head to hand to llm.BatchedExtras.MemHead (nil when the store holds no live place: a model without places is exactly the model).
func (s *Store) Head() backend.MemoryHead {
	if !s.t.needsHead() {
		return nil
	}
	return s.h
}

// Table returns the bookkeeping (read only).
func (s *Store) Table() *Table { return s.t }

// Params returns the head's parameters.
func (s *Store) Params() memhead.Params { return s.h.GetParams() }

// Len reports live places and device bytes.
func (s *Store) Len() (places, bytes int64) { return s.h.Len() }

// Close saves nothing (Sync saves) and frees the head.
func (s *Store) Close() error { return s.h.Close() }

// Stats is what one Sync did.
type Stats struct {
	Wanted, Added, Restored, Removed, Kept int
	Skipped                                int // atoms without a place (shorter than two tokens)
	Places                                 int // places written
	LeftOut                                int // atoms that did not fit (MaxPlaces)
	Compacted                              bool
	Dur                                    time.Duration
}

func tagOf(hash string) uint64 {
	h := fnv.New64a()
	fmt.Fprintf(h, "headstore\x00%s", hash)
	return h.Sum64() | 1<<63
}

// Sync makes the live set of the head exactly want (atoms by content hash). Atoms already live are not touched; the others are written, restored or retracted. The result
// is saved (only live places reach the disk) before it returns.
func (s *Store) Sync(ctx context.Context, want []Atom) (Stats, error) {
	t0 := time.Now()
	var st Stats
	if s.t.ModelSig == "" {
		return st, fmt.Errorf("headstore: Sync needs the model signature (Options.ModelSig)")
	}
	wantSet := make(map[string]bool, len(want))
	byHash := make(map[string]Atom, len(want))
	for _, a := range want {
		wantSet[a.Hash] = true
		byHash[a.Hash] = a
	}
	st.Wanted = len(wantSet)
	d := Diff(s.t, wantSet)
	st.Kept = len(wantSet) - len(d.Add) - len(d.Restore)
	for _, h := range d.Remove { // retract first: write can then free the room an addition needs
		e := s.t.Atoms[h]
		if e.Tag != 0 {
			if err := s.h.Retract(s.ctx, e.Tag); err != nil {
				return st, fmt.Errorf("headstore: retract %s: %w", h, err)
			}
		}
		e.Live = false
		s.dirty = true
		st.Removed++
	}
	for _, h := range d.Restore {
		e := s.t.Atoms[h]
		if e.Tag != 0 {
			if err := s.h.Restore(s.ctx, e.Tag); err != nil {
				return st, fmt.Errorf("headstore: restore %s: %w", h, err)
			}
		}
		e.Live = true
		s.dirty = true
		st.Restored++
	}
	adds := make([]Atom, 0, len(d.Add))
	for _, h := range d.Add {
		adds = append(adds, byHash[h])
	}
	if err := s.write(ctx, adds, &st); err != nil {
		return st, err
	}
	// a head that carries mostly dead places is rebuilt from its live ones
	if dp, _ := s.h.Dead(); dp > 0 {
		if n, _ := s.h.Len(); int64(dp)*4 > n || dp > 50000 {
			if err := s.compact(); err != nil {
				return st, err
			}
			st.Compacted = true
		}
	}
	if err := s.Save(); err != nil {
		return st, err
	}
	st.Dur = time.Since(t0)
	return st, nil
}

// compact drops the dead places from the device: save live-only, reload.
func (s *Store) compact() error {
	if err := s.Save(); err != nil {
		return err
	}
	_ = s.h.Close()
	h, ctx, _, err := newHead(s.mr, s.o.MaxPlaces, s.o.Dir)
	if err != nil {
		return err
	}
	s.h, s.ctx = h, ctx
	for hash, e := range s.t.Atoms { // the dead places are gone from the device: so are their entries
		if !e.Live {
			delete(s.t.Atoms, hash)
		}
	}
	f, err := os.Open(filepath.Join(s.o.Dir, "head.bin"))
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	defer f.Close()
	return s.h.Unmarshal(s.ctx, f)
}

// Save writes head.bin (live places only) and atoms.json (dead entries dropped) atomically enough: head.bin first, then the table that names its size.
func (s *Store) Save() error {
	if !s.dirty {
		return nil
	}
	if err := os.MkdirAll(s.o.Dir, 0o750); err != nil {
		return err
	}
	var buf bytes.Buffer
	if s.h.CentreFixed() { // a head that never wrote a place has nothing to save
		if err := s.h.MarshalLive(&buf); err != nil {
			return err
		}
	}
	tmp := filepath.Join(s.o.Dir, "head.bin.tmp")
	if buf.Len() > 0 {
		if err := os.WriteFile(tmp, buf.Bytes(), 0o600); err != nil {
			return err
		}
	}
	out := *s.t // only live atoms reach the disk, like only live places
	out.Atoms = make(map[string]*Entry, len(s.t.Atoms))
	for h, e := range s.t.Atoms {
		if e.Live {
			out.Atoms[h] = e
		}
	}
	out.HeadBytes = int64(buf.Len())
	s.t.HeadBytes = out.HeadBytes
	tb, err := json.Marshal(&out)
	if err != nil {
		return err
	}
	if buf.Len() > 0 {
		if err := os.Rename(tmp, filepath.Join(s.o.Dir, "head.bin")); err != nil {
			return err
		}
	} else if err := os.Remove(filepath.Join(s.o.Dir, "head.bin")); err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	if err := os.WriteFile(filepath.Join(s.o.Dir, "atoms.json.tmp"), tb, 0o600); err != nil {
		return err
	}
	if err := os.Rename(filepath.Join(s.o.Dir, "atoms.json.tmp"), filepath.Join(s.o.Dir, "atoms.json")); err != nil {
		return err
	}
	s.dirty = false
	return nil
}

// atomRun is one atom of a batch with its tokens.
type atomRun struct {
	a    Atom
	toks []int32
	off  int // first row of the atom in the batch buffer
	rows int // len(toks)-1
}

// write runs the atoms through the model in batches and writes their places.
func (s *Store) write(ctx context.Context, atoms []Atom, st *Stats) error {
	if len(atoms) == 0 {
		return nil
	}
	runs := make([]atomRun, 0, len(atoms))
	for _, a := range atoms {
		toks, err := s.mr.Tokenizer.Encode(a.Text, true, false)
		if err != nil {
			return err
		}
		if len(toks) > s.o.MaxAtomTokens {
			toks = toks[:s.o.MaxAtomTokens]
		}
		if len(toks) < 2 {
			s.t.Atoms[a.Hash] = &Entry{Live: true}
			s.dirty = true
			st.Skipped++
			continue
		}
		runs = append(runs, atomRun{a: a, toks: toks, rows: len(toks) - 1})
	}
	// similar lengths together: the batch pads to its longest sequence
	sort.SliceStable(runs, func(i, j int) bool { return len(runs[i].toks) < len(runs[j].toks) })
	need := 0
	for _, r := range runs {
		need += r.rows
	}
	// retracted places still take room on the device: drop them when the new ones do not fit beside them
	if dead, _ := s.h.Dead(); dead > 0 {
		if live, _ := s.h.Len(); int(live)+dead+need > s.o.MaxPlaces {
			if err := s.compact(); err != nil {
				return err
			}
			st.Compacted = true
		}
	}
	d, added := s.mr.HeadInfo().Dim, st.Added
	for lo := 0; lo < len(runs); lo += s.o.BatchAtoms {
		if err := ctx.Err(); err != nil {
			return err
		}
		batch := runs[lo:min(lo+s.o.BatchAtoms, len(runs))]
		total := 0
		for i := range batch {
			batch[i].off = total
			total += batch[i].rows
		}
		buf, err := s.drv.Alloc(int64(total) * int64(d) * 4)
		if err != nil {
			return err
		}
		err = s.writeBatch(ctx, batch, buf, total, d, st)
		_ = s.drv.Free(buf)
		if errors.Is(err, memhead.ErrFull) {
			s.full = true
			left := len(runs) - (st.Added - added) // the head may fill up inside a batch
			st.LeftOut += left
			fmt.Fprintf(os.Stderr, "memory head: full at %d places; %d atoms are left out\n", s.o.MaxPlaces, left)
			return nil
		}
		if err != nil {
			return err
		}
	}
	return nil
}

// prefill runs the atoms through the model and stores their head inputs in buf, each at its offset.
func (s *Store) prefill(ctx context.Context, batch []atomRun, buf backend.DevicePtr, d int) error {
	prompts := make([][]int32, len(batch))
	for i := range batch {
		prompts[i] = batch[i].toks
	}
	sink := &batchSink{g: s.drv, buf: buf, d: d, runs: batch, next: make([]int, len(batch))}
	s.mr.ClearPrefixCache()
	if _, err := s.mr.GenerateBatched(ctx, prompts, text.SamplingConfig{Temperature: 0}, 1, nil, nil, &llm.BatchedExtras{ImageTokenID: -1, PrefillSink: sink}); err != nil {
		return err
	}
	for i := range batch {
		if sink.next[i] != batch[i].rows {
			return fmt.Errorf("headstore: the prefill delivered %d of %d rows of atom %s", sink.next[i], batch[i].rows, batch[i].a.Hash)
		}
	}
	return nil
}

// minCentreRows is the number of rows memhead needs to fix the centring vector.
const minCentreRows = 32

// centreText fills up the sample of the centring vector when the first batch is too small; it is never stored in the head.
const centreText = "the head compares states of the model after their common part is taken away and this plain text only helps to find that common part " +
	"when the first notes are very short so that one small note alone does not decide what all later notes are compared with"

// fixCentre fixes the centring vector from the total rows of the first batch in buf.
func (s *Store) fixCentre(ctx context.Context, buf backend.DevicePtr, total, d int) error {
	if total >= minCentreRows {
		return s.h.FixCentre(s.ctx, buf, total)
	}
	toks, err := s.mr.Tokenizer.Encode(centreText, true, false)
	if err != nil {
		return err
	}
	fill := atomRun{a: Atom{Hash: "centre"}, toks: toks, off: total, rows: len(toks) - 1}
	sample, err := s.drv.Alloc(int64(total+fill.rows) * int64(d) * 4)
	if err != nil {
		return err
	}
	defer func() { _ = s.drv.Free(sample) }()
	if err := s.drv.MemcpyD2D(sample, 0, buf, 0, int64(total)*int64(d)*4); err != nil {
		return err
	}
	if err := s.prefill(ctx, []atomRun{fill}, sample, d); err != nil {
		return err
	}
	return s.h.FixCentre(s.ctx, sample, total+fill.rows)
}

// writeBatch runs one batch (total rows) through the model and writes each atom under its tag.
func (s *Store) writeBatch(ctx context.Context, batch []atomRun, buf backend.DevicePtr, total, d int, st *Stats) error {
	if err := s.prefill(ctx, batch, buf, d); err != nil {
		return err
	}
	if !s.h.CentreFixed() {
		if err := s.fixCentre(ctx, buf, total, d); err != nil {
			return fmt.Errorf("headstore: fix the centring vector from the first batch: %w", err)
		}
	}
	for i := range batch {
		r := &batch[i]
		tag := tagOf(r.a.Hash)
		if err := s.h.Write(s.ctx, backend.MemHeadBatch{Keys: buf.Offset(int64(r.off)*int64(d)*4, int64(r.rows)*int64(d)*4), N: r.rows, Tokens: r.toks[1:]}, tag, +1); err != nil {
			return err
		}
		s.t.Atoms[r.a.Hash] = &Entry{Tag: tag, Places: r.rows, Live: true}
		s.dirty = true
		st.Added++
		st.Places += r.rows
	}
	return nil
}

// batchSink gathers the head inputs of a batch of sequences into one device buffer.
type batchSink struct {
	g    backend.GPUDriver
	buf  backend.DevicePtr
	d    int
	runs []atomRun
	next []int
}

func (b *batchSink) Prefill(ctx backend.DriverContext, h backend.DevicePtr, rows, d int, seq []int, pos, tok []int32) error {
	for i := 0; i < rows; i++ {
		s := seq[i]
		if s < 0 || s >= len(b.runs) {
			return fmt.Errorf("headstore: the prefill reports sequence %d of %d", s, len(b.runs))
		}
		r := &b.runs[s]
		p := int(pos[i])
		if p != b.next[s] || p >= r.rows {
			continue // padding, or the last position (its head input predicts nothing we know)
		}
		if tok[i] != r.toks[p] { // the sequence order of the call must be the order of the prompts
			return fmt.Errorf("headstore: the prefill row of sequence %d position %d holds token %d, the atom has %d", s, p, tok[i], r.toks[p])
		}
		if err := b.g.MemcpyD2D(b.buf, int64(r.off+p)*int64(d)*4, h, int64(i)*int64(d)*4, int64(d)*4); err != nil {
			return err
		}
		b.next[s]++
	}
	return nil
}

// Describe is a one-line summary for status output.
func (s *Store) Describe() string {
	a, p := s.t.Live()
	n, by := s.h.Len()
	var sb strings.Builder
	fmt.Fprintf(&sb, "%d atoms, %d places (%d live on the device, %.1f MB), model %s", a, p, n, float64(by)/1e6, s.t.ModelSig)
	return sb.String()
}

// Runner returns the model runner the store was opened with.
func (s *Store) Runner() *llm.ModelRunner { return s.mr }

// Generate decodes greedily from prompts through the compiled batched decode path; withHead lets the store's head correct every decode row (BatchedExtras.MemHead). This is
// the one runtime use of the head: the same call with and without it differs by nothing else.
func (s *Store) Generate(ctx context.Context, prompts [][]int32, maxNew int, withHead bool) ([]string, error) {
	x := &llm.BatchedExtras{ImageTokenID: -1}
	if withHead {
		x.MemHead = s.Head()
	}
	return s.mr.GenerateBatched(ctx, prompts, text.SamplingConfig{Temperature: 0}, maxNew, nil, nil, x)
}
