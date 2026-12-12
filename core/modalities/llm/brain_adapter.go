package llm

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"sort"
	"strings"
	"sync"

	"github.com/siherrmann/gpuer/core/learn/adapter"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
)

// brain_adapter.go: named adapter slots of the Brain on top of the runner's single LoRA pool.
//
// The runner is loaded ONCE with an adapter branch of rank R (RunnerOptions.LoRARank, LoRATargets, LoRAMinLayer = the SHAPE). Every
// role -- "reader", "scope:global", "scope:user:<id>" -- is an adapter file that fits that shape with a smaller rank. The active set is
// stacked into one adapter (adapter.Compose: A rows and pre-scaled B columns concatenated, unused rank = zeros) and uploaded with
// SetAdapter, which is a buffer upload: no recompile, no re-encode of the ICB. Enabling a role, disabling it or changing its scale is
// therefore one Apply (a few ms; the prefix cache is flushed because the K/V of cached prefixes depend on the adapter).
//
// Per request: Use(roles...) / With(...) sets the enabled set for the next generation. Nothing about the base weights changes; with no
// role enabled the pool holds zero B (an exact no-op, tested to give the base model's greedy output unchanged).
// AdapterTarget is what the slots drive: *ModelRunner (and a fake in tests).
type AdapterTarget interface {
	LoRARank() int
	SetAdapter(f *adapter.File, id string) error
	ClearAdapter() error
}

type AdapterSlots struct {
	mr AdapterTarget
	fp string
	mu sync.Mutex

	slots map[string]*adapterSlot
	order []string // application order (stable, for the composition)
	// applied is the signature of what the pool currently holds.
	applied string
}

type adapterSlot struct {
	File    *adapter.File
	ID      string
	Scale   float32 // request strength, 1 = as trained
	Enabled bool
	Man     adapter.Manifest
}

// SlotInfo describes a slot.
type SlotInfo struct {
	Role    string
	ID      string
	Rank    int
	Scale   float32
	Enabled bool
}

// NewAdapterSlots wraps a runner that was loaded with LoRARank > 0.
func NewAdapterSlots(mr *ModelRunner) (*AdapterSlots, error) {
	if mr == nil || mr.LoRARank() <= 0 {
		return nil, fmt.Errorf("adapter slots need a model loaded with an adapter branch (RunnerOptions.LoRARank)")
	}
	return newAdapterSlotsFor(mr, ModelFingerprint(mr)), nil
}

// Capacity is the pool rank: the sum of the ranks of simultaneously enabled adapters must not exceed it.
func (s *AdapterSlots) Capacity() int { return s.mr.LoRARank() }

// Install puts an adapter into a role (replacing the previous one). It is enabled at scale 1 unless the role was disabled before.
// It does not touch the device; call Apply (or Use).
func (s *AdapterSlots) Install(role string, f *adapter.File, id string, man adapter.Manifest) error {
	if !adapter.ValidRole(role) {
		return fmt.Errorf("invalid adapter role %q", role)
	}
	if _, err := f.Pairs(); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	old, had := s.slots[role]
	sl := &adapterSlot{File: f, ID: id, Scale: 1, Enabled: true, Man: man}
	if had {
		sl.Scale, sl.Enabled = old.Scale, old.Enabled
	} else {
		s.order = append(s.order, role)
		sort.Strings(s.order)
	}
	s.slots[role] = sl
	return nil
}

// Remove empties a role.
func (s *AdapterSlots) Remove(role string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.slots, role)
	for i, r := range s.order {
		if r == role {
			s.order = append(s.order[:i], s.order[i+1:]...)
			break
		}
	}
}

// Set enables/disables a role and sets its strength (0 disables).
func (s *AdapterSlots) Set(role string, enabled bool, scale float32) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	sl, ok := s.slots[role]
	if !ok {
		return fmt.Errorf("adapter role %q has no adapter installed", role)
	}
	sl.Enabled, sl.Scale = enabled && scale != 0, scale
	return nil
}

// Info lists the slots.
func (s *AdapterSlots) Info() []SlotInfo {
	s.mu.Lock()
	defer s.mu.Unlock()
	var out []SlotInfo
	for _, r := range s.order {
		sl := s.slots[r]
		out = append(out, SlotInfo{Role: r, ID: sl.ID, Rank: sl.File.Rank(), Scale: sl.Scale, Enabled: sl.Enabled})
	}
	return out
}

func (s *AdapterSlots) signatureLocked() string {
	var sb strings.Builder
	for _, r := range s.order {
		sl := s.slots[r]
		if sl.Enabled {
			fmt.Fprintf(&sb, "%s=%s@%g;", r, sl.ID, sl.Scale)
		}
	}
	return sb.String()
}

// Apply makes the pool hold exactly the enabled set. It is a no-op when the pool already does.
func (s *AdapterSlots) Apply() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	sig := s.signatureLocked()
	if sig == s.applied {
		return nil
	}
	var parts []adapter.Part
	for _, r := range s.order {
		if sl := s.slots[r]; sl.Enabled {
			parts = append(parts, adapter.Part{File: sl.File, Scale: sl.Scale})
		}
	}
	if len(parts) == 0 {
		if err := s.mr.ClearAdapter(); err != nil {
			return err
		}
		s.applied = sig
		return nil
	}
	f, err := adapter.Compose(parts, s.mr.LoRARank())
	if err != nil {
		return err
	}
	if err := s.mr.SetAdapter(f, "brain:"+sig); err != nil {
		return err
	}
	s.applied = sig
	return nil
}

// Use enables exactly the listed roles at scale 1 (all others off) and applies. Roles without an installed adapter are skipped.
func (s *AdapterSlots) Use(roles ...string) error {
	want := map[string]bool{}
	for _, r := range roles {
		want[r] = true
	}
	s.mu.Lock()
	for r, sl := range s.slots {
		sl.Enabled = want[r]
		if want[r] && sl.Scale == 0 {
			sl.Scale = 1
		}
	}
	s.mu.Unlock()
	return s.Apply()
}

// With runs fn with the listed roles enabled and restores the previous enabled set afterwards (per-request enable).
func (s *AdapterSlots) With(roles []string, fn func() error) error {
	s.mu.Lock()
	prev := map[string]bool{}
	for r, sl := range s.slots {
		prev[r] = sl.Enabled
	}
	s.mu.Unlock()
	if err := s.Use(roles...); err != nil {
		return err
	}
	defer func() {
		s.mu.Lock()
		for r, sl := range s.slots {
			sl.Enabled = prev[r]
		}
		s.mu.Unlock()
		_ = s.Apply()
	}()
	return fn()
}

// LoadFromRegistry installs the active adapter of the role from the registry, checking the manifest against the model fingerprint
// . A missing adapter is not an error (the role stays empty).
func (s *AdapterSlots) LoadFromRegistry(reg AdapterSource, role string) (bool, error) {
	f, man, err := reg.Load(role, s.fp)
	if err != nil {
		if isNotExist(err) {
			return false, nil
		}
		return false, err
	}
	if f.Rank() > s.Capacity() {
		return false, fmt.Errorf("adapter %s has rank %d but the model was loaded with rank %d", man.ID, f.Rank(), s.Capacity())
	}
	return true, s.Install(role, f, man.ID, man)
}

// ModelFingerprint identifies the model an adapter belongs to (see GGUFFingerprint).
func ModelFingerprint(mr *ModelRunner) string {
	if mr == nil || mr.Reader == nil {
		return ""
	}
	return GGUFFingerprint(mr.Reader)
}

// GGUFFingerprint hashes what makes a checkpoint the same model for an adapter: architecture, name, tensor count and the dimensions of
// the embedding, the first block's projections and the output. The quantization type is NOT part of it (an adapter trained against
// the Q4_K_M weights runs on the Q8_0 copy of the same model with small, measurable drift; the manifest records the trained-on file).
func GGUFFingerprint(r *gguf.Reader) string {
	arch, _ := r.GetMetadataString("general.architecture")
	name, _ := r.GetMetadataString("general.name")
	parts := []string{arch, name, fmt.Sprint(len(r.Tensors()))}
	for _, t := range []string{"token_embd.weight", "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_output.weight", "blk.0.ffn_down.weight", "output_norm.weight"} {
		if ti, ok := r.Tensors()[t]; ok {
			parts = append(parts, t, fmt.Sprint(ti.Dims))
		}
	}
	return hash16(parts...)
}

func isNotExist(err error) bool { return errors.Is(err, os.ErrNotExist) }

func newAdapterSlotsFor(t AdapterTarget, fp string) *AdapterSlots {
	return &AdapterSlots{mr: t, fp: fp, slots: map[string]*adapterSlot{}}
}

// ---- principal adapters ----

// UsePrincipals sets which principal adapters are enabled for the next generation and applies: slots of roles "principal:<id>" are
// enabled iff their principal is in acting (the principals the request acts as, most general first), every other principal slot is
// disabled, the global roles (reader, scope:*) keep their state. The sum of the ranks of the enabled slots must fit the pool: if not,
// the least specific principal adapters (earliest in acting) are skipped and returned. One call = at most one adapter upload.
func (s *AdapterSlots) UsePrincipals(acting []string) (skipped []string, err error) {
	want := map[string]int{}
	for i, p := range acting {
		want[adapter.PrincipalRole(p)] = i
	}
	s.mu.Lock()
	used := 0
	for r, sl := range s.slots {
		if _, isP := adapter.RolePrincipal(r); !isP && sl.Enabled {
			used += sl.File.Rank()
		}
	}
	// most specific first gets the rank budget
	type cand struct {
		role string
		idx  int
	}
	var cs []cand
	for r, i := range want {
		if _, ok := s.slots[r]; ok {
			cs = append(cs, cand{r, i})
		}
	}
	sort.Slice(cs, func(i, j int) bool { return cs[i].idx > cs[j].idx })
	enable := map[string]bool{}
	for _, c := range cs {
		rk := s.slots[c.role].File.Rank()
		if used+rk > s.mr.LoRARank() {
			skipped = append(skipped, c.role)
			continue
		}
		used += rk
		enable[c.role] = true
	}
	for r, sl := range s.slots {
		if _, isP := adapter.RolePrincipal(r); isP {
			sl.Enabled = enable[r]
			if enable[r] && sl.Scale == 0 {
				sl.Scale = 1
			}
		}
	}
	s.mu.Unlock()
	return skipped, s.Apply()
}

// PrincipalRoles lists the installed principal roles.
func (s *AdapterSlots) PrincipalRoles() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	var out []string
	for r := range s.slots {
		if _, ok := adapter.RolePrincipal(r); ok {
			out = append(out, r)
		}
	}
	sort.Strings(out)
	return out
}

// RemovePrincipalsExcept deletes the slots of principal roles not in keep: the adapter of a principal the request does not act as is not
// merely disabled, it is gone from the process (nothing of it stays loaded between requests of other principals).
func (s *AdapterSlots) RemovePrincipalsExcept(keep []string) {
	k := map[string]bool{}
	for _, p := range keep {
		k[adapter.PrincipalRole(p)] = true
	}
	for _, r := range s.PrincipalRoles() {
		if !k[r] {
			s.Remove(r)
		}
	}
}

// Signature identifies what the pool currently holds ("" = nothing): the enabled roles with their checkpoint ids and scales.
func (s *AdapterSlots) Signature() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.signatureLocked()
}

// AdapterSource is what AdapterSlots.LoadFromRegistry needs from an adapter registry (implemented by memory/worker.AdapterRegistry).
type AdapterSource interface {
	Load(role, modelFP string) (*adapter.File, adapter.Manifest, error)
}

// hash16 is the first 16 hex digits of the SHA-256 of the 0-separated parts (identical to the memory packages' Hash16).
func hash16(parts ...string) string {
	h := sha256.New()
	for _, p := range parts {
		h.Write([]byte(p))
		h.Write([]byte{0})
	}
	return hex.EncodeToString(h.Sum(nil))[:16]
}

// NewAdapterSlotsFor wraps any AdapterTarget (tests use a fake instead of the ModelRunner).
func NewAdapterSlotsFor(t AdapterTarget, fp string) *AdapterSlots { return newAdapterSlotsFor(t, fp) }
