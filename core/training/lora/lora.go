// Package lora attaches low-rank adapters to a built model, and saves, loads,
// snapshots and rolls them back.
//
// An adapter is the unit the rest of the system moves around: the trainer
// updates it, the online learner gates and rolls it back, and an export carries
// it to the inference side. Everything else about the model stays frozen, and
// stays quantized -- the adapter is a separate low-rank path, never merged into
// Q4 weights.
package lora

import (
	"fmt"
	"math"
	"math/rand"
	"regexp"
	"strconv"
	"strings"

	"github.com/siherrmann/modelrunner/core/training/arch"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// Config says where adapters go and how big they are.
type Config struct {
	Rank  int
	Alpha float32 // scale = Alpha/Rank; 0 means Alpha = Rank (scale 1)
	// Targets selects projections by substring of their tensor name, e.g.
	// "attn_q", "attn_v". The single entry "all" selects every projection.
	Targets []string
	// MinLayer skips layers below it. Training only the top layers shortens
	// backward (everything below the first adapter runs forward only).
	MinLayer int
	Seed     int64
}

// Adapter is the set of low-rank pairs attached to one model.
type Adapter struct {
	Cfg   Config
	Pairs []*Pair
}

// Pair is one adapted projection.
type Pair struct {
	Target string // tensor name of the base projection ("blk.3.attn_q.weight")
	Layer  *ops.LoRA
}

var layerRe = regexp.MustCompile(`^blk\.(\d+)\.`)

func layerOf(name string) int {
	if m := layerRe.FindStringSubmatch(name); m != nil {
		n, _ := strconv.Atoi(m[1])
		return n
	}
	return -1
}

func (c Config) matches(name string) bool {
	if layerOf(name) < c.MinLayer {
		return false
	}
	for _, t := range c.Targets {
		if t == "all" || strings.Contains(name, t) {
			return true
		}
	}
	return false
}

func (c Config) scale() float32 {
	a := c.Alpha
	if a == 0 {
		a = float32(c.Rank)
	}
	return a / float32(c.Rank)
}

// Apply attaches fresh adapters (A random, B zero: an exact no-op until
// trained) to every matching projection and marks only them trainable.
func Apply(m *arch.Model, cfg Config) (*Adapter, error) {
	if cfg.Rank <= 0 {
		return nil, fmt.Errorf("lora: rank must be positive")
	}
	if len(cfg.Targets) == 0 {
		return nil, fmt.Errorf("lora: no targets given")
	}
	rng := rand.New(rand.NewSource(cfg.Seed)) // #nosec G404 -- seeded so that a run can be repeated, not security
	ad := &Adapter{Cfg: cfg}
	for _, l := range m.Linears {
		if !cfg.matches(l.Name) {
			continue
		}
		in, out := l.W.In(), l.W.Out()
		a := tensor.New(cfg.Rank, in)
		bound := 1 / math.Sqrt(float64(in)) // matches PEFT's kaiming_uniform(a=sqrt(5))
		for i := range a.Data {
			a.Data[i] = float32((rng.Float64()*2 - 1) * bound)
		}
		base := strings.TrimSuffix(l.Name, ".weight")
		lo := &ops.LoRA{
			A:       &ops.Param{Name: base + ".lora_A", W: a, Trainable: true},
			B:       &ops.Param{Name: base + ".lora_B", W: tensor.New(out, cfg.Rank), Trainable: true},
			Scale:   cfg.scale(),
			Enabled: true,
		}
		l.LoRA = lo
		ad.Pairs = append(ad.Pairs, &Pair{Target: l.Name, Layer: lo})
	}
	if len(ad.Pairs) == 0 {
		return nil, fmt.Errorf("lora: targets %v matched no projection", cfg.Targets)
	}
	return ad, nil
}

// Params lists the adapter's trainable tensors.
func (a *Adapter) Params() []*ops.Param {
	ps := make([]*ops.Param, 0, 2*len(a.Pairs))
	for _, p := range a.Pairs {
		ps = append(ps, p.Layer.A, p.Layer.B)
	}
	return ps
}

// NumParams counts adapter scalars.
func (a *Adapter) NumParams() int {
	n := 0
	for _, p := range a.Params() {
		n += p.W.Size()
	}
	return n
}

// SetEnabled switches the adapter on or off without detaching it, for
// base-vs-adapter comparisons.
func (a *Adapter) SetEnabled(on bool) {
	for _, p := range a.Pairs {
		p.Layer.Enabled = on
	}
}

// Freeze marks the adapter non-trainable (inference / evaluation only).
func (a *Adapter) Freeze(frozen bool) {
	for _, p := range a.Params() {
		p.Trainable = !frozen
	}
}

// Snapshot is a deep copy of adapter weights.
type Snapshot [][]float32

// Snapshot copies the current weights.
func (a *Adapter) Snapshot() Snapshot {
	ps := a.Params()
	s := make(Snapshot, len(ps))
	for i, p := range ps {
		s[i] = append([]float32(nil), p.W.Host()...)
	}
	return s
}

// Restore rolls the adapter back to a snapshot.
func (a *Adapter) Restore(s Snapshot) error {
	ps := a.Params()
	if len(s) != len(ps) {
		return fmt.Errorf("lora: snapshot has %d tensors, adapter has %d", len(s), len(ps))
	}
	for i, p := range ps {
		copy(p.W.Host(), s[i])
		p.W.Touch()
	}
	return nil
}

// Detach removes the adapter from the model.
func (a *Adapter) Detach(m *arch.Model) {
	for _, l := range m.Linears {
		l.LoRA = nil
	}
}
