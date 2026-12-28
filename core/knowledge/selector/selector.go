// Package selector is the promptless candidate selection by attention as a plain function (baseline/Attn-report.md, Speed-report.md, AttnEngine-report.md):
//
//	Select(ctx, question, candidates []Candidate, k) -> []Selected{ID, Index, Rank, Weight}
//
// The candidates (R0 order) stand as separate blocks in ONE context (each cut to the atom cap, 128 tokens), the question follows, no instruction and no template. One
// compiled prefill of the production path runs with program.OP_ATTN_BLOCK_MASS after the attention of every layer: the attention mass of the question rows on each block is
// reduced on the device with the configured layer / head weights (Config), and the prefill stops after the last weighted layer. The KV cache is the runner's default (q8_0),
// written and read by the same compiled path. The host only sorts the few dozen reduced numbers.
//
// Which layers / heads carry retrieval is a property of the model, so it is model CONFIGURATION, not code: Config (JSON, the format of chosen.json) lies next to the GGUF
// (<model>.attn.json) or is given in Options.ConfigPath; without it the automatic head choice of a measured head profile (<model>.rheads.json, llm.ProfileRetrievalHeads) is used,
// and without that Open fails with an error that names what to provide. Nothing assumes Gemma.
//
// Safe for concurrent use; one Select at a time reaches the device.
package selector

import (
	"context"
	"fmt"
	"sync"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/graph/blocks"
	"github.com/siherrmann/modelrunner/core/knowledge"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// device measures one prompt: it returns the device-reduced score of the config's row group per bucket (candidates first).
type device interface {
	measure(ctx context.Context, l *layout, c *Config) ([]float32, error)
	Close() error
}

// Selector selects with one config on one loaded model.
type Selector struct {
	dev        device
	b          *builder
	cfg        *Config
	ConfigFrom string // where the config came from (file path)
	maxCands   int
	mu         sync.Mutex
}

// Open reads the head configuration (before anything is loaded) and loads the model.
func Open(o Options) (*Selector, error) {
	if o.Model == "" {
		return nil, fmt.Errorf("selector: Options.Model (GGUF path) is required")
	}
	cfg, from, err := resolveConfig(o)
	if err != nil {
		return nil, err
	}
	if cfg.Signature != "" {
		sig, err := llm.ModelFileSignature(o.Model)
		if err != nil {
			return nil, err
		}
		if sig != cfg.Signature {
			return nil, fmt.Errorf("selector: the config %s belongs to another model file (signature %s, model %s)", from, cfg.Signature, sig)
		}
	}
	mr, own := o.Runner, false
	if mr == nil {
		if mr, err = knowledge.OpenRunner(o.Model, o.Platform, o.KVBudgetBytes); err != nil {
			return nil, err
		}
		own = true
	}
	s, err := newSelector(mr.Tokenizer, runnerDevice{mr: mr, own: own}, cfg, o)
	if err != nil {
		if own {
			_ = mr.Close()
		}
		return nil, err
	}
	s.ConfigFrom = from
	return s, nil
}

func newSelector(tok tokenizer, dev device, cfg *Config, o Options) (*Selector, error) {
	capTok := o.AtomCapTokens
	if capTok <= 0 {
		capTok = DefaultAtomCapTokens
	}
	b, err := newBuilder(tok, capTok)
	if err != nil {
		return nil, err
	}
	mc := o.MaxCandidates
	if mc <= 0 {
		mc = DefaultMaxCandidates
	}
	return &Selector{dev: dev, b: b, cfg: cfg, maxCands: mc}, nil
}

// Config is the head configuration in use.
func (s *Selector) Config() *Config { return s.cfg }

// Close releases the model.
func (s *Selector) Close() error { return s.dev.Close() }

// Select ranks the candidates by the attention of the question tokens, best first, and returns the first k (k <= 0: all measured). Only the first Options.MaxCandidates
// candidates (default 30, R0 order) are measured and can be returned; at least one candidate and a non-empty question are required.
func (s *Selector) Select(ctx context.Context, question string, cands []Candidate, k int) ([]Selected, error) {
	if question == "" {
		return nil, fmt.Errorf("selector: empty question")
	}
	if len(cands) == 0 {
		return nil, fmt.Errorf("selector: no candidates")
	}
	pool := cands[:min(len(cands), s.maxCands)]
	s.mu.Lock()
	defer s.mu.Unlock()
	l, err := s.b.layout(question, pool)
	if err != nil {
		return nil, err
	}
	red, err := s.dev.measure(ctx, l, s.cfg)
	if err != nil {
		return nil, err
	}
	if len(red) < len(pool) {
		return nil, fmt.Errorf("selector: the device returned %d block scores for %d candidates", len(red), len(pool))
	}
	sc := make([]float64, len(pool))
	for i := range sc {
		sc[i] = float64(red[i])
	}
	ord := s.cfg.OrderOfScores(sc)
	if k <= 0 || k > len(ord) {
		k = len(ord)
	}
	out := make([]Selected, k)
	for r := 0; r < k; r++ {
		ci := ord[r]
		out[r] = Selected{ID: pool[ci].ID, Index: ci, Rank: r + 1, Weight: sc[ci]}
	}
	return out, nil
}

// runnerDevice is the model runner behind the selection.
type runnerDevice struct {
	mr  *llm.ModelRunner
	own bool // opened by Open (closed by Close); false: borrowed through Options.Runner
}

func (d runnerDevice) Close() error {
	if !d.own {
		return nil
	}
	return d.mr.Close()
}

func (d runnerDevice) measure(ctx context.Context, l *layout, c *Config) ([]float32, error) {
	req := &llm.AttnMassRequest{}
	nlast := c.NLast
	if nlast <= 0 {
		nlast = DefaultNLast
	}
	req.Cfg = backend.AttnMassConfig{SegStart: l.segStart, SegBucket: l.segBucket, NBlocks: l.nBlocks, QStart: l.qStart, QEnd: l.qEnd,
		NLast: nlast, Renorm: c.Renorm, LenExp: c.LenExp, Scale: c.Scale["orig"]}
	var mismatch error
	req.HeadWeights = func(la blocks.AttnMassLayer) []float32 {
		if la.Slot < 0 || la.Slot >= len(c.Weight) || len(c.Weight[la.Slot]) != la.NHeads {
			if mismatch == nil {
				mismatch = fmt.Errorf("selector: the config has weights for %d layer slots, the model's layer %d has %d heads (config of another model?)", len(c.Weight), la.Slot, la.NHeads)
			}
			return make([]float32, la.NHeads)
		}
		return c.Weight[la.Slot]
	}
	if _, err := d.mr.MeasureAttnMass(ctx, l.tokens, req); err != nil {
		return nil, err
	}
	if mismatch != nil {
		return nil, mismatch
	}
	return req.Result.Reduced[c.Group], nil
}
