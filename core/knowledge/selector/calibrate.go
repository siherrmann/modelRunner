package selector

import (
	"context"
	"errors"
	"fmt"
	"math/rand"
	"strings"
	"unicode"

	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// calibrate.go: the head configuration of a model measured from the text of the corpus itself (baseline/AllModels-report.md), for any model the attention tap runs on.
//
// Which (layer, head) pairs of a model read "which passage does this question mean" is a property of the model, not of the corpus, so it is measured once per model file and kept
// next to it (<model>.rheads.json, llm.HeadProfile). The measurement needs no gold and nothing synthetic: a probe is the production layout of the selection (BOS, 12 passages of the
// corpus, a question, newline) whose question is TEXT OF THE CORPUS that belongs to one of the passages -- the target is where the text came from, nobody writes a label:
//
//	copy    a verbatim run of words of the passage (finds copying / induction heads)
//	title   the heading of the passage, which stands in the passage's label line (finds heading -> content heads)
//	hidden  the heading of the passage, which the passage does NOT contain (finds heads that map a title to the content that belongs under it: the closest thing to a real
//	        question that needs no human)
//
// The first Probes-Validate probes choose the heads (llm.HeadProfiler: top-1 rate and mean reciprocal rank of the target block per head), the last Validate probes check the
// selection that results (the production path: the chosen heads, one prefill) on probes the heads were not chosen on; the result is stored in HeadProfile.Validation.
//
// A Calibrator measures one probe per Step, so an application can spread the measurement over the idle gaps of a device it shares (the coder runs every Step as one short
// exclusive unit).

// ErrNotCalibrated is what Open reports (wrapped) for a model that has neither a configuration nor a head profile: the application may calibrate it (NewCalibrator) and open again.
var ErrNotCalibrated = errors.New("selector: the model has no head configuration")

// ErrTooFewSamples is what NewCalibrator reports when the corpus offers fewer usable passages than one probe needs.
var ErrTooFewSamples = errors.New("selector: too few distinct passages to calibrate on")

// Sample is one passage of the corpus. Label is the line the application puts before the text in the candidates of the selection ("path:line - heading", may be empty), Heading is
// the heading alone (may be empty: then only copy probes are made from the passage), Text is the passage.
type Sample struct {
	Label, Heading, Text string
}

// Probe kinds.
const (
	KindCopy   = "copy"
	KindTitle  = "title"
	KindHidden = "hidden"
)

// Defaults of CalibrateOptions.
const (
	DefaultProbes   = 48 // probes measured (the last DefaultValidate of them check the result)
	DefaultValidate = 12
	DefaultBlocks   = 12 // passages per probe
	minSampleRunes  = 40 // a passage shorter than this is no probe target
	copyWords       = 12 // words of a copy question
	copyWindow      = 48 // a copy question comes from the first words of the passage (the candidate is cut to AtomCapTokens)
)

// CalibrateOptions of NewCalibrator. The zero value is the evaluated default.
type CalibrateOptions struct {
	// Probes is the number of probes (0: DefaultProbes), Validate how many of them check the outcome instead of choosing the heads (0: DefaultValidate; negative: none).
	Probes, Validate int
	// Blocks is the number of passages in one probe (0: DefaultBlocks).
	Blocks int
	// Kinds are the probe kinds in the order they are cycled (nil: copy, title, hidden).
	Kinds []string
	// Seed makes the choice of passages reproducible (0: 1).
	Seed int64
	// AtomCapTokens cuts every passage like the selection does (0: DefaultAtomCapTokens).
	AtomCapTokens int
	// TopK and PerLayer are how the profile becomes weights (llm.SelectOptions; 0 / false: the defaults of the automatic configuration, ProfileSelectOptions).
	TopK     int
	PerLayer bool
	// Logf receives progress lines; nil logs nothing.
	Logf func(format string, args ...any)
}

var defaultKinds = []string{KindCopy, KindTitle, KindHidden}

// ProfileSelectOptions is how a head profile becomes the configuration of the automatic selection: the 16 best heads by mean reciprocal rank, equally weighted.
var ProfileSelectOptions = llm.SelectOptions{TopK: 16}

// profiler is the measuring half of a calibration (llm.HeadProfiler; a fake in the tests).
type profiler interface {
	Add(ctx context.Context, p *llm.RetrievalProbe) error
	Profile() (*llm.HeadProfile, error)
}

type plan struct {
	kind   string
	cands  []Candidate
	target int
	query  string
}

// Calibrator measures the head profile of one model probe by probe.
type Calibrator struct {
	modelPath string
	b         *builder
	dev       device
	prof      profiler
	plans     []plan
	nTrain    int
	opt       CalibrateOptions
	step      int

	profile *llm.HeadProfile
	cfg     *Config
	ranks   []int // rank of the target of every validation probe
}

// NewCalibrator plans the probes from samples and returns the calibrator of the model behind mr (modelPath is its file: the profile is stored next to it).
func NewCalibrator(mr *llm.ModelRunner, modelPath string, samples []Sample, o CalibrateOptions) (*Calibrator, error) {
	if mr == nil {
		return nil, fmt.Errorf("selector: calibration needs a loaded model runner")
	}
	return newCalibrator(mr.Tokenizer, runnerDevice{mr: mr}, mr.NewHeadProfiler(modelPath, DefaultNLast, "calibration"), modelPath, samples, o)
}

func newCalibrator(tok tokenizer, dev device, prof profiler, modelPath string, samples []Sample, o CalibrateOptions) (*Calibrator, error) {
	if o.Probes <= 0 {
		o.Probes = DefaultProbes
	}
	if o.Blocks <= 0 {
		o.Blocks = DefaultBlocks
	}
	switch {
	case o.Validate == 0:
		o.Validate = min(DefaultValidate, o.Probes/4)
	case o.Validate < 0:
		o.Validate = 0
	}
	if o.Validate >= o.Probes {
		return nil, fmt.Errorf("selector: %d validation probes of %d", o.Validate, o.Probes)
	}
	if len(o.Kinds) == 0 {
		o.Kinds = defaultKinds
	}
	for _, k := range o.Kinds {
		if k != KindCopy && k != KindTitle && k != KindHidden {
			return nil, fmt.Errorf("selector: unknown probe kind %q", k)
		}
	}
	if o.Seed == 0 {
		o.Seed = 1
	}
	capTok := o.AtomCapTokens
	if capTok <= 0 {
		capTok = DefaultAtomCapTokens
	}
	b, err := newBuilder(tok, capTok)
	if err != nil {
		return nil, err
	}
	c := &Calibrator{modelPath: modelPath, b: b, dev: dev, prof: prof, opt: o, nTrain: o.Probes - o.Validate}
	if c.plans, err = planProbes(samples, o); err != nil {
		return nil, err
	}
	return c, nil
}

// Total is the number of steps (probes); Done how many were measured.
func (c *Calibrator) Total() int { return len(c.plans) }
func (c *Calibrator) Done() int  { return c.step }

// Step measures the next probe. It reports done when the last one has been measured; Finish then returns the profile.
func (c *Calibrator) Step(ctx context.Context) (done bool, err error) {
	if c.step >= len(c.plans) {
		return true, nil
	}
	p := c.plans[c.step]
	l, err := c.b.layout(p.query, p.cands)
	if err != nil {
		return false, err
	}
	if c.step < c.nTrain {
		pr := &llm.RetrievalProbe{Tokens: l.tokens, SegStart: l.segStart, SegBucket: l.segBucket, NBlocks: l.nBlocks, QStart: l.qStart, QEnd: l.qEnd, Target: p.target}
		if err := c.prof.Add(ctx, pr); err != nil {
			return false, err
		}
	} else {
		if c.cfg == nil {
			if err := c.chooseHeads(); err != nil {
				return false, err
			}
		}
		red, err := c.dev.measure(ctx, l, c.cfg)
		if err != nil {
			return false, fmt.Errorf("selector: validation probe %d: %w", c.step-c.nTrain, err)
		}
		if len(red) < len(p.cands) {
			return false, fmt.Errorf("selector: the device returned %d block scores for %d blocks", len(red), len(p.cands))
		}
		sc := make([]float64, len(p.cands))
		for i := range sc {
			sc[i] = float64(red[i])
		}
		rank := 1
		for i, v := range c.cfg.OrderOfScores(sc) {
			if v == p.target {
				rank = i + 1
			}
		}
		c.ranks = append(c.ranks, rank)
	}
	c.step++
	if c.opt.Logf != nil && c.step%10 == 0 {
		c.opt.Logf("calibration of %s: %d/%d probes", c.modelPath, c.step, len(c.plans))
	}
	return c.step >= len(c.plans), nil
}

func (c *Calibrator) selectOptions() llm.SelectOptions {
	so := ProfileSelectOptions
	if c.opt.TopK > 0 {
		so.TopK = c.opt.TopK
	}
	if c.opt.PerLayer {
		so.PerLayer = true
	}
	return so
}

// chooseHeads builds the profile of the training probes and the configuration of the automatic selection from it.
func (c *Calibrator) chooseHeads() error {
	p, err := c.prof.Profile()
	if err != nil {
		return err
	}
	cfg, err := ConfigFromProfile(p, c.selectOptions())
	if err != nil {
		return err
	}
	c.profile, c.cfg = p, cfg
	return nil
}

// Finish completes the profile (heads chosen, validation recorded) and returns it with the configuration it gives; it stores nothing (StoreProfile does). Call it after Step reported done.
func (c *Calibrator) Finish() (*llm.HeadProfile, *Config, error) {
	if c.step < len(c.plans) {
		return nil, nil, fmt.Errorf("selector: calibration at probe %d of %d", c.step, len(c.plans))
	}
	if c.cfg == nil {
		if err := c.chooseHeads(); err != nil {
			return nil, nil, err
		}
	}
	p := c.profile
	p.Source = fmt.Sprintf("calibration: %d probes (%s) of %d blocks from the text of the corpus, %d for the heads, %d to check them", len(c.plans), strings.Join(c.opt.Kinds, "/"), c.opt.Blocks, c.nTrain, len(c.ranks))
	if len(c.ranks) > 0 {
		v := llm.HeadValidation{Probes: len(c.ranks), Blocks: c.opt.Blocks}
		for _, r := range c.ranks {
			if r == 1 {
				v.Top1++
			}
			v.MRR += 1 / float64(r)
		}
		v.Top1 /= float64(len(c.ranks))
		v.MRR /= float64(len(c.ranks))
		p.Validation = &v
	}
	return p, c.cfg, nil
}

// StoreProfile writes the profile where Open finds it: next to the model file. From then on the model has its selection.
func StoreProfile(modelPath string, p *llm.HeadProfile) error {
	return p.Save(llm.HeadProfilePath(modelPath))
}

// Calibrate runs a Calibrator to the end on the model behind mr and stores the profile next to the model.
func Calibrate(ctx context.Context, mr *llm.ModelRunner, modelPath string, samples []Sample, o CalibrateOptions) (*llm.HeadProfile, error) {
	c, err := NewCalibrator(mr, modelPath, samples, o)
	if err != nil {
		return nil, err
	}
	for {
		done, err := c.Step(ctx)
		if err != nil {
			return nil, err
		}
		if done {
			break
		}
	}
	p, _, err := c.Finish()
	if err != nil {
		return nil, err
	}
	return p, StoreProfile(modelPath, p)
}

// ConfigFromProfile is the configuration of the automatic selection of a head profile: the heads chosen by so (equal weight, the last rows of the question).
func ConfigFromProfile(p *llm.HeadProfile, so llm.SelectOptions) (*Config, error) {
	sel := p.Select(so)
	if len(sel) == 0 {
		return nil, fmt.Errorf("selector: the head profile selects no head")
	}
	c := &Config{Name: fmt.Sprintf("automatic: top %d heads by MRR of the head profile (%s)", len(sel), p.Source), Weight: p.Weights(sel, so), Group: 1, NLast: p.NLast, Orders: []string{"orig"}}
	return c, c.Validate()
}

// ---- planning: which passages, which question ----

// planProbes lays the probes out deterministically (seed): every probe draws Blocks distinct passages, one of them is the target, the kind says where the question comes from.
func planProbes(samples []Sample, o CalibrateOptions) ([]plan, error) {
	seen := map[string]bool{}
	var pool []Sample
	for _, s := range samples {
		t := strings.TrimSpace(s.Text)
		if len([]rune(t)) < minSampleRunes || seen[t] {
			continue
		}
		seen[t] = true
		s.Text, s.Heading = t, strings.TrimSpace(s.Heading)
		pool = append(pool, s)
	}
	if len(pool) < o.Blocks {
		return nil, fmt.Errorf("%w: %d distinct passages of at least %d characters, a probe has %d blocks", ErrTooFewSamples, len(pool), minSampleRunes, o.Blocks)
	}
	if len(o.Kinds) == 0 {
		o.Kinds = defaultKinds
	}
	if o.Seed == 0 {
		o.Seed = 1
	}
	rng := rand.New(rand.NewSource(o.Seed)) // #nosec G404 -- seeded so that a run can be repeated, not security
	plans := make([]plan, 0, o.Probes)
	shift := 0 // a kind the drawn passage cannot give (no heading, too short) moves on to the next kind
	for i := 0; len(plans) < o.Probes; i++ {
		if i > 20*o.Probes {
			return nil, fmt.Errorf("%w: no question could be made from %d passages", ErrTooFewSamples, len(pool))
		}
		kind := o.Kinds[(len(plans)+shift)%len(o.Kinds)]
		idx := rng.Perm(len(pool))[:o.Blocks]
		target := rng.Intn(o.Blocks)
		ts := pool[idx[target]]
		var query string
		switch kind {
		case KindCopy:
			query = copySpan(ts.Text, rng)
		default:
			query = ts.Heading
			if headingInText(query, ts.Text) && kind == KindHidden {
				query = "" // the passage restates its heading: it is no hidden question
			}
		}
		if query == "" { // no heading / too short for a run of words
			shift++
			continue
		}
		cands := make([]Candidate, len(idx))
		dup := false
		for j, k := range idx {
			s := pool[k]
			text := s.Text
			if kind != KindHidden && s.Label != "" {
				text = s.Label + "\n" + s.Text
			}
			if j != target && (strings.Contains(strings.ToLower(s.Text), strings.ToLower(query)) || (kind != KindCopy && strings.EqualFold(s.Heading, query))) {
				dup = true // another block contains the question: the target would be ambiguous
			}
			cands[j] = Candidate{ID: fmt.Sprint(k), Text: text}
		}
		if dup {
			continue
		}
		plans = append(plans, plan{kind: kind, cands: cands, target: target, query: query})
		shift = 0
	}
	return plans, nil
}

// copySpan is a run of copyWords words from the first copyWindow words of the text, at a seeded offset.
func copySpan(text string, rng *rand.Rand) string {
	words := strings.FieldsFunc(text, unicode.IsSpace)
	if len(words) < copyWords {
		return ""
	}
	hi := min(len(words), copyWindow) - copyWords
	off := 0
	if hi > 0 {
		off = rng.Intn(hi + 1)
	}
	return strings.Join(words[off:off+copyWords], " ")
}

// headingInText reports that the passage contains its heading (case-insensitive).
func headingInText(heading, text string) bool {
	return heading != "" && strings.Contains(strings.ToLower(text), strings.ToLower(heading))
}
