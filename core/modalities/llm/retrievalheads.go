package llm

import (
	"context"
	"encoding/json"
	"fmt"
	"hash/fnv"
	"io"
	"math"
	"os"
	"sort"
	"time"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/graph/blocks"
)

// retrievalheads.go (AttnEngine experiment, baseline/AttnEngine-report.md A): mechanical, gold-free choice of the (layer, head) pairs whose attention mass identifies the
// right block -- "retrieval-head detection" on text of the corpus itself, for ANY model the tap (attnmass.go) runs on.
//
// Method. A probe is the production layout of the promptless selection (BOS, N blocks separated by a blank line, a query, a newline) whose query was taken from ONE of the
// blocks (the target): a verbatim span of its body ("copy") or its heading ("title"). No label is written by anybody: the target is where the text came from. One prefill
// per probe measures, for every (layer slot, head), the share of the block mass the last query rows put on each block (detail group 3, renormalised over the blocks).
// Per head the profile keeps over all probes the top-1 rate of the target, its mean reciprocal rank, and its mean share. Heads that put the mass on the source block of
// the query are exactly the heads a block selection should read; layers that cannot see the block (sliding window) or whose heads do not attend by content measure low.
// SelectHeads turns a profile into the (layer, head) weights of AttnMassRequest.HeadWeights; nothing in it is specific to a model family (no layer numbers, no
// global/local assumption): the model reports its layers (blocks.AttnMassLayer) and the measurement decides.
//
// The profile is stored next to the model (HeadProfilePath) with a signature of the model file and of the layer structure, so a different file or quantisation is never
// served a foreign profile (LoadHeadProfile).

// RetrievalProbe is one calibration prompt: tokens, the segment table (as AttnMassConfig) and the bucket (block index) the query was taken from.
type RetrievalProbe struct {
	Tokens              []int32
	SegStart, SegBucket []int
	NBlocks             int
	QStart, QEnd        int
	Target              int // block index the query came from
}

// NewBlockProbe lays the blocks out in the order given (indexes into blocks), appends the query and returns the probe. capTok caps the tokens of one block (0: uncapped).
// The layout is the one of miner/kb/attn (BOS, block, "\n\n", ..., query, "\n"; the last token is the decode input of the call, not a measured row).
func (mr *ModelRunner) NewBlockProbe(blockTexts []string, order []int, target int, query string, capTok int) (*RetrievalProbe, error) {
	enc := func(s string, bos bool) ([]int32, error) { return mr.Tokenizer.Encode(s, bos, false) }
	bos, err := enc("", true)
	if err != nil {
		return nil, err
	}
	sep, err := enc("\n\n", false)
	if err != nil {
		return nil, err
	}
	nl, err := enc("\n", false)
	if err != nil {
		return nil, err
	}
	qt, err := enc(query, false)
	if err != nil {
		return nil, err
	}
	if len(bos) == 0 || len(sep) == 0 || len(nl) == 0 || len(qt) == 0 {
		return nil, fmt.Errorf("NewBlockProbe: empty BOS / separator / newline / query tokenisation (%d/%d/%d/%d)", len(bos), len(sep), len(nl), len(qt))
	}
	p := &RetrievalProbe{NBlocks: len(blockTexts), Target: target}
	p.Tokens = append(p.Tokens, bos...)
	p.SegStart, p.SegBucket = []int{0}, []int{len(blockTexts)}
	for _, bi := range order {
		bt, err := enc(blockTexts[bi], false)
		if err != nil {
			return nil, err
		}
		if capTok > 0 && len(bt) > capTok {
			bt = bt[:capTok]
		}
		p.SegStart, p.SegBucket = append(p.SegStart, len(p.Tokens)), append(p.SegBucket, bi)
		p.Tokens = append(p.Tokens, bt...)
		p.SegStart, p.SegBucket = append(p.SegStart, len(p.Tokens)), append(p.SegBucket, len(blockTexts))
		p.Tokens = append(p.Tokens, sep...)
	}
	p.QStart = len(p.Tokens)
	p.SegStart, p.SegBucket = append(p.SegStart, p.QStart), append(p.SegBucket, len(blockTexts)+1)
	p.Tokens = append(p.Tokens, qt...)
	p.Tokens = append(p.Tokens, nl...)
	p.QEnd = len(p.Tokens) - 1
	if p.QEnd <= p.QStart {
		return nil, fmt.Errorf("NewBlockProbe: empty query")
	}
	return p, nil
}

// HeadProfile is the measured retrieval behaviour of every (layer slot, head) of one model.
type HeadProfile struct {
	Signature string                 `json:"signature"` // model file + layer structure (ModelSignature)
	Model     string                 `json:"model"`     // path at calibration time (information only)
	Layers    []blocks.AttnMassLayer `json:"layers"`    // the tapped layers in build order (slot = index)
	Probes    int                    `json:"probes"`
	NLast     int                    `json:"n_last"` // query rows counted per probe (the last NLast)
	Source    string                 `json:"source"` // how the probes were made (information)
	Created   string                 `json:"created"`
	Top1      [][]float64            `json:"top1"`  // [slot][head] share of probes whose target block got the largest mass
	MRR       [][]float64            `json:"mrr"`   // [slot][head] mean reciprocal rank of the target block
	Share     [][]float64            `json:"share"` // [slot][head] mean share of the block mass on the target
	Ms        float64                `json:"ms"`    // wall time of the calibration
	// Validation, when set, is how the selection built from this profile ranked held-out probes (probes the heads were not chosen on); written by the calibration of knowledge/selector.
	Validation *HeadValidation `json:"validation,omitempty"`
}

// HeadValidation is the held-out check of a profile: the production selection (selected heads, one prefill) on probes that did not take part in choosing the heads.
type HeadValidation struct {
	Probes int     `json:"probes"`
	Top1   float64 `json:"top1"`   // share of probes whose target block ranked first
	MRR    float64 `json:"mrr"`    // mean reciprocal rank of the target block
	Blocks int     `json:"blocks"` // blocks per probe (chance level of Top1 is 1/Blocks)
}

// ModelFileSignature identifies a model file by size and the FNV-1a hash of its first and last MiB (cheap, stable across copies, changes with quantisation).
func ModelFileSignature(path string) (string, error) {
	f, err := os.Open(path) // #nosec G304 -- the profile next to the model file the caller names
	if err != nil {
		return "", err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return "", err
	}
	h := fnv.New64a()
	const span = 1 << 20
	buf := make([]byte, span)
	n, err := io.ReadFull(f, buf)
	if err != nil && err != io.ErrUnexpectedEOF {
		return "", err
	}
	_, _ = h.Write(buf[:n])
	if st.Size() > 2*span {
		if _, err := f.Seek(-span, io.SeekEnd); err != nil {
			return "", err
		}
		n, err = io.ReadFull(f, buf)
		if err != nil && err != io.ErrUnexpectedEOF {
			return "", err
		}
		_, _ = h.Write(buf[:n])
	}
	return fmt.Sprintf("%d-%016x", st.Size(), h.Sum64()), nil
}

// HeadSignature is the signature a profile of this model file and layer structure must carry.
func HeadSignature(modelPath string, layers []blocks.AttnMassLayer) (string, error) {
	fs, err := ModelFileSignature(modelPath)
	if err != nil {
		return "", err
	}
	h := fnv.New64a()
	for _, l := range layers {
		fmt.Fprintf(h, "%d/%d/%d/%d/%d/%d/%v/%v;", l.Slot, l.NHeads, l.NKVHeads, l.HeadDim, l.Window, l.Ring, l.SharedKV, l.Sink)
	}
	return fmt.Sprintf("%s-L%016x", fs, h.Sum64()), nil
}

// HeadProfilePath is where the profile of a model file lives: next to the model.
func HeadProfilePath(modelPath string) string { return modelPath + ".rheads.json" }

// Save writes the profile.
func (p *HeadProfile) Save(path string) error {
	b, err := json.MarshalIndent(p, "", " ")
	if err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, b, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// LoadHeadProfile reads the profile of modelPath and verifies its signature against the model file; layers (may be nil) additionally checks the layer structure.
// os.ErrNotExist (wrapped) when there is none, an error naming the mismatch when it belongs to another file / structure.
func LoadHeadProfile(modelPath string, layers []blocks.AttnMassLayer) (*HeadProfile, error) {
	b, err := os.ReadFile(HeadProfilePath(modelPath))
	if err != nil {
		return nil, err
	}
	var p HeadProfile
	if err := json.Unmarshal(b, &p); err != nil {
		return nil, err
	}
	want, err := HeadSignature(modelPath, p.Layers)
	if err != nil {
		return nil, err
	}
	if p.Signature != want {
		return nil, fmt.Errorf("head profile %s belongs to another model file (signature %s, model %s)", HeadProfilePath(modelPath), p.Signature, want)
	}
	if layers != nil {
		if got, err := HeadSignature(modelPath, layers); err != nil || got != p.Signature {
			return nil, fmt.Errorf("head profile %s was measured for another layer structure", HeadProfilePath(modelPath))
		}
	}
	return &p, nil
}

// HeadProfiler accumulates the profile of a model probe by probe, so a caller can spread the measurement over time (one probe per call, other work on the device in between).
// ProfileRetrievalHeads is the loop over it.
type HeadProfiler struct {
	mr                *ModelRunner
	modelPath, source string
	nLast             int
	t0                time.Time
	p                 *HeadProfile
	top1, mrr, share  [][]float64
	n                 int
}

// NewHeadProfiler starts a profile of the model behind mr. nLast <= 0: 4. modelPath is stored with its signature.
func (mr *ModelRunner) NewHeadProfiler(modelPath string, nLast int, source string) *HeadProfiler {
	if nLast <= 0 {
		nLast = 4
	}
	return &HeadProfiler{mr: mr, modelPath: modelPath, source: source, nLast: nLast, t0: time.Now()}
}

// Probes is the number of probes measured so far.
func (hp *HeadProfiler) Probes() int { return hp.n }

// Add measures one probe (one prefill with the tap, detail on) and accumulates it. A probe whose target block is not among the NBlocks buckets is an error.
func (hp *HeadProfiler) Add(ctx context.Context, pr *RetrievalProbe) error {
	if pr.Target < 0 || pr.Target >= pr.NBlocks {
		return fmt.Errorf("HeadProfiler: probe %d target %d of %d blocks", hp.n, pr.Target, pr.NBlocks)
	}
	req := &AttnMassRequest{Detail: true}
	req.Cfg = backend.AttnMassConfig{SegStart: pr.SegStart, SegBucket: pr.SegBucket, NBlocks: pr.NBlocks, QStart: pr.QStart, QEnd: pr.QEnd, NLast: hp.nLast}
	if _, err := hp.mr.MeasureAttnMass(ctx, pr.Tokens, req); err != nil {
		return fmt.Errorf("HeadProfiler: probe %d: %w", hp.n, err)
	}
	if hp.p == nil {
		sig, err := HeadSignature(hp.modelPath, req.Layers)
		if err != nil {
			return err
		}
		hp.p = &HeadProfile{Signature: sig, Model: hp.modelPath, Layers: req.Layers, NLast: hp.nLast, Source: hp.source, Created: time.Now().Format(time.RFC3339)}
		for _, l := range req.Layers {
			hp.top1 = append(hp.top1, make([]float64, l.NHeads))
			hp.mrr = append(hp.mrr, make([]float64, l.NHeads))
			hp.share = append(hp.share, make([]float64, l.NHeads))
		}
	}
	cfg := req.Result.Cfg
	for s, l := range req.Layers {
		if !l.Supported {
			continue
		}
		for h := 0; h < l.NHeads; h++ {
			var sum float64
			m := make([]float64, pr.NBlocks)
			for b := 0; b < pr.NBlocks; b++ {
				m[b] = float64(req.Result.Detail[cfg.DetailIndex(3, s, h, b)])
				sum += m[b]
			}
			if sum <= 0 {
				continue // a head that sees none of the blocks (sliding window) scores 0 on this probe
			}
			rank := 1 // 1 + number of blocks with strictly more mass; a tie counts against the head
			for b := range m {
				if b != pr.Target && m[b] >= m[pr.Target] {
					rank++
				}
			}
			if rank == 1 {
				hp.top1[s][h]++
			}
			hp.mrr[s][h] += 1 / float64(rank)
			hp.share[s][h] += m[pr.Target] / sum
		}
	}
	hp.n++
	return nil
}

// Profile is the profile of the probes added so far (rates over their number); an error when there is none.
func (hp *HeadProfiler) Profile() (*HeadProfile, error) {
	if hp.p == nil || hp.n == 0 {
		return nil, fmt.Errorf("HeadProfiler: no probes")
	}
	out := *hp.p
	n := float64(hp.n)
	norm := func(src [][]float64) [][]float64 {
		dst := make([][]float64, len(src))
		for s := range src {
			dst[s] = make([]float64, len(src[s]))
			for h := range src[s] {
				dst[s][h] = src[s][h] / n
			}
		}
		return dst
	}
	out.Probes, out.Top1, out.MRR, out.Share = hp.n, norm(hp.top1), norm(hp.mrr), norm(hp.share)
	out.Ms = float64(time.Since(hp.t0).Microseconds()) / 1000
	return &out, nil
}

// ProfileRetrievalHeads measures every probe with the tap (detail on, last nLast rows) and returns the profile of the model. modelPath is stored with its signature.
// nLast <= 0: 4. A probe whose target block is not among the NBlocks buckets is an error.
func (mr *ModelRunner) ProfileRetrievalHeads(ctx context.Context, modelPath string, probes []*RetrievalProbe, nLast int, source string, logf func(string, ...any)) (*HeadProfile, error) {
	if len(probes) == 0 {
		return nil, fmt.Errorf("ProfileRetrievalHeads: no probes")
	}
	hp := mr.NewHeadProfiler(modelPath, nLast, source)
	for pi, pr := range probes {
		if err := hp.Add(ctx, pr); err != nil {
			return nil, err
		}
		if logf != nil && (pi+1)%10 == 0 {
			logf("profiled %d/%d probes", pi+1, len(probes))
		}
	}
	return hp.Profile()
}

// SelectOptions chooses how a profile becomes weights.
type SelectOptions struct {
	TopK     int     // keep the TopK best (layer, head) pairs by MRR (0: 16)
	MinMRR   float64 // and drop those below this MRR (0: none)
	PerLayer bool    // weight each used layer equally and split it among its kept heads (the hand-made variant of the Attn report); false: every kept head 1/K
}

// SelectedHead is one (layer slot, head) pair of a selection.
type SelectedHead struct {
	Slot, Head int
	MRR, Top1  float64
}

// Select returns the kept pairs best first. Ties are broken by (slot, head) ascending (a stable order, unlike the layer ranking of the Attn report).
func (p *HeadProfile) Select(o SelectOptions) []SelectedHead {
	if o.TopK <= 0 {
		o.TopK = 16
	}
	var all []SelectedHead
	for s, l := range p.Layers {
		if !l.Supported {
			continue
		}
		for h := 0; h < l.NHeads; h++ {
			all = append(all, SelectedHead{Slot: s, Head: h, MRR: p.MRR[s][h], Top1: p.Top1[s][h]})
		}
	}
	sort.SliceStable(all, func(i, j int) bool {
		if all[i].MRR != all[j].MRR {
			return all[i].MRR > all[j].MRR
		}
		if all[i].Slot != all[j].Slot {
			return all[i].Slot < all[j].Slot
		}
		return all[i].Head < all[j].Head
	})
	var out []SelectedHead
	for _, sh := range all {
		if len(out) >= o.TopK || sh.MRR < o.MinMRR || math.IsNaN(sh.MRR) {
			break
		}
		out = append(out, sh)
	}
	return out
}

// Weights turns a selection into the per-(slot, head) weights of the reduced vector (rows of the head count of the layer; they sum to 1).
func (p *HeadProfile) Weights(sel []SelectedHead, o SelectOptions) [][]float32 {
	w := make([][]float32, len(p.Layers))
	for s, l := range p.Layers {
		w[s] = make([]float32, l.NHeads)
	}
	if len(sel) == 0 {
		return w
	}
	if !o.PerLayer {
		for _, sh := range sel {
			w[sh.Slot][sh.Head] = 1 / float32(len(sel))
		}
		return w
	}
	perLayer := map[int]int{}
	for _, sh := range sel {
		perLayer[sh.Slot]++
	}
	for _, sh := range sel {
		w[sh.Slot][sh.Head] = 1 / float32(len(perLayer)) / float32(perLayer[sh.Slot])
	}
	return w
}

// HeadWeightsFunc adapts weights to AttnMassRequest.HeadWeights.
func HeadWeightsFunc(w [][]float32) func(blocks.AttnMassLayer) []float32 {
	return func(l blocks.AttnMassLayer) []float32 {
		if l.Slot < 0 || l.Slot >= len(w) {
			return nil
		}
		return w[l.Slot]
	}
}
