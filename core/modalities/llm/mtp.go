package llm

import (
	"fmt"
	"os"
	"path/filepath"

	"github.com/siherrmann/gpuer/backend"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/modalities/llm/graphs"
)

// mtp.go: drafts from the model's own multi-token-prediction head, a layer behind the trunk that was trained to guess the tokens after the next one.
//
// At position p the head joins the trunk's output there with the token at p+1 and predicts the one at p+2; from its own output it goes on. Its
// attention needs K/V for every earlier position, so each prefill tile and each decode round also runs the head's first steps up to the K/V
// (remember). A round then drafts token by token for all rows at once and the trunk verifies the drafts in one tile like any other (speculate.go).

const (
	mtpWindow = 3 // tokens per draft, the depth such heads are trained for
	// A draft ends in front of the token with which it holds as a whole less often than this by the head's own probabilities: a further row in the
	// verify tile also needs experts of its own.
	mtpConfidence = 0.7
)

// draftHeadBeside is the file with the draft head of a model that lies next to it, "" if there is none or no graph for it.
func draftHeadBeside(modelPath string, r *gguf.Reader) string {
	path := filepath.Join(filepath.Dir(modelPath), "mtp-"+filepath.Base(modelPath))
	if arch, _ := r.GetMetadataString("general.architecture"); arch != formats.ArchNemoChonk {
		return ""
	}
	if _, err := os.Stat(path); err != nil {
		return ""
	}
	return path
}

// mtpOn reports whether the runner drafts with the draft head of its model.
func (mr *ModelRunner) mtpOn() bool {
	return mr.DraftHead && !mr.brainOn() && !mr.EnableJacobi && mr.Extractor.GetModelConfig().DraftLayers > 0
}

// mtpProposer hands a row the draft that mtpHead.draft made for it.
type mtpProposer struct{ next []int32 }

func (p *mtpProposer) draft(_ int32, W int) []int32 {
	d := p.next[:min(W, len(p.next))]
	p.next = nil
	return d
}

func (p *mtpProposer) advance([]int32, int, []int32, int, int) bool { return false } // speculateCost.go decides

func (p *mtpProposer) observe([]int32) {}

// mtpHead runs the draft head within one GenerateBatched call.
type mtpHead struct {
	mr         *ModelRunner
	ctx        backend.DriverContext
	shape      func(nb, t int, sparse bool) graphs.NemoChonkConfig
	layer      int // the block of the head
	hiddenDim  int
	sparseFrom int // see denseAttentionRange
	vocab      int

	hidden     backend.DevicePtr // [slots, H]: the trunk's output at the position in front of each row's last token
	ids        backend.DevicePtr // token ids of one dispatch
	logits     backend.DevicePtr // [slots, vocab]
	topP, topI backend.DevicePtr // [slots]
	valid      []bool            // rows with something in hidden

	// embed records the lookup of rows embeddings; run executes a program over nb rows of t positions from slot lo on.
	embed func(out, ids backend.DevicePtr, rows int) error
	run   func(pieces []programPiece, lo, nb, t int, pos []int32) error

	programs map[mtpShape]mtpProgram
	heads    *backend.ProgramCache[int]
}

type mtpShape struct {
	nb, t            int
	remember, sparse bool
}

type mtpProgram struct {
	pieces  []programPiece
	scratch graphs.NemoChonkDraftScratch
}

// newMTPHead allocates the buffers of the head for a call with the given number of slots and rows per dispatch.
func newMTPHead(h mtpHead, slots, rows int, own func(backend.DevicePtr) backend.DevicePtr) (*mtpHead, error) {
	for _, b := range []struct {
		dst    *backend.DevicePtr
		values int
	}{{&h.hidden, slots * h.hiddenDim}, {&h.ids, max(rows, slots)}, {&h.topP, slots}, {&h.topI, slots}} {
		p, err := h.ctx.Driver.Alloc(int64(b.values) * 4)
		if err != nil || p == nil {
			return nil, fmt.Errorf("draft head: alloc %d values: %w", b.values, err)
		}
		*b.dst = own(p)
	}
	h.valid, h.programs, h.heads = make([]bool, slots), map[mtpShape]mtpProgram{}, backend.NewProgramCache[int](nil)
	return &h, nil
}

// release frees the recorded programs.
func (h *mtpHead) release() {
	if h != nil {
		h.heads.Release()
	}
}

// program builds the program of a dispatch shape once.
func (h *mtpHead) program(sh mtpShape) (mtpProgram, error) {
	if p, ok := h.programs[sh]; ok {
		return p, nil
	}
	mr, cfg := h.mr, h.shape(sh.nb, sh.t, sh.sparse)
	p := mtpProgram{scratch: graphs.CreateNemoChonkDraftScratch(cfg, sh.remember)}
	base := graphs.LayerBase(mr.residentLayers, mr.layerLogicalOffset, h.layer)
	prog, err := graphs.NemoChonkDraft(gprogram.NewProgramBuilder(), cfg, p.scratch, mr.layouts[h.layer], base, h.layer, sh.remember).Build()
	if err != nil {
		return p, fmt.Errorf("draft head: %w", err)
	}
	if p.pieces, err = mr.experts.splitRoutes(prog); err != nil {
		return p, fmt.Errorf("draft head: %w", err)
	}
	h.programs[sh] = p
	return p, nil
}

// at is the activation pool from a float offset on.
func (h *mtpHead) at(floats uint64, rows int) backend.DevicePtr {
	return h.mr.actPool.Offset(intconv.To[int64](floats)*4, int64(rows*h.hiddenDim)*4)
}

// lookup writes the embeddings of ids to the activation pool.
func (h *mtpHead) lookup(ids []int32, to uint64) error {
	if err := h.ctx.Driver.MemcpyH2D(h.ids, sliceAsBytes(ids)); err != nil {
		return fmt.Errorf("draft head: upload tokens: %w", err)
	}
	return h.embed(h.at(to, len(ids)), h.ids, len(ids))
}

// remember fills in the K/V of the head for the rows of the trunk's tile that ran last, whose output is still in the activation pool. next is the
// token behind each row; place puts image embeddings over those of their placeholders. Rows with a negative position are left out.
func (h *mtpHead) remember(lo, nb, t int, pos, next []int32, place func(to uint64) error) error {
	p, err := h.program(mtpShape{nb: nb, t: t, remember: true})
	if err != nil {
		return err
	}
	if err := h.lookup(next[:nb*t], p.scratch.Next); err != nil {
		return err
	}
	if err := place(p.scratch.Next); err != nil {
		return err
	}
	return h.run(p.pieces, lo, nb, t, pos[:nb*t])
}

// keep notes the trunk's output of a row of its last tile as where the drafts of slot s start.
func (h *mtpHead) keep(s, row int) error {
	n := int64(h.hiddenDim) * 4
	h.valid[s] = true
	return h.ctx.Driver.MemcpyD2D(h.hidden, int64(s)*n, h.mr.actPool, int64(row)*n, n)
}

// move brings what is known of slot from to slot to.
func (h *mtpHead) move(to, from int) error {
	n := int64(h.hiddenDim) * 4
	h.valid[to], h.valid[from] = h.valid[from], false
	return h.ctx.Driver.MemcpyD2D(h.hidden, int64(to)*n, h.hidden, int64(from)*n, n)
}

// draft guesses up to w tokens for each of the first len(cur) slots for which want holds. cur is their last token, pos its position.
func (h *mtpHead) draft(w int, cur, pos []int32, want func(s int) bool) ([][]int32, error) {
	n, driver := len(cur), h.ctx.Driver
	drafts, on, hold := make([][]int32, n), make([]bool, n), make([]float32, n)
	ids, at := append([]int32(nil), cur...), make([]int32, n)
	left := 0
	for s := range on {
		if on[s] = h.valid[s] && want(s); on[s] {
			hold[s] = 1
			left++
		}
	}
	if left == 0 {
		return drafts, nil
	}
	if err := driver.MemcpyD2D(h.mr.actPool, 0, h.hidden, 0, int64(n*h.hiddenDim)*4); err != nil {
		return nil, fmt.Errorf("draft head: %w", err)
	}
	prob, best := make([]float32, n), make([]int32, n)
	for k := 0; k < w && left > 0; k++ {
		last := int32(0)
		for s := range at {
			if at[s] = -1; on[s] {
				at[s] = pos[s] - 1 + int32(k)
				last = max(last, at[s])
			}
		}
		p, err := h.program(mtpShape{nb: n, t: 1, sparse: int(last) >= h.sparseFrom})
		if err != nil {
			return nil, err
		}
		if err := h.lookup(ids, p.scratch.Next); err != nil {
			return nil, err
		}
		if err := h.run(p.pieces, 0, n, 1, at); err != nil {
			return nil, err
		}
		if err := h.choose(n, prob, best); err != nil {
			return nil, err
		}
		for s := range on {
			if !on[s] {
				continue
			}
			if hold[s] *= prob[s]; !(hold[s] >= mtpConfidence) || best[s] < 0 || int(best[s]) >= h.vocab {
				on[s] = false
				left--
				continue
			}
			drafts[s], ids[s] = append(drafts[s], best[s]), best[s]
		}
	}
	return drafts, nil
}

// choose reads the likeliest token of each of n rows of the head's output and its probability.
func (h *mtpHead) choose(n int, prob []float32, best []int32) error {
	mr, driver := h.mr, h.ctx.Driver
	p, err := h.heads.GetOr(n, func() (*backend.Program, error) {
		r := backend.NewRec(mr.Gpuer.Engine, h.ctx)
		r.Call("QuantizedMatMul", r.Ext(h.at(0, n)), r.Ext(mr.lmHeadPtr), r.Ext(h.logits), n, h.vocab, h.hiddenDim, false, false, mr.lmHeadQuantType)
		r.Call("Softmax", r.Ext(h.logits), r.Ext(h.logits), n, h.vocab, float32(1))
		r.Call("GPUTopKBatch", r.Ext(h.logits), r.Ext(h.topP), r.Ext(h.topI), 1, h.vocab, n)
		return r.Build(nil)
	})
	if err != nil {
		return fmt.Errorf("draft head: %w", err)
	}
	if err := p.Launch(); err != nil {
		return fmt.Errorf("draft head: %w", err)
	}
	if err := driver.CommitDeferred(h.ctx.Stream); err != nil {
		return err
	}
	if err := driver.SynchronizeDevice(); err != nil {
		return err
	}
	if err := driver.MemcpyD2H(sliceAsBytes(prob), h.topP); err != nil {
		return fmt.Errorf("draft head: %w", err)
	}
	return driver.MemcpyD2H(sliceAsBytes(best), h.topI)
}
