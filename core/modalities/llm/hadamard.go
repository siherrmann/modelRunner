package llm

import (
	"fmt"
	"sort"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/graph/blocks"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// Hadamard-folded checkpoints (Prism ternary Bonsai). The GGUF metadata "prism.hadamard.*" says every
// listed weight matrix was multiplied offline by a normalized Walsh-Hadamard rotation (one per
// block_size-wide piece of the input dimension, preceded by a +-1 sign vector per input width), so at
// run time the activation feeding those matmuls must be rotated the same way (graph side:
// blocks.ActivationRotation / program.OpHadamard) and the token embedding, which was stored in the
// rotated basis, has to be rotated back after the row lookup. hadamardRuntime holds what the loader
// read from the file plus the device copy of the sign vectors.
type hadamardRuntime struct {
	rot   *blocks.ActivationRotation
	signs backend.DevicePtr
	// invSignsOff: offset of the sign vector (embedding width) applied after the inverse rotation of an embedding row.
	invSignsOff uint32
	// embDim is the width of the inverse-rotated token embedding; 0 when the embedding is stored as it is (a fold of
	// the routed experts only, the ternary Qwen4), so its rows are not rotated back.
	embDim int
}

// loadHadamardRuntime reads the Hadamard fold of a Bonsai-style GGUF (nil when the file is not folded or reader is
// nil), checks that every PQ2_0 weight is listed and the embedding is stored inverse-rotated, and uploads its signs.
func loadHadamardRuntime(reader *gguf.Reader, drv backend.GPUDriver, embDim int) (*hadamardRuntime, error) {
	if reader == nil {
		return nil, nil
	}
	h, err := reader.Hadamard()
	if err != nil || h == nil {
		return nil, err
	}
	offs := make(map[int]uint32, len(h.Widths))
	for off, i := uint32(0), 0; i < len(h.Widths); i++ {
		offs[h.Widths[i]] = off
		off += intconv.To[uint32](h.Widths[i])
	}
	if _, ok := offs[embDim]; !ok {
		return nil, fmt.Errorf("hadamard: no sign vector for the embedding width %d", embDim)
	}
	if !h.InverseEmbed {
		return nil, fmt.Errorf("hadamard: prism.hadamard.inverse_weight_names does not list token_embd.weight (the only supported layout)")
	}
	if len(h.Folded) > 0 {
		var missing []string
		for n, ti := range reader.Tensors() {
			if ti.Type == 142 && n != "token_embd.weight" && !h.Folded[n] {
				missing = append(missing, n)
			}
		}
		if len(missing) > 0 {
			sort.Strings(missing)
			return nil, fmt.Errorf("hadamard: %d PQ2_0 weights are not in prism.hadamard.weight_names (e.g. %s)", len(missing), missing[0])
		}
	}

	rt, err := newHadamardRuntime(h, drv)
	if err != nil {
		return nil, err
	}
	rt.invSignsOff, rt.embDim = offs[embDim], embDim
	if h.GDNVGrouped {
		rt.rot.GroupedV = 1
	}
	return rt, nil
}

// newHadamardRuntime uploads the sign vectors of h (concatenated in h.Widths order) and makes the activation
// rotation over h.Block-wide pieces that reads them.
func newHadamardRuntime(h *formats.Hadamard, drv backend.GPUDriver) (*hadamardRuntime, error) {
	var signs []float32
	offs := make(map[int]uint32, len(h.Widths))
	for _, w := range h.Widths {
		offs[w] = intconv.To[uint32](len(signs))
		signs = append(signs, h.Signs[w]...)
	}
	if len(signs) == 0 {
		return nil, fmt.Errorf("hadamard: no sign vectors")
	}
	buf, err := drv.Alloc(int64(len(signs)) * 4)
	if err != nil {
		return nil, fmt.Errorf("hadamard: alloc signs: %w", err)
	}
	if err := drv.MemcpyH2D(buf, sliceAsBytes(signs)); err != nil {
		_ = drv.Free(buf)
		return nil, fmt.Errorf("hadamard: upload signs: %w", err)
	}
	return &hadamardRuntime{rot: &blocks.ActivationRotation{Block: h.Block, SignOffsets: offs}, signs: buf}, nil
}

// TODO: add comment
func (h *hadamardRuntime) rotation(headDim, numKHeads, numVHeads int) *blocks.ActivationRotation {
	if h == nil {
		return nil
	}
	r := *h.rot
	if r.GroupedV != 0 {
		rep := 1
		if numKHeads > 0 {
			rep = numVHeads / numKHeads
		}
		if rep > 1 {
			r.GroupedV = intconv.To[uint32](headDim) | intconv.To[uint32](numKHeads)<<12 | uint32(rep)<<22
		} else {
			r.GroupedV = 0
		}
	}
	return &r
}

func (h *hadamardRuntime) signsPtr() backend.DevicePtr {
	if h == nil {
		return nil
	}
	return h.signs
}

func (h *hadamardRuntime) close(drv backend.GPUDriver) {
	if h != nil && h.signs != nil && drv != nil {
		_ = drv.Free(h.signs)
		h.signs = nil
	}
}

// record appends the Hadamard transform of `rows` rows of `width` (mode 1: activation rotation before a folded matmul, 2: the
// embedding rows rotated back) to a program. In-place (in == out) is the normal use.
func (h *hadamardRuntime) record(r *backend.Rec, in, out backend.Slot, rows, width int, mode uint32) {
	signsOff := int64(h.rot.SignOffsets[width]) * 4
	signs := h.signs.Offset(signsOff, int64(width)*4)
	block := h.rot.Block
	r.Call("DispatchKernel", "hadamard_transform_kernel",
		[3]uint32{intconv.To[uint32](width / block), intconv.To[uint32](rows), 1}, [3]uint32{256, 1, 1},
		[]backend.Slot{in, out, r.Ext(signs)},
		[]any{intconv.To[uint32](rows), intconv.To[uint32](width), intconv.To[uint32](block), mode, uint32(0)})
}

// recordEmbedRows appends the token-embedding lookup of seqLen rows (plus, for a checkpoint whose embedding is stored
// inverse-rotated, the rotation of the rows back into the original basis) to a program.
func (mr *ModelRunner) recordEmbedRows(r *backend.Rec, out, tokenIDs backend.DevicePtr, seqLen, embDim int, scale float32) {
	r.Call("BatchEmbeddingLookup", r.Ext(mr.tokenEmbdPtr), r.Ext(out), r.Ext(tokenIDs), seqLen, embDim, mr.tokenEmbdQuantType, scale)
	if mr.hadamard != nil && mr.hadamard.embDim > 0 {
		o := r.Ext(out)
		mr.hadamard.record(r, o, o, seqLen, embDim, 2)
	}
}

// recordRotateHeadInput appends the input rotation of a PQ2_0 LM head of a Hadamard-folded checkpoint (nothing otherwise).
func (mr *ModelRunner) recordRotateHeadInput(r *backend.Rec, buf backend.DevicePtr, rows, embDim int) {
	if mr.hadamard == nil || mr.lmHeadQuantType != backend.QUANT_PQ_2_0 {
		return
	}
	b := r.Ext(buf)
	mr.hadamard.record(r, b, b, rows, embDim, 1)
}
