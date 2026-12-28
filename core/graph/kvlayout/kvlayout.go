// Package kvlayout computes KV-cache addressing for one model.
//
// Every architecture in this repo used to carry its own copy of the same
// prefix-sum arithmetic (graphs.LlamaKVLayout, graphs.Gemma4ABatchedKVLayout,
// graphs.Gemma4EKVLayout, graphs.Qwen35FullAttnKVLayout), each with its own
// hardcoded 4096-slot constant. They differed on exactly two axes -- whether
// the per-layer head dim is uniform, and whether every layer has a KV cache at
// all -- so this package expresses both as optional callbacks on one Spec and
// the four architectures become Spec constructors.
//
// That consolidation is what makes a real context ceiling possible: Slots is a
// field here rather than four independent constants, so one resolved value can
// thread through the layout AND through gprogram.VMRuntimeState.MaxSeqLen,
// which is what the GPU actually indexes with. The shaders were never the
// limit -- gpuer's mg_kv_cache_slot_offset takes maxSeqLen as a runtime scalar
// and computes (h*maxSeqLen + pos)*headDim + d -- so Slots must match on both
// sides or writes land in the wrong layer's region.
package kvlayout

import "github.com/siherrmann/modelrunner/core/intconv"

// Spec describes how one model's KV cache should be laid out.
//
// The zero value is not useful: Slots, NumLayers and (unless the *For
// callbacks are set) NumKVHeads and HeadDim must all be positive.
type Spec struct {
	// Slots is the per-sequence position count -- the real context ceiling.
	// A position >= Slots cannot be stored: gpuer's KV-store shader treats it
	// as a no-op for non-circular (non-sliding-window) layers, so callers must
	// refuse or clamp such a request rather than let it through.
	Slots int

	// NumLayers is the model's block count. Layers without a KV cache (see
	// HasKV) still count here; they simply get no region.
	NumLayers int

	// Batch is the number of concurrently decoded sequences. Values < 1 are
	// treated as 1.
	Batch int

	// NumKVHeads / HeadDim are the uniform shape, used for every layer unless
	// the matching callback overrides them.
	NumKVHeads int
	HeadDim    int

	// KVHeadsFor / HeadDimFor return layer j's shape. nil means uniform.
	// Gemma-4 E uses HeadDimFor: its global-attention layers (every 6th on E4B,
	// every 5th on E2B) carry a 512-wide KV head where the sliding-window layers
	// carry 256, and
	// reserving the maximum for every layer wasted ~3.4x on E4B.
	KVHeadsFor func(layer int) int
	HeadDimFor func(layer int) int

	// HasKV reports whether layer j stores KV at all. nil means every layer
	// does. Qwen3.5's hybrid stack uses this: its ~3-in-4 Gated-DeltaNet
	// layers carry recurrent state instead of a KV cache, and skipping them
	// entirely keeps the remaining regions compactly indexed.
	HasKV func(layer int) bool

	// WindowFor returns layer j's sliding-window span, 0 for a full-attention
	// layer. nil means every layer is full attention. A windowed layer does not
	// need Slots positions: it keeps a ring of RingSlots(Slots, window) per head
	// (see RingSlots), which is what makes a long context cheap on a model where
	// most layers are windowed.
	WindowFor func(layer int) int
}

// RING_SLACK_SLOTS is how many positions a windowed layer's ring holds beyond its
// window. The slack carries two guarantees: one prefill dispatch may store up to
// 512 positions of a row before any of them is read, so the ring has to hold the
// window plus that tile, and a cached sequence can be cut back by up to the slack
// without losing the window of the position it resumes from (a longer cut-back
// has to be prefilled again, see the runner's prefix cache).
const RING_SLACK_SLOTS = 1024

// RING_ALIGN_SLOTS keeps a ring a multiple of the widest tile the attention
// kernels walk the cache in.
const RING_ALIGN_SLOTS = 64

// RingSlots is the number of positions per head a layer with the given window
// keeps when the context ceiling is slots. A full-attention layer (window <= 0)
// and a window whose ring would not be shorter than the context keep every slot.
func RingSlots(slots, window int) int {
	if window <= 0 {
		return slots
	}
	r := window + RING_SLACK_SLOTS
	r = (r + RING_ALIGN_SLOTS - 1) / RING_ALIGN_SLOTS * RING_ALIGN_SLOTS
	if r >= slots {
		return slots
	}
	return r
}

// Layout is the resolved addressing for one Spec.
//
// Float offsets, not bytes. Sequence s, layer j:
//
//	K plane: s*PerSeqFloats + KOffsets[j]
//	V plane: s*PerSeqFloats + TotalKFloats + KOffsets[j]
//
// which is what VOffset returns for the second line.
type Layout struct {
	// KOffsets is indexed by layer and is len(NumLayers). Layers without a KV
	// cache hold 0; use Has to tell those apart from layer 0's real offset.
	KOffsets []uint64

	// KOffsetMap holds only the layers that actually have a region. Kept
	// alongside KOffsets because Qwen3.5's builder addresses layers sparsely
	// and a dense slice cannot distinguish "no region" from "offset 0".
	KOffsetMap map[int]uint64

	// TotalKFloats is the size of one sequence's K plane. The V plane is the
	// same size and starts immediately after it.
	TotalKFloats uint64

	// PerSeqFloats is 2*TotalKFloats: one sequence's whole K+V region, which
	// is contiguous so a finished sequence's slot can be recycled wholesale.
	PerSeqFloats uint64

	// TotalFloats is PerSeqFloats * Batch -- the whole pool.
	TotalFloats uint64

	// SlotsOf is the positions per head of each layer's region (len NumLayers):
	// Slots for a full-attention layer, the ring length for a windowed one.
	SlotsOf []int

	// HeadsOf and DimOf are each layer's KV head count and head dim (len NumLayers;
	// 0 for layers without a KV cache).
	HeadsOf []int
	DimOf   []int

	// Slots echoes Spec.Slots. Callers must pass this same value as
	// gprogram.VMRuntimeState.MaxSeqLen; the shader's stride depends on it.
	Slots int

	has []bool
}

// TODO: add comment
func Build(s Spec) Layout {
	n := s.NumLayers
	if n < 0 {
		n = 0
	}
	batch := s.Batch
	if batch < 1 {
		batch = 1
	}
	slots := s.Slots
	if slots < 0 {
		slots = 0
	}

	l := Layout{
		KOffsets:   make([]uint64, n),
		KOffsetMap: make(map[int]uint64, n),
		SlotsOf:    make([]int, n),
		HeadsOf:    make([]int, n),
		DimOf:      make([]int, n),
		Slots:      slots,
		has:        make([]bool, n),
	}

	var acc uint64
	for j := 0; j < n; j++ {
		if s.HasKV != nil && !s.HasKV(j) {
			continue
		}
		heads := s.NumKVHeads
		if s.KVHeadsFor != nil {
			heads = s.KVHeadsFor(j)
		}
		dim := s.HeadDim
		if s.HeadDimFor != nil {
			dim = s.HeadDimFor(j)
		}
		if heads < 0 {
			heads = 0
		}
		if dim < 0 {
			dim = 0
		}

		layerSlots := slots
		if s.WindowFor != nil {
			layerSlots = RingSlots(slots, s.WindowFor(j))
		}

		l.KOffsets[j] = acc
		l.KOffsetMap[j] = acc
		l.SlotsOf[j] = layerSlots
		l.HeadsOf[j] = heads
		l.DimOf[j] = dim
		l.has[j] = true
		acc += uint64(layerSlots) * uint64(heads) * uint64(dim)
	}

	l.TotalKFloats = acc
	l.PerSeqFloats = 2 * acc
	l.TotalFloats = l.PerSeqFloats * uint64(batch)
	return l
}

// TODO: add comment
func (l Layout) Has(layer int) bool {
	if layer < 0 || layer >= len(l.has) {
		return false
	}
	return l.has[layer]
}

// RingOf is the ring length a kernel must be given for layer's region: the
// layer's slots when it is shorter than the context, 0 (linear: slot = position,
// head stride = the context ceiling) when it is not.
func (l Layout) RingOf(layer int) int {
	if layer < 0 || layer >= len(l.SlotsOf) || !l.has[layer] || l.SlotsOf[layer] >= l.Slots {
		return 0
	}
	return l.SlotsOf[layer]
}

// TODO: add comment
func (l Layout) KOffset(layer int) uint64 {
	if layer < 0 || layer >= len(l.KOffsets) {
		return 0
	}
	return l.KOffsets[layer]
}

// TODO: add comment
func (l Layout) VOffset(layer int) uint64 {
	return l.TotalKFloats + l.KOffset(layer)
}

// TODO: add comment
func (l Layout) BytesFP32() int64 {
	return intconv.To[int64](l.TotalFloats) * 4
}

// TODO: add comment
func (l Layout) PerSeqBytesFP32() int64 {
	return intconv.To[int64](l.PerSeqFloats) * 4
}
