package llm

import (
	"fmt"

	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/graph/kvlayout"
	"github.com/siherrmann/modelrunner/core/modalities/llm/graphs"
)

const (
	MIN_CONTEXT_SLOTS             = 512       // positions of the smallest context, see MinContextSlots
	DISK_KV_BUDGET_BYTES    int64 = 128 << 30 // most the KV cache may take in a scratch file, see DiskKVBudget
	DEFAULT_KV_BUDGET_BYTES int64 = 2 << 30   // what the KV cache may take in memory when nothing else is asked for
)

// MinContextSlots is the smallest context this engine will configure. Below
// this a chat template's own system prompt does not fit, so a budget that
// cannot afford it is an error rather than a clamp.

// DiskKVBudgetBytes is the budget used when the KV cache is backed by a
// scratch file (--kv-offload disk) rather than device memory.
//
// The point of the file backing is that the cache no longer has to fit in
// memory: the resident footprint is whatever the OS page cache keeps, and the
// real ceiling is disk. So the budget that normally caps context length stops
// being the binding constraint, and the model's own reported context length
// takes over. 128 GiB is a stand-in for "not the limiting factor" — large
// enough that rule 3 in ResolveContextSlots never wins, small enough to still
// catch an absurd request before it tries to create the file.

// maxBufferReporter is the optional driver capability that reports the largest
// single device buffer it can create. Detected by type assertion so backends
// without the notion need no stub.
type maxBufferReporter interface{ MaxBufferBytes() int64 }

// TODO: add comment
func DiskKVBudget(drv any, scratchDir string) int64 {
	budget := DISK_KV_BUDGET_BYTES
	if r, ok := drv.(maxBufferReporter); ok {
		if n := r.MaxBufferBytes(); n > 0 && n < budget {
			budget = n
		}
	}
	if avail := gkvcache.AvailableBytesFor(scratchDir); avail > 0 {
		if usable := avail - avail/20; usable < budget {
			budget = usable
		}
	}
	return budget
}

// DefaultKVBudgetBytes is the fallback per-load KV-cache budget used when the
// caller sets no explicit context length and no GPU limit is known: 2 GiB,
// which affords roughly 4096 fp32 slots for a Gemma-4 E4B-shaped model or
// ~4x that with q8_0 KV. It is deliberately conservative -- the KV pool
// competes with the resident weights for the same VRAM.

// TODO: add comment
func ResolveContextSlots(cfg formats.ModelConfig, requested int, budgetBytes int64, spec kvlayout.Spec, kvBytesPerFP32Byte float64) (graphs.KVSlots, string, error) {
	if kvBytesPerFP32Byte <= 0 {
		kvBytesPerFP32Byte = 1.0
	}
	if budgetBytes <= 0 {
		budgetBytes = DEFAULT_KV_BUDGET_BYTES
	}

	modelMax := int(cfg.ContextLength)
	if modelMax <= 0 {
		modelMax = int(graphs.DEFAULT_KV_SLOTS)
	}

	bytesAt := func(n int) int64 {
		s := spec
		s.Slots = n
		return int64(float64(kvlayout.Build(s).BytesFP32()) * kvBytesPerFP32Byte)
	}

	if requested > 0 {
		if requested < MIN_CONTEXT_SLOTS {
			return 0, "", fmt.Errorf("requested context length %d is below the %d-token minimum this engine supports", requested, MIN_CONTEXT_SLOTS)
		}
		if requested > modelMax {
			return 0, "", fmt.Errorf("requested context length %d exceeds what this checkpoint reports it was trained for (%d) -- raising it past the model's own limit produces degraded output, not more context", requested, modelMax)
		}
		if need := bytesAt(requested); need > budgetBytes {
			return 0, "", fmt.Errorf("requested context length %d needs %.2f GB of KV cache but the budget is %.2f GB -- lower --context-length, raise --gpu-limit, choose a 4-bit --kv-quant, or move the cache out of device memory with --kv-offload ram or disk",
				requested, float64(need)/(1<<30), float64(budgetBytes)/(1<<30))
		}
		why := fmt.Sprintf("%d (explicitly requested; model supports %d, KV cache %.2f GB)", requested, modelMax, float64(bytesAt(requested))/(1<<30))
		return graphs.KVSlots(requested), why, nil
	}

	n := 1
	for n*2 <= modelMax {
		n *= 2
	}
	for n >= MIN_CONTEXT_SLOTS && bytesAt(n) > budgetBytes {
		n /= 2
	}
	if n < MIN_CONTEXT_SLOTS {
		return 0, "", fmt.Errorf("even the %d-token minimum context needs %.2f GB of KV cache, over the %.2f GB budget -- raise --gpu-limit choose a 4-bit --kv-quant, or move the cache out of device memory with --kv-offload ram or disk",
			MIN_CONTEXT_SLOTS, float64(bytesAt(MIN_CONTEXT_SLOTS))/(1<<30), float64(budgetBytes)/(1<<30))
	}
	got := bytesAt(n)
	if n >= modelMax {
		return graphs.KVSlots(n), fmt.Sprintf("%d (the model's full reported context; KV cache %.2f GB of %.2f GB budget)", n, float64(got)/(1<<30), float64(budgetBytes)/(1<<30)), nil
	}
	return graphs.KVSlots(n), fmt.Sprintf("%d (capped by the %.2f GB KV budget, using %.2f GB; model supports %d -- raise --gpu-limit or use --kv-offload ram or disk for more)",
		n, float64(budgetBytes)/(1<<30), float64(got)/(1<<30), modelMax), nil
}

// kvSpecFor describes the KV pool of a model without its slot count.
func kvSpecFor(fam family, cfg formats.ModelConfig, nKVHeads, headDim, batch int) kvlayout.Spec {
	spec := kvlayout.Spec{NumLayers: cfg.Trunk(), Batch: batch, NumKVHeads: nKVHeads, HeadDim: headDim}
	// The window of each layer has to be the one the graph of that architecture
	// builds its attention with, or the budget and the real pool disagree.
	switch fam.stack {
	case STACK_INKLING:
		// one region per layer visit (looped layers run several times), windowed slots keep a ring
		ic := inklingGraphConfig(cfg)
		phys := ic.SlotPhys()
		spec.NumLayers = len(phys)
		spec.WindowFor = func(slot int) int {
			if p := phys[slot]; p < len(cfg.LayerIsSWA) && cfg.LayerIsSWA[p] {
				return int(cfg.SlidingWindow)
			}
			return 0
		}
	case STACK_GEMMA_4_E:
		spec.HeadDim = 0
		spec.HeadDimFor = graphs.Gemma4ELayerHeadDim(cfg.LayerIsSWA, headDim)
		spec.WindowFor = graphs.Gemma4EWindowFor(cfg.LayerIsSWA, int(cfg.SlidingWindow))
	case STACK_GEMMA_4_A:
		spec.WindowFor = graphs.Gemma4EWindowFor(cfg.LayerIsSWA, int(cfg.SlidingWindow))
	case STACK_QWEN_4:
		spec = graphs.Qwen4KVSpec(qwen4GraphConfig(cfg), 0, batch)
	case STACK_NEMO_CHONK:
		spec = graphs.NemoChonkKVSpec(nemoChonkGraphConfig(cfg), 0, batch)
	case STACK_QWEN_35:
		isLinear := cfg.LayerIsLinearAttn
		spec.NumLayers = len(isLinear)
		spec.HasKV = func(l int) bool { return !isLinear[l] }
	default:
		spec.WindowFor = graphs.SlidingWindowFor(cfg.LayerIsSWA, int(cfg.SlidingWindow))
	}
	return spec
}

// kvSpecAt is spec with its slot count.
func kvSpecAt(spec kvlayout.Spec, slots graphs.KVSlots) kvlayout.Spec {
	spec.Slots = int(slots)
	return spec
}

// ringSlackOf is kvlayout.RING_SLACK_SLOTS when some layer of the spec keeps only
// a ring of its K/V at this context ceiling, 0 when every layer keeps every position.
func ringSlackOf(spec kvlayout.Spec, slots graphs.KVSlots) int {
	l := kvlayout.Build(kvSpecAt(spec, slots))
	for j := 0; j < spec.NumLayers; j++ {
		if l.RingOf(j) > 0 {
			return kvlayout.RING_SLACK_SLOTS
		}
	}
	return 0
}

// TODO: add comment
func (mr *ModelRunner) ContextSlots() (graphs.KVSlots, string, error) {
	return mr.ContextSlotsForBatch(1)
}

// TODO: add comment
func (mr *ModelRunner) ContextSlotsForBatch(batch int) (graphs.KVSlots, string, error) {
	if mr == nil || mr.Extractor == nil {
		return 0, "", fmt.Errorf("ContextSlotsForBatch: runner has no model loaded")
	}
	if batch < 1 {
		batch = 1
	}
	cfg := mr.Extractor.GetModelConfig()
	nKVHeads := int(cfg.KVHeadCount)
	if nKVHeads <= 0 {
		nKVHeads = int(cfg.HeadCount)
	}
	headDim := int(cfg.HeadDim)
	if headDim <= 0 {
		headDim = 256
	}
	if mr.kvCacheSeqs > 0 {
		// Prefix caching fixes the pool geometry: every sequence gets the same
		// slots whatever this call's batch size, which is budget / kvCacheSeqs.
		batch = mr.kvCacheSeqs
	}
	spec := kvSpecFor(mr.family(), cfg, nKVHeads, headDim, batch)
	return ResolveContextSlots(cfg, mr.RequestedContextLength, mr.KVBudgetBytes, spec, kvBytesPerFP32Byte(mr.kvQuantMode))
}

// TODO: add comment
func kvBytesPerFP32Byte(kvQuantMode string) float64 {
	switch kvQuantMode {
	case "q8_0":
		return 36.0 / 128.0
	case "q4_1":
		return 24.0 / 128.0
	}
	return 1.0
}
