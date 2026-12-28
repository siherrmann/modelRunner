package llm

import (
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/graph/kvlayout"
)

const (
	AUTO_VRAM_MARGIN        int64 = 800 << 20 // TODO: add info
	AUTO_VRAM_SCRATCH_BYTES int64 = 512 << 20 // TODO: add info
)

// autoVRAMMargin is the slice of free device memory the automatic residence plan
// leaves untouched. Windows/WDDM silently demotes allocations to system memory once
// a process's working set exceeds what is free; on a 16 GB card decode drops ~1.6x
// as soon as the total footprint (layers + KV + slots + scratch) gets within
// ~0.6 GB of the free memory, so plan against free minus this margin.

// autoVRAMScratchBytes covers what is allocated on top of the weights and the KV
// pool: recurrent-state pools, the runtime-state buffer, activation pools and the
// prefill scratch (measured ~0.35 GB on Qwen3.5-27B, rounded up).

// TODO: add comment
func estimateKVPoolBytes(fam family, cfg formats.ModelConfig, requested int, budget int64, kvQuantMode string) int64 {
	return estimateKVPoolBytesBatch(fam, cfg, requested, budget, kvQuantMode, 1)
}

// estimateKVPoolBytesBatch is estimateKVPoolBytes for batch sequences sharing the pool.
func estimateKVPoolBytesBatch(fam family, cfg formats.ModelConfig, requested int, budget int64, kvQuantMode string, batch int) int64 {
	batch = max(batch, 1)
	nKVHeads := int(cfg.KVHeadCount)
	if nKVHeads <= 0 {
		nKVHeads = int(cfg.HeadCount)
	}
	headDim := int(cfg.HeadDim)
	if headDim <= 0 {
		headDim = 256
	}
	spec := kvSpecFor(fam, cfg, nKVHeads, headDim, batch)
	slots, _, err := ResolveContextSlots(cfg, requested, budget, spec, kvBytesPerFP32Byte(kvQuantMode))
	if err != nil {
		return budget
	}
	spec.Slots = int(slots)
	return int64(float64(kvlayout.Build(spec).BytesFP32()) * kvBytesPerFP32Byte(kvQuantMode))
}

// KVPoolBytes is the device memory the KV pool of this runner takes for batch sequences: the context it will run with (RequestedContextLength, else the largest the budget
// affords) times batch, in the pool's format -- never more than the KV budget, which is only the ceiling, and nothing for a cache that lives elsewhere (KVOffload).
// The VRAM plan reserves this, not the ceiling.
func (mr *ModelRunner) KVPoolBytes(batch int) int64 {
	if mr == nil || mr.Extractor == nil || mr.KVOffload != core.KV_OFFLOAD_NONE {
		return 0
	}
	return estimateKVPoolBytesBatch(mr.family(), mr.Extractor.GetModelConfig(), mr.RequestedContextLength, mr.KVBudgetBytes, mr.kvQuantMode, batch)
}
