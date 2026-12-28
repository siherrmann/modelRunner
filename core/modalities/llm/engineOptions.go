package llm

import (
	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core"
)

// RunnerOptions is the option set of NewModelRunner. The zero value is valid:
// the weights as stored, q8_0 KV, background QoS, auto context length.
type RunnerOptions struct {
	Platform   gpuer.Platform
	GPULimitMB int
	// MinimalFloor loads the model at the smallest residency floor the planner
	// accepts (fixed cost + 2 stream slots + 3 resident layers), whatever its
	// layer size, ignoring GPULimitMB. For models that are loaded but parked:
	// the floor is then the least VRAM a loaded model can hold, and promotion
	// (see Promote) brings it up when it becomes the active one.
	MinimalFloor   bool
	Verbose        bool
	OffloadStorage core.OffloadStorage
	PinnedRatio    float64
	// WeightQuant is the format of all weights, routed experts included (weightQuant.go). Empty keeps every weight as the checkpoint stores it; only
	// experts move to smaller formats if they do not fit into the memory the GPU can read, which "native" forbids. "q8_0", "q6_k", "q4_1" or "q4_k"
	// converts every weight that gets smaller by it: less memory and more speed for less accuracy.
	// KVQuant is the KV-cache format: "q8_0" (the default when empty), "q4_0"/"q4_1",
	// or "fp32". See resolveKVQuantMode for fallbacks.
	WeightQuant string
	KVQuant     string
	// Experts is where the routed experts of a mixture-of-experts model are kept.
	Experts ExpertOptions
	QoS     backend.GPUQoS

	// BlockDiffusion is how a block-diffusion checkpoint (formats.ModelConfig.BlockDiffusion) is decoded; it is
	// required for one and an error for any other checkpoint.
	BlockDiffusion BlockDiffusionOptions

	// DraftHeadPath is a GGUF file with the multi-token-prediction head of the model. The head is loaded as one more layer and drafts for
	// speculative decoding (mtp.go). "auto" takes the file "mtp-<file name of the model>" next to the model if there is one and its head can run.
	DraftHeadPath string

	// ContextLength is the requested per-sequence context ceiling in tokens.
	// 0 means auto. An explicit value that the checkpoint or the KV budget
	// cannot support is an error at load, not a silent clamp.
	ContextLength int
	// ImageLongSide is the longest side in pixels a tower that takes images of any size reads them at (Qwen2.5-VL,
	// olmOCR-2); 0 takes the size the tower recommends. More pixels read smaller print and take more tokens.
	ImageLongSide int

	// LoRARank > 0 compiles a low-rank adapter branch of this rank into the model's programs and
	// allocates the adapter pool (about rank x (in+out) floats per projection, fp32). Adapters of
	// exactly this rank can then be installed, replaced and cleared at runtime without recompiling
	// (ModelRunner.SetAdapter). 0 (the default) loads the model with no adapter branch at all: the
	// programs, memory and speed are exactly what they were before LoRA support existed.
	LoRARank int
	// LoRATargets limits the projections that carry the adapter branch to those whose role name
	// contains one of these strings ("attn_q", "ffn_down", ...; the same substring rule the trainer
	// uses for its -targets). Every unlisted projection runs exactly as without LoRA, so a short list
	// keeps most of the speed. Empty means every projection in LoRARoles.
	LoRATargets []string
	// LoRAMinLayer is the first layer that carries the adapter branch (the trainer's -min-layer):
	// lower layers run exactly as without LoRA. 0 means every layer.
	LoRAMinLayer int
	// KVBudgetBytes caps the KV cache pool. 0 derives one from GPULimitMB.
	KVBudgetBytes int64
	// KVOffload is where the KV cache lives: device memory (default), host memory or a mapped file. A place the device cannot use fails the load.
	KVOffload core.KVOffload
	// KVCacheSeqs > 0 turns on prefix caching: the KV pool is split into this many
	// fixed regions (sequences) and each remembers the tokens it holds, so a call
	// whose prompt extends an earlier one prefills only the new tokens (see
	// prefixcache.go). It must be >= the largest batch the caller dispatches. The
	// price is that the per-sequence context is fixed at budget / KVCacheSeqs
	// instead of budget / (this call's batch size). 0 (the default) keeps the
	// stateless behaviour.
	KVCacheSeqs int
	// ParkedKV, when set, is restored into the KV pool on the first call: the host
	// copy ModelRunner.ParkKV took from an earlier runner of this same model, so a
	// conversation that switched away and back keeps its cached prefix. Ignored if
	// the pool shape differs.
	ParkedKV *ParkedKV

	// ChunkStoreDir, when set, opens a persistent content-addressed KV chunk store there
	// (gpuer/core/engine/kvcache/chunkstore): the KV of every finished prefill is written behind to NVMe and a
	// later call -- in this process or a new one -- whose prompt shares a prefix loads it
	// instead of prefilling it (see chunkstore_integration.go). It turns prefix caching on
	// with one region (KVCacheSeqs 1) unless KVCacheSeqs is set.
	ChunkStoreDir string
	// ChunkStoreMaxBytes bounds the store live bytes on disk (0 = unbounded); beyond it the
	// lowest-value chunks are evicted. ChunkStoreHostBytes is the host-RAM tier budget.
	ChunkStoreMaxBytes  int64
	ChunkStoreHostBytes int64
	// ChunkStoreDirect reads the store unbuffered (O_DIRECT); ChunkStorePin pins host
	// buffers for DMA when the driver can.
	ChunkStoreDirect bool
	ChunkStorePin    bool
	// ChunkStoreGPUFlops, ChunkStoreDiskBps, ChunkStoreHostBps override the priors of the load-vs-recompute rule (0 = derive from the platform and
	// the driver at load, see chunkPerfPriors). Measurements refine them from there.
	ChunkStoreGPUFlops float64
	ChunkStoreDiskBps  float64
	ChunkStoreHostBps  float64

	// PackedCacheDir, when set (with OffloadStorage flash), keeps each model packed
	// cold weights in a file there that survives the runner, so loading the same
	// model again skips the dequantize/repack pass (promotion is then bound by
	// disk and PCIe, not one CPU pack). Needs about the size of the model on disk
	// per model; a file is only reused for the same checkpoint, weight format,
	// residency floor and executable (see packedCache.go).
	PackedCacheDir string

	// Residency always grows/shrinks one layer at a time after load, via
	// ModelRunner.Promote/Evict -- NumResident is never fixed for the
	// runner's whole life. Chunks are packed as tightly as
	// PlanWeightChunksWithLimit can manage, allocated back-to-back up
	// front per chunk boundary (see promote.go's
	// ensureAllChunksAllocatedLocked), so a model's decode speed once
	// fully promoted (or, for a single model with a generous/unlimited
	// GPULimitMB, immediately at load -- PlanResidence returns
	// NumResident == every layer when limitBytes <= 0, so there's nothing
	// further to promote) matches what a fixed-residency load would have
	// given.

	// Arena, when non-nil, backs every layer beyond this runner's floor
	// (ResidencePlan.NumResident at load) with a SharedWeightArena's VRAM
	// instead of this runner's own driver.Alloc calls. Share ONE arena
	// across every model a caller wants to fast-switch between (coder's
	// use case): only one of them ever claims it at a time (ModelRunner.
	// ClaimArena/ReleaseArena), so promoted-layer VRAM addresses never
	// move between switches -- see arena.go's doc comment for why that
	// matters (a real, measured decode-speed regression otherwise once
	// more than one model is resident). Nil (the default) keeps this
	// runner's own independent chunk buffers, unchanged -- the right
	// choice for a single model with no one else to share VRAM with.

	Arena *SharedWeightArena

	// SmallModels are the other models that share the device with this one (an embedder, an entity model) and have to stay completely in VRAM: the VRAM rule (PlanVRAM)
	// reserves them first and gives this model what is left. Only used when GPULimitMB is 0.
	// MaxResidentLayers > 0 caps the number of layers that are resident in VRAM: the first this many, the rest streams from host memory, and neither the load nor the
	// background promotion goes beyond it. 0 (default) = the VRAM rule decides (GPULimitMB 0) or the limit does. Used to test the streaming path on a model that fits.
	MaxResidentLayers int
	SmallModels       []VRAMSmall
	// VRAMSafetyMB is the slice of free VRAM the rule never uses; 0 = VRAMSafetyBytes (800 MB).
	VRAMSafetyMB int
}
