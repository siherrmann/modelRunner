package llm

import (
	"context"
	"io"
	"os"
	goruntime "runtime"
	"runtime/debug"
	"sync"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	gengine "github.com/siherrmann/gpuer/core/engine"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/formats/resolver"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/model"
)

// TODO: add comment
func kvQuantBlkBytes(mode string) int {
	switch mode {
	case "q8_0":
		return 36
	case "q4_1":
		return 24
	}
	return 0
}

// ModelRunner orchestrates the parser, tokenizer, and gpuer engine to run LLM inference.
type ModelRunner struct {
	// MemHead is the memory head (modelrunner/memory/headstore) every decode call of this runner reads when its BatchedExtras name none; nil (the default): the model alone,
	// byte-identical to a build without a head. Set by `runner text --mem-head-store`.
	MemHead backend.MemoryHead
	// Sight and Hearing let prompts have images and audio (Row.Images, Row.Audio); nil for a model that cannot see or hear. Close releases them.
	Sight     Sight
	Hearing   Hearing
	Gpuer     *gpuer.Gpuer
	Reader    *gguf.Reader
	Resolver  *resolver.Resolver
	Spec      *model.ModelSpec
	Extractor formats.LayerWeightExtractor
	// weightSource is the safetensors file(s) Extractor reads from, mapped for the
	// life of the runner and released by Close.
	weightSource io.Closer
	Tokenizer    *text.BPETokenizer
	// vocab is the vocabulary as bytes, built the first time a grammar needs it --
	// see ModelRunner.vocabBytes. Zero value is ready to use.
	vocab           vocabularyCache
	lmHeadPtr       backend.DevicePtr
	lmHeadQuantType backend.QuantType
	finalNormPtr    backend.DevicePtr
	hadamard        *hadamardRuntime // non-nil for Hadamard-folded (Prism ternary) checkpoints
	experts         *expertStore     // non-nil for routed-expert (mixture-of-experts) checkpoints, see experts.go
	qwen4PLE        []*qwen4PLETable // Qwen4's n-gram embedding tables, one per PLE layer, read from the mapped checkpoint (qwen4PLE.go)
	pleEmbedder     *PerLayerEmbedder
	// quantization/pleDim/layouts replace the former TransformerLayerRunner
	// config holder (Tier 1b, the gpuer restructure); residentLayers below
	// was already a field, just unused until this round.
	quantization string
	kvQuantMode  string // "" (fp32 pool) | "q8_0" | "q4_1": the KV cache format, see resolveKVQuantMode
	pleDim       int
	layouts      []gkvcache.TransformerWeightsLayout

	// Low-rank adapter support (see lora.go). loraRank is 0 for a model loaded without it.
	// loraDirty lists the B regions the active adapter wrote, so the next install clears them.
	loraRank, loraMaxOut int
	loraPool             backend.DevicePtr
	loraDirty            []loraInstalled
	adapterID            string

	dStatePtr    backend.DevicePtr
	globalMaxVal backend.DevicePtr
	actPool      backend.DevicePtr
	actPoolSize  int
	packedLayers [][]byte
	streamed     *streamedLayers
	// residencyMu guards residencePlan/residentLayers/layerLogicalOffset/
	// weightChunks/coldStore/packedLayers against concurrent Promote/Evict
	// calls (see promote.go). GenerateBatched takes a brief RLock once per
	// call, at the same point it already snapshots numResident (this was
	// previously unguarded -- safe only because nothing ever mutated these
	// fields after load until Promote/Evict existed). Promote/Evict take
	// Lock() per single layer, not for the whole operation, so a long
	// promotion/eviction run doesn't starve concurrent decode calls.
	residencyMu sync.RWMutex
	// closed is set (under residencyMu) by Close; promotion and eviction then refuse
	// to touch the torn-down weight bookkeeping.
	closed bool
	// minResidentLayers is the load-time ResidencePlan.NumResident -- the
	// permanent floor Evict will never shrink below. Every layer at or
	// above this floor started cold and was staged into coldStore/
	// layerFile at load (see engineLoad.go's load loop); every layer below
	// it never was. Keeping the floor here instead of evicting arbitrarily
	// low means EvictLayer only ever touches layers coldStore already has
	// a staged blob for, so eviction needs no new "write this layer back
	// to cold storage" machinery -- the existing streamLayers/ReadLayer
	// path (batched.go) already finds it. Equal to every layer (the whole
	// model) when GPULimitMB left residency unbounded, so Evict is then a
	// permanent no-op -- there's nothing above the floor to shrink.
	minResidentLayers int
	// promoteCeiling > 0 stops PromoteLayer at that many resident layers (RunnerOptions.MaxResidentLayers; the VRAM rule of a model that does not fit).
	promoteCeiling int
	// chunkOfLayer/offsetInChunk/chunkSizes/chunkLogicalBase are the GLOBAL
	// chunk plan (see stitchFloorAndBeyondChunks, promote.go) computed
	// once at load over EVERY layer, so Promote/Evict allocate and free
	// whole chunks that land on the exact same boundaries a fixed full
	// residency load would use, instead of one VRAM allocation per layer.
	// The one-alloc-per-layer version measured ~25-30% slower steady-state
	// decode once fully promoted (cmd/perftest's DecodeGPUWaitDur split
	// isolated this to GPU execution/wait time, not command encoding)
	// versus a few-big-chunks layout for an otherwise identical, fully-
	// resident Bonsai run. WEIGHT_CHUNK_SAFETY_BYTES chunking itself
	// exists for a real Metal/hardware 4GiB buffer-offset limit
	// (WeightChunks' own doc comment), not performance -- but going far
	// below that chunk-count floor still costs real GPU time, hence
	// reusing its exact boundaries here rather than inventing a different
	// chunk size. chunkOfLayer[l]/offsetInChunk[l] say which chunk layer l
	// belongs to and where within it; chunkSizes[c]/chunkLogicalBase[c]
	// are that chunk's byte capacity and logical base, indexed the same
	// way weightChunks.Buffers/Bases will be once chunk c is actually
	// allocated (lazily, the first time a layer inside it is promoted).
	chunkOfLayer     []int
	offsetInChunk    []int64
	chunkSizes       []int64
	chunkLogicalBase []uint64
	// arena, when non-nil (RunnerOptions.Arena), is the SharedWeightArena
	// backing every layer beyond this runner's floor. PromoteLayer/
	// ensureAllChunksAllocatedLocked take byte-offset sub-views of its
	// buffer instead of calling driver.Alloc themselves when set; EvictLayer
	// never frees it. ClaimArena/ReleaseArena manage ownership -- see
	// arena.go.
	arena *SharedWeightArena
	// floorChunkCount is how many of chunkSizes/chunkLogicalBase belong to
	// the floor (allocated together, up front, at load) -- see
	// stitchFloorAndBeyondChunks. Chunk indices >= this are the
	// beyond-floor/promoted ones; when arena is set, those come from the
	// shared arena instead of this runner's own driver.Alloc.
	floorChunkCount int
	// closeCtx/closeCancel bound the lifetime of any background work this
	// runner starts on its own (currently: the auto-promote goroutine a
	// standalone, no-Arena load kicks off -- see NewModelRunner'
	// tail in engineLoad.go). closeCancel is called first thing in Close,
	// before anything it references gets freed, so that goroutine's next
	// PromoteLayer call observes ctx.Err() and stops instead of racing
	// Close's teardown.
	closeCtx           context.Context
	closeCancel        context.CancelFunc
	residencePlan      gkvcache.ResidencePlan
	pinnedStore        *gkvcache.PinnedRows
	coldStore          *gkvcache.ColdStore
	tokenEmbd          []byte
	tokenEmbdPtr       backend.DevicePtr
	tokenEmbdHost      []byte // non-nil: tokenEmbdPtr is a pinned host range mapped into the GPU address space (not VRAM, never Free'd)
	tokenEmbdQuantType backend.QuantType
	residentLayers     []backend.DevicePtr
	// layerLogicalOffset[l] is layer l's flat byte offset into the (virtual,
	// possibly multi-buffer) resident weights address space -- the same
	// numbering every graph builder's layerBase used to reconstruct via
	// residentLayers[l].RawPointer()-residentLayers[0].RawPointer(), now
	// computed explicitly once at load time instead of via pointer
	// arithmetic (see PlanWeightChunks's doc comment for why the pointer-
	// diff trick breaks once weights are chunked across separate buffers).
	layerLogicalOffset []uint64
	// weightChunks always holds at least the floor's own chunk(s) (see
	// stitchFloorAndBeyondChunks, promote.go) -- every layer's weights are
	// resolved through it, even a model small enough to fit in exactly
	// one chunk (wByte's WeightChunks.Resolve only runs once, at compile
	// time, so this costs nothing at replay -- see compile.go's own doc
	// comment). Grows as PromoteLayer opens further chunks beyond the
	// floor, either from this runner's own driver.Alloc or a shared
	// SharedWeightArena (see arena field below). See
	// gkvcache.WEIGHT_CHUNK_SAFETY_BYTES's doc comment for the actual
	// Metal buffer-offset hardware limit chunking works around.
	weightChunks      gkvcache.WeightChunks
	dHidden           backend.DevicePtr
	dLogits           backend.DevicePtr
	Platform          gpuer.Platform
	OffloadStorage    core.OffloadStorage
	EmbeddingScale    float32
	FinalLogitCapping float32
	Verbose           bool
	// diffusion is the decoding loop of a block-diffusion checkpoint, nil for an autoregressive one; set at load.
	diffusion *blockDiffusion

	// DraftHead drafts with the multi-token-prediction head of the model, if it has one that runs (formats.ModelConfig.DraftLayers) and no other draft is on.
	DraftHead bool
	onDraft   func(slot int, pos int32, draft []int32) // sees every draft of the head and the position it starts behind; nil outside of tests
	// EnableJacobi turns on Jacobi self-speculation (JacobiWindow wide).
	EnableJacobi bool
	JacobiWindow int
	// SpeculativeBrain drafts from the endless memory ("--speculative brain", speculate_brain.go): the stored token streams of the user and of the
	// global scope plus the prompt itself. Needs AttachBrain; DraftTokens is its window width.
	SpeculativeBrain bool
	DraftTokens      int
	brain            BrainDrafter
	ledger           *specLedger // what the runner's verify tiles earned or lost, per draft width (speculateCost.go)
	ledgerOnce       sync.Once

	// RequestedContextLength is an explicit per-sequence context ceiling in
	// tokens (0 = auto: the largest power of two that both the checkpoint
	// supports and KVBudgetBytes affords). See ResolveContextSlots.
	// kvPool / deltaStatePool / deltaHistPool are the long-lived device buffers
	// the decode path used to allocate, host-zero and free on every call. See
	// persistentPool.
	kvPool         persistentPool
	deltaStatePool persistentPool
	deltaHistPool  persistentPool
	// kvChunkPool backs the KV cache instead of kvPool when a single buffer
	// would exceed gkvcache.KV_CHUNK_SAFETY_BYTES -- see kvChunking.go. Idle
	// (zero value) for every model/context size that fits in one buffer, the
	// overwhelming majority to date.
	kvChunkPool chunkedPool

	RequestedContextLength int
	// ImageLongSide is RunnerOptions.ImageLongSide, for the towers.
	ImageLongSide int
	// KVBudgetBytes caps the KV pool. 0 falls back to a fraction of the
	// configured GPU limit, or DefaultKVBudgetBytes when no limit is set.
	KVBudgetBytes int64
	// KVOffload is where the KV cache lives (RunnerOptions.KVOffload).
	KVOffload core.KVOffload
	// kvCacheSeqs / prefixKV: prefix caching, see RunnerOptions.KVCacheSeqs.
	kvCacheSeqs int
	prefixKV    prefixCache
	// chunk is the persistent chunk store behind the prefix cache (chunkstore_integration.go).
	chunk    chunkIntegration
	vmRunner *gengine.VMRunner
}

func (mr *ModelRunner) TokenEmbdPtr() backend.DevicePtr       { return mr.tokenEmbdPtr }
func (mr *ModelRunner) TokenEmbdQuantType() backend.QuantType { return mr.tokenEmbdQuantType }
func (mr *ModelRunner) ResidentLayers() []backend.DevicePtr   { return mr.residentLayers }
func (mr *ModelRunner) LayerLogicalOffsets() []uint64         { return mr.layerLogicalOffset }
func (mr *ModelRunner) WeightChunks() gkvcache.WeightChunks   { return mr.weightChunks }
func (mr *ModelRunner) Layouts() []gkvcache.TransformerWeightsLayout {
	return mr.layouts
}
func (mr *ModelRunner) PackedLayers() [][]byte { return mr.packedLayers }
func (mr *ModelRunner) ResidencePlan() gkvcache.ResidencePlan {
	mr.residencyMu.RLock()
	defer mr.residencyMu.RUnlock()
	return mr.residencePlan
}
func (mr *ModelRunner) MinResidentLayers() int          { return mr.minResidentLayers }
func (mr *ModelRunner) FinalNormPtr() backend.DevicePtr { return mr.finalNormPtr }
func (mr *ModelRunner) Architecture() string {
	if mr.Extractor != nil {
		return mr.Extractor.GetModelConfig().Architecture
	}
	return ""
}
func (mr *ModelRunner) LMHeadPtr() backend.DevicePtr   { return mr.lmHeadPtr }
func (mr *ModelRunner) PLEEmbedder() *PerLayerEmbedder { return mr.pleEmbedder }

// boundedGroupCount is the number of persistent thread groups a bounded
// dispatch runs: one per GPU core (eight when the driver reports none), at most 64.
func boundedGroupCount(driver backend.GPUDriver) uint32 {
	cores := 0
	if driver != nil {
		cores = driver.CoreCount()
	}
	if cores <= 0 {
		cores = 8
	}
	return uint32(min(cores, 64))
}

func isDir(path string) bool {
	info, err := os.Stat(path)
	return err == nil && info.IsDir()
}

// initPools prepares the pools that live as long as the runner: the KV cache in kvMem, the small recurrent state always in device memory.
func (mr *ModelRunner) initPools(kvMem kvMemory) {
	mr.kvPool = persistentPool{name: "KV", mem: kvMem, zeroOnlyWhenFresh: true}
	mr.kvChunkPool = chunkedPool{name: "KV (chunked)", mem: kvMem}
	mr.deltaStatePool = persistentPool{name: "DeltaNet state", mem: deviceKVMemory{}}
	mr.deltaHistPool = persistentPool{name: "DeltaNet conv history", mem: deviceKVMemory{}}
}

// Close frees everything the runner holds.
func (mr *ModelRunner) Close() error {
	if mr.closeCancel != nil {
		mr.closeCancel()
	}
	// Wait out a promotion or generation that holds the residency lock, and keep
	// new ones from starting: Close frees what they read and write.
	mr.residencyMu.Lock()
	defer mr.residencyMu.Unlock()
	mr.closed = true
	mr.closeChunkStore()
	var firstErr error
	if mr.Sight != nil {
		firstErr = mr.Sight.Close()
		mr.Sight = nil
	}
	if mr.Hearing != nil {
		if err := mr.Hearing.Close(); firstErr == nil {
			firstErr = err
		}
		mr.Hearing = nil
	}
	if mr.Gpuer != nil && mr.Gpuer.Driver != nil {
		_ = mr.Gpuer.Driver.SynchronizeDevice()
		mr.kvPool.release()
		mr.kvChunkPool.release()
		mr.deltaStatePool.release()
		mr.deltaHistPool.release()
	}
	if mr.lmHeadPtr != nil && mr.Gpuer != nil && mr.Gpuer.Driver != nil {
		if mr.tokenEmbdPtr != nil && backend.KeyOf(mr.tokenEmbdPtr) == backend.KeyOf(mr.lmHeadPtr) {
			// a tied head reads the embedding buffer (engineLoad.go): one allocation, freed once below
			if mr.tokenEmbdHost == nil {
				_ = mr.Gpuer.Driver.Free(mr.lmHeadPtr)
			}
			mr.tokenEmbdPtr = nil
		} else {
			_ = mr.Gpuer.Driver.Free(mr.lmHeadPtr)
		}
		mr.lmHeadPtr = nil
	}
	if mr.experts != nil {
		mr.experts.close()
		mr.experts = nil
	}
	if mr.loraPool != nil && mr.Gpuer != nil && mr.Gpuer.Driver != nil {
		_ = mr.Gpuer.Driver.Free(mr.loraPool)
		mr.loraPool = nil
	}
	if mr.tokenEmbdPtr != nil && mr.Gpuer != nil && mr.Gpuer.Driver != nil {
		if mr.tokenEmbdHost == nil {
			_ = mr.Gpuer.Driver.Free(mr.tokenEmbdPtr)
		}
		mr.tokenEmbdPtr = nil
	}
	if mr.Gpuer != nil {
		mr.hadamard.close(mr.Gpuer.Driver)
		mr.hadamard = nil
	}
	if mr.finalNormPtr != nil && mr.Gpuer != nil && mr.Gpuer.Driver != nil {
		_ = mr.Gpuer.Driver.Free(mr.finalNormPtr)
		mr.finalNormPtr = nil
	}
	if mr.dHidden != nil && mr.Gpuer != nil && mr.Gpuer.Driver != nil {
		_ = mr.Gpuer.Driver.Free(mr.dHidden)
		mr.dHidden = nil
	}
	if mr.dLogits != nil && mr.Gpuer != nil && mr.Gpuer.Driver != nil {
		_ = mr.Gpuer.Driver.Free(mr.dLogits)
		mr.dLogits = nil
	}
	if mr.dStatePtr != nil && mr.Gpuer != nil && mr.Gpuer.Driver != nil {
		_ = mr.Gpuer.Driver.Free(mr.dStatePtr)
		mr.dStatePtr = nil
	}
	if mr.globalMaxVal != nil && mr.Gpuer != nil && mr.Gpuer.Driver != nil {
		_ = mr.Gpuer.Driver.Free(mr.globalMaxVal)
		mr.globalMaxVal = nil
	}
	if mr.vmRunner != nil {
		if err := mr.vmRunner.Close(); err != nil {
			firstErr = err
		}
		mr.vmRunner = nil
	}
	mr.actPool = nil
	if len(mr.weightChunks.Buffers) > 0 {
		// Chunks at or beyond floorChunkCount belong to the shared Arena
		// (when one is set), not this runner -- freeing them here would
		// free VRAM another model still references, or double-free once
		// that model's own Close runs too. Only this runner's own
		// floor-owned chunks (< floorChunkCount) are ever this runner's
		// to free; arena-backed ones are released (ownership only), the
		// same way EvictLayer treats them.
		for i, cb := range mr.weightChunks.Buffers {
			if cb == nil {
				continue
			}
			if mr.arena != nil && i >= mr.floorChunkCount {
				continue
			}
			if mr.Gpuer != nil && mr.Gpuer.Driver != nil {
				_ = mr.Gpuer.Driver.Free(cb)
			}
		}
		if mr.arena != nil {
			mr.arena.Release(mr)
		}
	} else if len(mr.residentLayers) > 0 && mr.residentLayers[0] != nil && mr.Gpuer != nil && mr.Gpuer.Driver != nil {
		_ = mr.Gpuer.Driver.Free(mr.residentLayers[0])
	}
	mr.residentLayers = nil
	mr.layerLogicalOffset = nil
	mr.weightChunks = gkvcache.WeightChunks{}
	if mr.coldStore != nil {
		mr.coldStore.Close()
		mr.coldStore = nil
	}
	if mr.pinnedStore != nil {
		mr.pinnedStore.Close()
		mr.pinnedStore = nil
	}
	if mr.pleEmbedder != nil {
		if err := mr.pleEmbedder.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
		mr.pleEmbedder = nil
	}
	mr.packedLayers = nil
	if mr.streamed != nil {
		mr.streamed.close()
		mr.streamed = nil
	}
	if mr.Gpuer != nil {
		if err := mr.Gpuer.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
		mr.Gpuer = nil
	}
	if mr.weightSource != nil {
		if err := mr.weightSource.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
		mr.weightSource = nil
	}
	if mr.Reader != nil {
		if err := mr.Reader.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
		mr.Reader = nil
	}
	mr.tokenEmbd = nil

	goruntime.GC()
	debug.FreeOSMemory()

	return firstErr
}
