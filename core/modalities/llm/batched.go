package llm

import (
	"context"
	"fmt"
	"os"
	goruntime "runtime"
	"sort"
	"strings"
	"time"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	gengine "github.com/siherrmann/gpuer/core/engine"
	"github.com/siherrmann/gpuer/core/engine/kvcache"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/core/spec/tree"

	"github.com/siherrmann/modelrunner/core/graph/blocks"
	"github.com/siherrmann/modelrunner/core/graph/kvlayout"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/llm/graphs"
)

// streamSyncEvery: how often streamLayers forces a real device sync between
// per-layer dispatches under --gpu-limit-mb. See its call site's doc comment
// for why this is load-bearing correctness, not just a performance knob.

// The per-sequence context ceiling used to live here as
// maxSupportedContextTokens = 4096, kept in lockstep by hand with four
// architecture-specific KV-slot constants. It is now resolved per load from the
// model's own reported context length and a KV-cache byte budget -- see
// ResolveContextSlots in context.go and graph/kvlayout for the layout it sizes.

// TODO: add comment
func (mr *ModelRunner) GenerateBatched(
	ctx context.Context,
	prompts [][]int32,
	config text.SamplingConfig,
	maxNewTokens int,
	onToken func(seq int, text string),
	stats *BatchedStats,
	extras *BatchedExtras,
) ([]string, error) {
	const streamSyncEvery = 8
	if extras == nil {
		extras = &BatchedExtras{ImageTokenID: -1}
	}
	if extras.MemHead == nil && mr != nil && mr.MemHead != nil {
		ex := *extras // the caller's value stays untouched
		ex.MemHead = mr.MemHead
		extras = &ex
	}
	if mr == nil || mr.Extractor == nil || mr.Gpuer == nil || mr.Gpuer.Driver == nil {
		return nil, fmt.Errorf("GenerateBatched: model runner uninitialized")
	}
	// residencyMu.RLock for the whole call: residentLayers/weightChunks/
	// coldStore/residencePlan are read throughout this function, not just at
	// the numResident snapshot below, and Promote/Evict (see promote.go)
	// mutate them one layer at a time from a different goroutine. Holding
	// the read lock for the full call (rather than just around the initial
	// snapshot) means a promotion/eviction step simply waits for the
	// in-flight generate call to finish before mutating -- consistent with
	// how coder's own Scheduler already serializes calls one at a time; it
	// just means promotion progresses between calls, not within one call's
	// many decode steps. Finer-grained locking is a possible later
	// refinement, not required for correctness.
	mr.residencyMu.RLock()
	defer mr.residencyMu.RUnlock()
	N := len(prompts) // requests of the call; B (below) is how many run at once
	if N == 0 {
		return nil, fmt.Errorf("GenerateBatched: no prompts")
	}
	if mr.diffusion != nil && N != 1 {
		return nil, fmt.Errorf("GenerateBatched: a block-diffusion model decodes one prompt per call, got %d", N)
	}
	maxPromptLen := 0
	for b := range prompts {
		if len(prompts[b]) == 0 {
			return nil, fmt.Errorf("GenerateBatched: prompt %d is empty", b)
		}
		if len(prompts[b]) > maxPromptLen {
			maxPromptLen = len(prompts[b])
		}
	}
	if maxNewTokens <= 0 {
		maxNewTokens = 64
	}
	// Per-row image content. The single-row fields of BatchedExtras are shorthand:
	// VisualEmbeds is shared by every row, and the M-RoPE arrays describe the one
	// row of a batch of one. RowVisual states it row by row, with a zero entry for
	// a text-only row, so image rows and text rows share a batch.
	rowVis := make([]RowVisual, N)
	if len(extras.RowVisual) > 0 {
		if len(extras.RowVisual) != N {
			return nil, fmt.Errorf("GenerateBatched: RowVisual has %d entries for %d prompts", len(extras.RowVisual), N)
		}
		copy(rowVis, extras.RowVisual)
	} else {
		for b := range rowVis {
			rowVis[b].Embeds, rowVis[b].NumTokens = extras.VisualEmbeds, extras.NumVisualTokens
		}
		if len(extras.MRoPETPos) > 0 || len(extras.MRoPEHPos) > 0 || len(extras.MRoPEWPos) > 0 {
			if N != 1 {
				return nil, fmt.Errorf("GenerateBatched: BatchedExtras.MRoPE* describe one row, got %d; give RowVisual one entry per row instead", N)
			}
			rowVis[0].MRoPETPos, rowVis[0].MRoPEHPos, rowVis[0].MRoPEWPos = extras.MRoPETPos, extras.MRoPEHPos, extras.MRoPEWPos
			rowVis[0].MRoPEPositionDelta = extras.MRoPEPositionDelta
		}
	}
	mropeActive, anyVisual := false, false
	for b, rv := range rowVis {
		if len(rv.MRoPETPos) > 0 || len(rv.MRoPEHPos) > 0 || len(rv.MRoPEWPos) > 0 {
			mropeActive = true
			if len(rv.MRoPETPos) != len(prompts[b]) || len(rv.MRoPEHPos) != len(prompts[b]) || len(rv.MRoPEWPos) != len(prompts[b]) {
				return nil, fmt.Errorf("GenerateBatched: MRoPETPos/HPos/WPos of row %d must all have length == len(prompt) (%d), got %d/%d/%d",
					b, len(prompts[b]), len(rv.MRoPETPos), len(rv.MRoPEHPos), len(rv.MRoPEWPos))
			}
		}
		if rv.Embeds != nil && rv.NumTokens > 0 {
			anyVisual = true
		}
	}
	if config.RepetitionPenalty <= 0 {
		config.RepetitionPenalty = 1.0
	}
	// Per-row sampling and budgets (BatchedExtras.RowConfigs / RowMaxTokens): the
	// call's config and maxNewTokens are the defaults for any row that has none.
	rowCfg := make([]text.SamplingConfig, N)
	rowMax := make([]int, N)
	for b := 0; b < N; b++ {
		rowCfg[b] = config
		if len(extras.RowConfigs) == N {
			rowCfg[b] = extras.RowConfigs[b]
		}
		if rowCfg[b].RepetitionPenalty <= 0 {
			rowCfg[b].RepetitionPenalty = 1.0
		}
		rowMax[b] = maxNewTokens
		if len(extras.RowMaxTokens) == N && extras.RowMaxTokens[b] > 0 {
			rowMax[b] = extras.RowMaxTokens[b]
		}
	}
	if len(extras.RowMaxTokens) == N {
		// The ceiling of the decode loop is the largest budget any row asked for.
		maxNewTokens = 0
		for _, m := range rowMax {
			maxNewTokens = max(maxNewTokens, m)
		}
	}
	if len(extras.RowConfigs) == N {
		config = rowCfg[0]
	}

	// Continuous batching (BatchedExtras.Slots): B rows run at once, the N requests are the
	// queue. allPrompts/allVis/allCfg/allMax are indexed by request; prompts/rowVis/rowCfg/rowMax
	// from here on by SLOT (they alias the request arrays when the call is not continuous).
	// The first wave is the first B requests, longest first so that prefill's run of working rows
	// is a prefix (lengthOrder); later requests enter in the caller's order.
	continuous := extras.Slots > 0 && extras.Slots < N
	allPrompts, allVis, allCfg, allMax := prompts, rowVis, rowCfg, rowMax
	queue := make([]int, N)
	for i := range queue {
		queue[i] = i
	}
	B := N
	if continuous {
		B = extras.Slots
		first := append([]int(nil), queue[:B]...)
		sort.SliceStable(first, func(a, b int) bool { return len(allPrompts[first[a]]) > len(allPrompts[first[b]]) })
		copy(queue, first)
		prompts, rowVis = make([][]int32, B), make([]RowVisual, B)
		rowCfg, rowMax = make([]text.SamplingConfig, B), make([]int, B)
		for s := 0; s < B; s++ {
			r := queue[s]
			prompts[s], rowVis[s], rowCfg[s], rowMax[s] = allPrompts[r], allVis[r], allCfg[r], allMax[r]
		}
		if extras.Grammar != nil || extras.PrefillSink != nil || mropeActive || anyVisual {
			return nil, fmt.Errorf("GenerateBatched: BatchedExtras.Slots (continuous batching) cannot be combined with a grammar, images / M-RoPE or a prefill sink")
		}
	}
	nextReq := B // next queue entry to enter a slot
	// Entering rows are prefilled in one dispatch, so waiting for a few free slots amortises the weight read
	// of that dispatch (a single-row prefill costs about as much as a decode step of the whole batch).
	admitMin := max(1, B/4)
	if extras.AdmitMin > 0 {
		admitMin = extras.AdmitMin
	}

	cfg := mr.Extractor.GetModelConfig()
	arch := strings.ToLower(cfg.Architecture)
	gemma4E := (strings.Contains(arch, "gemma4") || strings.Contains(arch, "gemma-4")) && mr.pleEmbedder != nil
	streaming := mr.residencePlan.Streaming(int(cfg.BlockCount))

	batchedWeightsOK := true
	for _, lo := range mr.layouts {
		switch lo.WqQuant {
		// Q6_K belongs here like the rest: ProgramBuilder.QuantizedGEMV/GEMM route it to OP_Q_6_KGEMV/OP_Q_6_KGEMM
		// and compileGEMV emits KERNEL_GEMV_Q6_K / KERNEL_GEMV_BATCHED_Q6_K for them. It was missing only because no
		// checkpoint tested here had put Q6_K on Wq -- the mixed-quant GGUFs of the Inkling 2 family do (llama.cpp
		// bumps attn_q to Q6_K in a Q4_0 build), and a whole architecture fell out of its native graph for it.
		case backend.QUANT_Q_4_K, backend.QUANT_Q_6_K, backend.QUANT_FP_32, backend.QUANT_FP_16, backend.QUANT_BF_16, backend.QUANT_Q_8_0, backend.QUANT_Q_4_0, backend.QUANT_Q_5_K, backend.QUANT_PQ_2_0, backend.QUANT_Q_4_1:
		default:
			batchedWeightsOK = false
		}
	}
	gemma4A := !gemma4E && mr.pleEmbedder == nil &&
		(strings.Contains(arch, "gemma4a") || strings.Contains(arch, "gemma-4-a") ||
			((strings.Contains(arch, "gemma4") || strings.Contains(arch, "gemma-4")) && cfg.ExpertCount > 0))
	qwen35Hybrid := !gemma4E && !gemma4A && mr.pleEmbedder == nil &&
		(strings.Contains(arch, "qwen35") || strings.Contains(arch, "qwen3.5") || strings.Contains(arch, "qwen3_5")) &&
		len(cfg.LayerIsLinearAttn) > 0
	// qwen4: Qwen4 MoE (hyper-connection streams, Gated DeltaNet, routed experts, hashed n-gram PLE) -- its own graph
	// builder (graphs/qwen4.go); shares the expert store with flint and keeps recurrent state like qwen35Hybrid.
	qwen4 := cfg.Qwen4 != nil && mr.experts != nil && cfg.RoutedExperts > 0 && !gemma4E && !gemma4A && !qwen35Hybrid
	llamaNative := !gemma4E && !gemma4A && !qwen35Hybrid && !qwen4 && mr.pleEmbedder == nil &&
		(strings.Contains(arch, "llama") || strings.Contains(arch, "mistral") ||
			strings.Contains(arch, "qwen") || strings.Contains(arch, "smol") ||
			strings.Contains(arch, "phi") || strings.Contains(arch, "gemma"))
	// flint: routed-expert stack (Recursive Flint) -- its own graph builder, expert store and activation regions.
	// inkling: Inkling 2 (looped routed-expert stack with short-conv histories) -- its own graph builder; shares the
	// expert store and MoE activation regions of flint and keeps per-sequence recurrent state like qwen35Hybrid.
	inkling := cfg.Inkling != nil && mr.experts != nil && cfg.RoutedExperts > 0 && !gemma4E && !gemma4A && !qwen35Hybrid
	flint := !gemma4E && !gemma4A && !qwen35Hybrid && !llamaNative && !inkling && !qwen4 && mr.experts != nil && cfg.RoutedExperts > 0
	// moeStore: the routed experts live in mr.experts (flint, inkling and qwen4).
	moeStore := flint || inkling || qwen4
	// recurrent: the architecture carries state from one step to the next (DeltaNet state and
	// convolution histories for the hybrid, the short-convolution histories for Inkling 2), which is what
	// decides how a speculative round takes a rejected guess back and what a prefix-cache checkpoint holds.
	recurrent := qwen35Hybrid || inkling || qwen4
	// prefillMaxRows bounds the prefill tile (B*T rows). A routed-expert model pays a fixed price per tile (every expert it
	// touches is read once, from PCIe when it is not cached), so it prefers fewer, larger tiles (measured: 256-row tiles 560
	// tok/s, 512 rows 850, 960 rows 650 -- the expert kernels re-stage weights per 32-pair slab); everything else keeps
	// the cost choice with the fixed per-tile price denseTileFixedRows (baseline/AttnEngine-report.md D: least-padding picked 64-row tiles for 6 % of prompt lengths, 3.8x slower).
	prefillMaxRows, tileFixedRows := denseTileMaxRows, denseTileFixedRows
	if moeStore {
		prefillMaxRows, tileFixedRows = 512, 384
		// Every tile streams all touched experts once (PCIe-bound), so big tiles win: measured on a 7.4k prompt 385 tok/s at 512 rows,
		// 528 at 1024, 648 at 2048. A 2048-row tile needs ~0.9 GB of activations: only when that much VRAM is still free.
		//
		// That curve is Recursive Flint's. Inkling 2 is held narrower than its 2048 whatever the memory allows,
		// but not as narrow as it once had to be. On Metal its prefill used to be flat across tile widths,
		// because neither its attention nor its MoE had a prefill form that a wider tile fed -- driverCaps.go
		// reports no FlashPrefillWMMA or MoEWMMA, so engine/compile emitted the DECODE kernels and each ran over
		// the whole tile in ONE dispatch -- and a 1088-row tile faulted Metal's GPU watchdog outright on one
		// moe_down_q4_1_kernel dispatch, with the replay already cut to one command per command buffer, which is
		// the floor of the bound in platform/metal/icbSubmitBound.go.
		//
		// Both have since been given a prefill form: compileAttention.go's relBiasGrid sizes the attention
		// dispatch by its work (2.8x on the dispatch) and quantization_moe_grouped.metal is a grouped GEMM over
		// each expert's pair list (up to 4.4x on down). The fault is gone and width pays again -- measured on
		// Inkling 2 Mini at 2000 tokens: 48.7 tok/s at 128 rows, 53.9 at 512, 44.0 at 1088, none of them
		// faulting. 512 is the peak because the two costs pull opposite ways: the MoE wants a wide tile (0.172 ms
		// per row at 128, 0.071 at 1088, since one pass over an expert's weights then serves more pairs) while
		// the attention wants a narrow one (its cost grows with rows x key range). Past 512 the attention term
		// wins and the total turns back down, so this is a measured peak and not a safety margin.
		if inkling || qwen4 {
			prefillMaxRows = 512
		} else {
			if mi, ok := mr.Gpuer.Driver.(backend.MemoryInfoer); !ok {
				prefillMaxRows, tileFixedRows = 2048, 1536
			} else if free, _ := mi.FreeMemory(); free+int64(mr.actPoolSize) > 1200<<20 {
				// (the activation pool of an earlier, larger tile is cached in mr.actPool: it is already allocated, not free to be taken; judging by the
				// free memory alone made every later call in a process pick 512-row tiles -- ingestion 750 -> 430 tok/s -- after the first big prefill)
				prefillMaxRows, tileFixedRows = 2048, 1536
			}
		}
	}
	gemma4ANative := gemma4A
	// padRowSkip: the driver's kernels leave a recurrent layer's state alone for a
	// row whose position is negative, which is what lets a hybrid model's rows
	// sit through other rows' prefill tiles (and be reused from the prefix cache
	// together) without being advanced.
	padRowSkip := false
	if padder, ok := mr.Gpuer.Driver.(interface{ PadRowSkip() bool }); ok {
		padRowSkip = padder.PadRowSkip()
	}
	if mropeActive && !llamaNative {
		return nil, fmt.Errorf("GenerateBatched: M-RoPE is only wired for the LLaMA-family batched graph (BuildLlamaBatchedKernel); architecture %q routes elsewhere", cfg.Architecture)
	}

	nativeOK := (gemma4E || llamaNative || gemma4ANative || qwen35Hybrid || flint || inkling || qwen4) && batchedWeightsOK
	if len(extras.Speculative) > 0 {
		mr.UseSpeculative(extras.Speculative, extras.DraftTokens, extras.JacobiWindow)
	}
	draftTokens := mr.DraftTokens
	brainDraft := mr.brainOn()
	speculative := (brainDraft && draftTokens > 1) || (mr.EnableJacobi && mr.JacobiWindow > 1)

	// KV quantization for this call: the format in force ("" = fp32 pool).
	kvq := mr.kvQuantMode

	stagingRing := (mr.coldStore == nil || mr.coldStore.Streamable()) && len(mr.packedLayers) >= int(cfg.BlockCount) &&
		mr.residencePlan.SlotBytes > 0
	streamNative := streaming && nativeOK &&
		(mr.coldStore != nil || stagingRing)

	// Speculation. specW is the draft window W of a speculative round (0 = off).
	// Rows that carry a grammar cannot speculate (the grammar advances one token at
	// a time), a streamed model keeps its one-token programs, and a hybrid model
	// needs the driver to leave padded positions alone to take back a rejected
	// guess.
	specW := specWindow(specInputs{
		Speculative: speculative, NativeOK: nativeOK, Streaming: streaming,
		Grammar: extras.Grammar != nil, Hybrid: qwen35Hybrid || qwen4, PadRowSkip: padRowSkip,
		Brain: brainDraft, DraftTokens: draftTokens, Jacobi: mr.EnableJacobi, JacobiWin: mr.JacobiWindow,
	})
	specT := specW + 1 // positions per row in a speculative chain round
	// Tree verification (speculateTree.go): the driver implements the tree-aware KV store
	// and attention kernels and the path compaction, the model keeps no recurrent state
	// and a plain fp32 KV pool. The tile may then be as wide as a tree.
	treeCap := 0
	if specW > 0 && !qwen35Hybrid && !inkling && !qwen4 && !streamNative && !mropeActive &&
		(cfg.SlidingWindow == 0 || cfg.SlidingWindow >= 64) {
		if ta, ok := mr.Gpuer.Driver.(interface{ TreeAttention() bool }); ok && ta.TreeAttention() {
			if _, ok := mr.Gpuer.Engine.(treeCompactor); ok {
				treeCap = treeCapFor(B)
			}
		}
	}
	chainT := specT
	if treeCap > 0 {
		specT = max(specT, treeCap+1)
	}
	decodeRows := B * specT
	if mr.diffusion != nil {
		decodeRows = max(decodeRows, B*mr.diffusion.BlockSize) // a denoising pass is one block wide
	}
	hybridPadSkip := recurrent && padRowSkip

	if continuous && streaming {
		return nil, fmt.Errorf("GenerateBatched: BatchedExtras.Slots (continuous batching) is not available for a streamed (--gpu-limit-mb) model")
	}
	if !nativeOK {
		wq := backend.QuantType(-1)
		if len(mr.layouts) > 0 {
			wq = mr.layouts[0].WqQuant
		}
		return nil, fmt.Errorf("GenerateBatched: no native batched decode graph for architecture %q (weight quant %v, batchedWeightsOK=%v)", cfg.Architecture, wq, batchedWeightsOK)
	}
	if streaming && !streamNative {
		return nil, fmt.Errorf("GenerateBatched: --gpu-limit-mb streaming is unavailable for this request (arch=%q B=%d spec=%v qwen35Hybrid=%v): no cold-weight source is available (coldStore/staging ring)", cfg.Architecture, B, speculative, qwen35Hybrid)
	}
	numLayers := int(cfg.BlockCount)
	if !streamNative && (len(mr.residentLayers) < numLayers || mr.residentLayers[0] == nil) {
		return nil, fmt.Errorf("GenerateBatched: layers not resident")
	}
	if streamNative && (len(mr.residentLayers) == 0 || mr.residentLayers[0] == nil) {
		return nil, fmt.Errorf("GenerateBatched: streaming needs residentLayers[0] as the resident-region base")
	}
	embDim := int(cfg.EmbeddingDim)
	nHeads := int(cfg.HeadCount)
	nKVHeads := int(cfg.KVHeadCount)
	if nKVHeads <= 0 {
		nKVHeads = nHeads
	}
	headDim := int(cfg.HeadDim)
	if headDim <= 0 {
		headDim = 256
	}
	interDim := int(cfg.IntermediateDim)
	if interDim <= 0 {
		interDim = 10240
	}

	// A quantized pool needs head dims that are whole 32-value blocks (every
	// supported architecture has them; an odd one keeps the fp32 cache).
	if kvq != "" && headDim%32 != 0 {
		kvq = ""
	}
	// Graphs written for a quantized pool must write K/V with a separate KVStore
	// op (the fused RoPE-K / QKVNorm-V cache writes are fp32-only).
	blocks.KVQuantizedBuild = kvq != ""
	blocks.KV4BitBuild = kvq == "q4_1"
	defer func() { blocks.KVQuantizedBuild, blocks.KV4BitBuild = false, false }()
	kvBudget := mr.KVBudgetBytes
	if kvq != "" && gemma4E && kvBudget > kvcache.KV_CHUNK_SAFETY_BYTES {
		// Gemma-4's per-layer KV layout is chunked above this size, and the chunked
		// pool is fp32-only: keep the quantized pool inside one buffer instead.
		kvBudget = kvcache.KV_CHUNK_SAFETY_BYTES
	}
	// Prefix caching (RunnerOptions.KVCacheSeqs): the pool is split into a fixed
	// number of regions, so every sequence gets the same slots whatever this
	// call's batch size. A call the cache cannot serve (a larger batch, a
	// continuous batch) runs the stateless layout and forgets the cache, because
	// it reshapes the pool.
	cacheN := 0
	if mr.kvCacheSeqs > 0 {
		if B <= mr.kvCacheSeqs && !continuous && mr.diffusion == nil {
			cacheN = mr.kvCacheSeqs
		} else {
			mr.prefixKV.clear()
		}
	}
	// cacheKeys is what the prefix cache and the chunk store key the rows by: the prompts, with every media placeholder
	// hashed from the embedding it takes (mediaCacheKey), so a cached image is reused only for the same image.
	cacheKeys := prompts
	if cacheN > 0 && anyVisual && extras.hasMediaTokens() {
		if err := mr.Gpuer.Driver.SynchronizeDevice(); err != nil {
			return nil, fmt.Errorf("GenerateBatched: media cache key: %w", err)
		}
		cacheKeys = make([][]int32, B)
		for b := range prompts {
			cacheKeys[b] = prompts[b]
			rv := rowVis[b]
			if rv.Embeds == nil || rv.NumTokens <= 0 {
				continue
			}
			buf := make([]byte, rv.NumTokens*embDim*4)
			if err := mr.Gpuer.Driver.MemcpyD2H(buf, rv.Embeds); err != nil {
				return nil, fmt.Errorf("GenerateBatched: media cache key of row %d: %w", b, err)
			}
			cacheKeys[b] = mediaCacheKey(prompts[b], extras.mediaRowIndex(prompts[b], true), buf, embDim, rv)
		}
	}
	kvBatch := B
	if cacheN > 0 {
		kvBatch = cacheN
	}
	kvSpecForBudget := kvSpecFor(cfg, numLayers, nKVHeads, headDim, kvBatch, gemma4E, gemma4A, qwen35Hybrid)
	kvSlots, contextWhy, cerr := ResolveContextSlots(cfg, mr.RequestedContextLength, kvBudget, kvSpecForBudget, kvBytesPerFP32Byte(kvq))
	if cerr != nil {
		return nil, fmt.Errorf("GenerateBatched: %w", cerr)
	}
	if mr.Verbose {
		fmt.Fprintf(os.Stderr, "GenerateBatched: context length %s\n", contextWhy)
	}

	maxCtx := int(kvSlots)
	if maxPromptLen >= maxCtx {
		return nil, fmt.Errorf("GenerateBatched: prompt is %d tokens but this load's context length is %s -- trim the prompt/conversation history, or raise it with --context-length / --gpu-limit", maxPromptLen, contextWhy)
	}
	if room := maxCtx - maxPromptLen; maxNewTokens > room {
		fmt.Fprintf(os.Stderr, "GenerateBatched: warning: prompt (%d tokens) + requested max-tokens (%d) exceeds this load's context length %s; clamping max-tokens to %d. Generation stops there instead of silently losing context beyond it.\n",
			maxPromptLen, maxNewTokens, contextWhy, room)
		maxNewTokens = room
	}
	for b := range rowMax {
		rowMax[b] = min(rowMax[b], maxNewTokens)
	}
	for r := range allMax {
		allMax[r] = min(allMax[r], maxNewTokens)
	}

	// Choose the region window and how much of each prompt is already in it.
	// cacheReuse[b] tokens of row b are taken from the cache; all zero when
	// prefix caching is off, which is exactly the stateless behaviour.
	cacheR0 := 0
	var cacheSwaps [][2]int // regions the plan moved to put the rows side by side
	cacheReuse := make([]int, B)
	var chunks *chunkCall // persistent chunk store plan of this call (chunkstore_call.go), nil when off
	var chunkPool backend.DevicePtr
	var chunkRegionBytes int64
	defer func() { chunks.abort() }()
	if cacheN > 0 {
		geom := kvCacheGeometry{regions: cacheN, slots: int(kvSlots), quant: kvq, hybrid: recurrent, ringSlack: ringSlackOf(kvSpecForBudget, kvSlots)}
		mr.prefixKV.adopt(geom)
		mr.prefixKV.installParked(geom)
		// A measurement (AttnMass) needs every prefill row and its KV is no prompt of anyone else: it takes the region nobody wants and takes nothing from it.
		cacheR0, cacheReuse, cacheSwaps = mr.prefixKV.planOpts(cacheKeys, recurrent && padRowSkip, extras.AttnMass != nil)
		chunks = mr.chunkBegin(ctx, cacheKeys, cacheReuse, kvSpecForBudget, int(kvSlots), kvq, cfg, 0, recurrent, B == 1 || padRowSkip, extras)
	}
	maxPrefill := 0 // most positions any row still has to prefill
	for b := range prompts {
		if n := len(prompts[b]) - 1 - cacheReuse[b]; n > maxPrefill {
			maxPrefill = n
		}
	}
	// The longest prefix every request shares is prefilled once and copied (continuous batching).
	// A hybrid model's recurrent state belongs to the exact end of the prefix, so it shares nothing.
	sharedPrefix := 0
	if continuous {
		for _, p := range allPrompts {
			maxPrefill = max(maxPrefill, len(p)-1)
		}
		if !qwen35Hybrid && !qwen4 {
			sharedPrefix = len(allPrompts[0]) - 1
			for _, p := range allPrompts[1:] {
				sharedPrefix = min(sharedPrefix, commonPrefixLen(allPrompts[0], p), len(p)-1)
			}
			if sharedPrefix < MIN_PREFIX_REUSE_TOKENS {
				sharedPrefix = 0
			}
		}
	}

	var qwenNumVHeads, qwenNumKHeads, qwenDeltaHeadDim, qwenConvKernel, qwenConvDim int
	var qwenFullAttnKVOffsets, qwenDeltaStateOffsets, qwenDeltaHistOffsets map[int]uint64
	var qwenFullAttnTotalKFloats, qwenFullAttnKVPerSeqFloats, qwenFullAttnKVTotalFloats uint64
	var qwenDeltaTotalStateFloats, qwenDeltaTotalHistFloats uint64
	// recurrentStateFloats / recurrentHistFloats are the whole of the two pools, whichever architecture
	// laid them out: what a speculative round snapshots and restores.
	var recurrentStateFloats, recurrentHistFloats uint64
	if qwen35Hybrid {
		qwenNumVHeads = int(cfg.SSMTimeStepRank)
		qwenNumKHeads = int(cfg.SSMGroupCount)
		qwenDeltaHeadDim = int(cfg.SSMStateSize)
		qwenConvKernel = int(cfg.SSMConvKernel)
		qwenConvDim = 2*qwenNumKHeads*qwenDeltaHeadDim + qwenNumVHeads*qwenDeltaHeadDim
		qwenFullAttnKVOffsets, qwenFullAttnTotalKFloats, qwenFullAttnKVPerSeqFloats, qwenFullAttnKVTotalFloats =
			graphs.Qwen35FullAttnKVLayout(kvSlots, kvBatch, cfg.LayerIsLinearAttn, nKVHeads, headDim)
		qwenDeltaStateOffsets, qwenDeltaHistOffsets, qwenDeltaTotalStateFloats, qwenDeltaTotalHistFloats =
			graphs.Qwen35DeltaNetLayout(kvBatch, cfg.LayerIsLinearAttn, qwenNumVHeads, qwenDeltaHeadDim, qwenConvDim, qwenConvKernel)
		recurrentStateFloats, recurrentHistFloats = qwenDeltaTotalStateFloats, qwenDeltaTotalHistFloats
	}

	vocabSize := int(cfg.VocabularySize)
	if mr.Tokenizer != nil && mr.Tokenizer.VocabSize() > 0 {
		vocabSize = mr.Tokenizer.VocabSize()
	}
	headVocab := vocabSize
	if headVocab > 256000 {
		headVocab = 256000
	}
	if mr.lmHeadPtr == nil {
		mr.lmHeadPtr = mr.tokenEmbdPtr
		mr.lmHeadQuantType = mr.tokenEmbdQuantType
	}

	vmQuant := gprogram.QUANT_FP_32
	switch {
	case mr.tokenEmbdQuantType == backend.QUANT_BF_16:
		vmQuant = gprogram.QUANT_BF_16
	case mr.tokenEmbdQuantType == backend.QUANT_FP_16:
		vmQuant = gprogram.QUANT_FP_16
	case mr.quantization == "Q4_K" || mr.quantization == "Q4_K_M" || mr.tokenEmbdQuantType == backend.QUANT_Q_4_K:
		vmQuant = gprogram.QUANT_Q_4_K
	}

	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()

	driver := mr.Gpuer.Driver
	stream, err := driver.CreateStream()
	if err != nil || stream == nil {
		return nil, fmt.Errorf("GenerateBatched: create stream: %w", err)
	}
	defer driver.DestroyStream(stream)
	driverCtx := backend.DriverContext{Driver: driver, Stream: stream}

	withArch := func(p gengine.ActivationMemoryPlan, rows int) gengine.ActivationMemoryPlan {
		if moeStore {
			return p.WithMoE(rows, int(cfg.RoutedExperts), int(cfg.RoutedExpertsUsed), int(cfg.RoutedExpertFF), embDim)
		}
		return p
	}
	memPlan := withArch(gengine.CreateActivationMemoryPlan(embDim, interDim, 16, 4, 512, 4096, B).WithLoRA(B, mr.loraRank, mr.loraMaxOut), B)

	pleDim := 0
	pleQuantVal := vmQuant
	if gemma4E {
		pleDim = mr.pleDim
		pleQuantVal = graphs.ToVMQuant(mr.pleEmbedder.TokenEmbdQuantType(), vmQuant)
	}
	ropeThetaL := float32(0)
	if len(mr.layouts) > 0 {
		ropeThetaL = mr.layouts[0].RoPETheta
	}
	finalNormTypeVal := uint32(1)
	if len(mr.layouts) > 0 {
		finalNormTypeVal = uint32(mr.layouts[0].NormType)
	}
	normType := backend.NORM_TYPE_STANDARD
	if finalNormTypeVal == 0 {
		normType = backend.NORM_TYPE_GEMMA
	}

	// layerLimit > 0: the program carries only the first layerLimit layers while the model keeps its real layer count (graphs.LayerLimit; the attention measurement stops after its last weighted layer, attnmass.go).
	layerLimit := 0
	// inkling builds its stack from its own config, so the truncated numLayers a mid-stack tap (TapLayers) hands the
	// builders never reaches it; its unit is a layer VISIT (a looped layer is visited once per pass) and its limit is
	// graphs.LayerLimit, which is what layerLimit carries.
	if (inkling || qwen4) && extras.TapLayers > 0 {
		layerLimit = extras.TapLayers
	}
	// qwen4Cfg is the dispatch-shaped Qwen4 graph config of nb sequences of bs/nb rows each.
	qwen4Cfg := func(bs, nb int) graphs.Qwen4Config {
		qc := qwen4GraphConfig(cfg)
		qc.FallbackQuant, qc.BatchB, qc.RowsPerSeq, qc.PoolBatch, qc.KVSlots = vmQuant, nb, max(bs/max(nb, 1), 1), kvBatch, kvSlots
		qc.ExpertMatBytes, qc.ExpertQuant = uint32(mr.experts.matBytes), mr.experts.quant()
		if mr.experts.tier != nil && mr.hadamard != nil {
			qc.ExpertRotation = mr.hadamard.rot
		}
		return qc
	}
	var archBuildErr error // the first error of a graph builder that reports one (inkling)
	buildBatchedLayers := func(bld *gprogram.ProgramBuilder, mp gengine.ActivationMemoryPlan, bs, nb int) {
		graphs.LayerLimit = layerLimit
		defer func() { graphs.LayerLimit = 0 }()
		numLayers := numLayers
		if extras.TapLayers > 0 && extras.TapLayers < numLayers { // truncated prefill program for a mid-layer tap
			numLayers = extras.TapLayers
		}
		if qwen35Hybrid {
			rowsPerSeq := bs / nb
			if rowsPerSeq < 1 {
				rowsPerSeq = 1
			}
			qwenNumLayers := numLayers
			graphs.BuildQwen35BatchedKernel(bld, graphs.Qwen35Config{
				HiddenDim: embDim, InterDim: interDim,
				FullAttnNHeads: nHeads, FullAttnNKVHeads: nKVHeads, FullAttnHeadDim: headDim,
				NumVHeads: qwenNumVHeads, NumKHeads: qwenNumKHeads, DeltaHeadDim: qwenDeltaHeadDim, ConvKernel: qwenConvKernel,
				RopeTheta: ropeThetaL, FallbackQuant: vmQuant,
				BatchB: nb, RowsPerSeq: rowsPerSeq,
				Rotation: mr.hadamard.rotation(qwenDeltaHeadDim, qwenNumKHeads, qwenNumVHeads),
				LoRARank: mr.loraRank, LoRAMaxOut: mr.loraMaxOut,
			}, qwenNumLayers, mr.layouts, mr.residentLayers, mr.layerLogicalOffset,
				qwenFullAttnKVOffsets, qwenFullAttnTotalKFloats,
				qwenDeltaStateOffsets, qwenDeltaHistOffsets)
			return
		}
		if gemma4E {
			graphs.BuildGemma4EKernel(
				bld, mp, numLayers,
				embDim, interDim, nHeads, nKVHeads, headDim, pleDim,
				cfg.LayerIntermediateDims, cfg.LayerHeadCounts, cfg.LayerKVHeadCounts, cfg.LayerHeadDims,
				mr.layouts, mr.residentLayers, mr.layerLogicalOffset, vmQuant, bs, kvSlots,
				graphs.ToVMQuant(mr.TokenEmbdQuantType(), vmQuant), float32(30.0), uint32(256000), pleQuantVal,
			)
			return
		}
		if gemma4A {
			graphs.BuildGemma4ABatchedKernel(
				bld, mp, numLayers,
				embDim, interDim, nHeads, nKVHeads, headDim,
				cfg.LayerIntermediateDims, cfg.LayerHeadCounts, cfg.LayerKVHeadCounts, cfg.LayerHeadDims,
				mr.layouts, mr.residentLayers, mr.layerLogicalOffset, vmQuant, bs, kvSlots,
			)
			return
		}
		if inkling {
			ic := inklingGraphConfig(cfg)
			ic.FallbackQuant, ic.BatchB, ic.RowsPerSeq, ic.PoolBatch, ic.KVSlots = vmQuant, nb, max(bs/max(nb, 1), 1), kvBatch, kvSlots
			ic.ExpertMatBytes = uint32(mr.experts.matBytes)
			if _, err := graphs.BuildInklingBatchedKernel(bld, mp, ic, mr.layouts, mr.residentLayers, mr.layerLogicalOffset); err != nil && archBuildErr == nil {
				archBuildErr = err
			}
			return
		}
		if qwen4 {
			if _, err := graphs.BuildQwen4BatchedKernel(bld, mp, qwen4Cfg(bs, nb), mr.layouts, mr.residentLayers, mr.layerLogicalOffset); err != nil && archBuildErr == nil {
				archBuildErr = err
			}
			return
		}
		if flint {
			graphs.BuildFlintBatchedKernel(bld, mp, numLayers, graphs.FlintConfig{
				HiddenDim: embDim, NHeads: nHeads, NKVHeads: nKVHeads, HeadDim: headDim, RopeTheta: ropeThetaL,
				FallbackQuant: vmQuant, BatchSize: bs, KVSlots: kvSlots,
				NumExperts: int(cfg.RoutedExperts), TopK: int(cfg.RoutedExpertsUsed), ExpertInter: int(cfg.RoutedExpertFF),
				Sigmoid: cfg.RouterSigmoid, Renorm: cfg.RouterRenorm, RouterScale: cfg.RouterScale,
				ExpertMatBytes: uint32(mr.experts.matBytes), ExpertQuant: gprogram.QUANT_Q_4_1,
			}, mr.layouts, mr.residentLayers, mr.layerLogicalOffset)
			return
		}
		graphs.BuildLlamaBatchedKernel(
			bld, mp, numLayers,
			embDim, interDim, nHeads, nKVHeads, headDim,
			ropeThetaL, mr.layouts, mr.residentLayers, mr.layerLogicalOffset, vmQuant, bs, kvSlots,
		)
	}

	var ownedBufs []backend.DevicePtr
	own := func(p backend.DevicePtr) backend.DevicePtr {
		if p != nil {
			ownedBufs = append(ownedBufs, p)
		}
		return p
	}
	defer func() {
		_ = driver.SynchronizeDevice()
		for _, b := range ownedBufs {
			_ = driver.Free(b)
		}
	}()

	// The per-step programs outside the layer ICB (token-embedding lookup in front of the layers, final norm + LM head + top-k behind them) are
	// recorded once per shape and replayed: the caches live as long as the buffers their programs address.
	embedProgs := backend.NewProgramCache[embedProgKey](nil)
	headProgs := backend.NewProgramCache[headProgKey](nil)
	defer func() {
		_ = driver.SynchronizeDevice()
		embedProgs.Release()
		headProgs.Release()
	}()

	var pinnedByLayer map[int]blocks.FFNPinnedSplit
	if mr.pinnedStore != nil {
		pinnedByLayer = make(map[int]blocks.FFNPinnedSplit, numLayers)
		for l := 0; l < numLayers; l++ {
			gateOff, gateRows, upOff, upRows, downOff, downRows, ok := mr.pinnedStore.Layer(l)
			if !ok {
				continue
			}
			pinnedByLayer[l] = blocks.FFNPinnedSplit{
				GateOff: uint64(gateOff), GateRows: gateRows,
				UpOff: uint64(upOff), UpRows: upRows,
				DownOff: uint64(downOff), DownRows: downRows,
			}
		}
	}
	buildLayeredBatched := func(mp gengine.ActivationMemoryPlan, bs int) (gengine.LayeredPrograms, error) {
		// The layer programs of an image-bearing prompt rotate by the three M-RoPE axes, as the resident program does.
		graphs.UseMRoPE, graphs.MRoPESections = mropeActive, extras.MRoPESections
		defer func() { graphs.UseMRoPE, graphs.MRoPESections = false, [2]int{} }()
		numLayers := numLayers
		if extras.TapLayers > 0 && extras.TapLayers < numLayers { // truncated programs for a mid-layer tap, as buildBatchedLayers: the tap reads the hidden state after layer TapLayers
			numLayers = extras.TapLayers
		}
		if qwen35Hybrid {
			rowsPerSeq := bs / B
			if rowsPerSeq < 1 {
				rowsPerSeq = 1
			}
			qwenNumLayers := numLayers
			return graphs.BuildQwen35Layered(graphs.Qwen35Config{
				HiddenDim: embDim, InterDim: interDim,
				FullAttnNHeads: nHeads, FullAttnNKVHeads: nKVHeads, FullAttnHeadDim: headDim,
				NumVHeads: qwenNumVHeads, NumKHeads: qwenNumKHeads, DeltaHeadDim: qwenDeltaHeadDim, ConvKernel: qwenConvKernel,
				RopeTheta: ropeThetaL, FallbackQuant: vmQuant,
				BatchB: B, RowsPerSeq: rowsPerSeq,
				Rotation: mr.hadamard.rotation(qwenDeltaHeadDim, qwenNumKHeads, qwenNumVHeads),
				LoRARank: mr.loraRank, LoRAMaxOut: mr.loraMaxOut,
				PinnedByLayer: pinnedByLayer,
			}, qwenNumLayers, mr.layouts, mr.residentLayers, mr.layerLogicalOffset,
				qwenFullAttnKVOffsets, qwenFullAttnTotalKFloats,
				qwenDeltaStateOffsets, qwenDeltaHistOffsets)
		}
		if inkling {
			// inkling counts layer VISITS, so a mid-stack tap is graphs.LayerLimit for it, exactly as in
			// buildBatchedLayers -- the truncated numLayers above is not its unit.
			graphs.LayerLimit = layerLimit
			defer func() { graphs.LayerLimit = 0 }()
			ic := inklingGraphConfig(cfg)
			nb := B
			ic.FallbackQuant, ic.BatchB, ic.RowsPerSeq, ic.PoolBatch, ic.KVSlots = vmQuant, nb, max(bs/max(nb, 1), 1), kvBatch, kvSlots
			ic.ExpertMatBytes = uint32(mr.experts.matBytes)
			return graphs.BuildInklingLayeredKernel(mp, ic, mr.layouts, mr.residentLayers, mr.layerLogicalOffset)
		}
		if qwen4 {
			graphs.LayerLimit = layerLimit
			defer func() { graphs.LayerLimit = 0 }()
			return graphs.BuildQwen4LayeredKernel(mp, qwen4Cfg(bs, B), mr.layouts, mr.residentLayers, mr.layerLogicalOffset)
		}
		if gemma4E {
			return graphs.BuildGemma4ELayered(
				mp, numLayers, embDim, interDim, nHeads, nKVHeads, headDim, pleDim,
				cfg.LayerIntermediateDims, cfg.LayerHeadCounts, cfg.LayerKVHeadCounts, cfg.LayerHeadDims,
				mr.layouts, mr.residentLayers, mr.layerLogicalOffset, vmQuant, bs,
				graphs.ToVMQuant(mr.tokenEmbdQuantType, vmQuant), pleQuantVal,
				0, 0, 0, 0,
				graphs.ToVMQuant(mr.lmHeadQuantType, vmQuant), float32(cfg.FinalLogitSoftcapping), finalNormTypeVal,
				pinnedByLayer, kvSlots,
			)
		}
		if gemma4A {
			return graphs.BuildGemma4ALayered(
				mp, numLayers, embDim, interDim, nHeads, nKVHeads, headDim,
				cfg.LayerIntermediateDims, cfg.LayerHeadCounts, cfg.LayerKVHeadCounts, cfg.LayerHeadDims,
				mr.layouts, mr.residentLayers, mr.layerLogicalOffset, vmQuant, bs, kvSlots, pinnedByLayer,
			)
		}
		if flint {
			return gengine.LayeredPrograms{}, fmt.Errorf("GenerateBatched: flint has no layer-by-layer graph, so it cannot stream; raise --gpu-limit-mb until the model is resident")
		}
		return graphs.BuildLlamaLayered(
			mp, numLayers, embDim, interDim, nHeads, nKVHeads, headDim,
			ropeThetaL, mr.layouts, mr.residentLayers, mr.layerLogicalOffset, vmQuant, bs, kvSlots, pinnedByLayer,
		)
	}
	var layeredDecode gengine.LayeredPrograms
	if streamNative {
		var derr error
		if layeredDecode, derr = buildLayeredBatched(memPlan, B); derr != nil {
			return nil, fmt.Errorf("GenerateBatched: build layered decode: %w", derr)
		}
	}

	// tileFor is how many positions per row one prefill dispatch takes while n rows
	// are in flight and the longest of them has promptLen-1 positions left. The
	// rows of a dispatch share the MMA row budget, so fewer rows get longer tiles.
	tileFor := func(promptLen, n int) int {
		rowCeil := prefillMaxRows
		if n > 1 {
			rowCeil = prefillMaxRows / n
		}
		t := choosePrefillTileFixed(promptLen, rowCeil, tileFixedRows)
		if prefillTileForce > 0 {
			t = prefillTileForce
			if lim := ((promptLen + MMA_TILE_ROWS - 1) / MMA_TILE_ROWS) * MMA_TILE_ROWS; t > lim {
				t = lim
			}
			for t > 1 && n*t > prefillMaxRows {
				t = (t + 1) / 2
			}
		}
		if t < 1 {
			t = 1
		}
		return t
	}
	T := tileFor(maxPrefill+1, B)
	BT := B * T
	memPlanP := withArch(gengine.CreateActivationMemoryPlan(embDim, interDim, 16, 4, 512, 4096, BT).WithLoRA(BT, mr.loraRank, mr.loraMaxOut), BT)
	graphs.UseMRoPE = mropeActive
	graphs.MRoPESections = extras.MRoPESections
	pb := gprogram.NewProgramBuilder()
	var attn *attnMassRun // the attention measurement tap (attnmass.go): off unless the caller asks
	if extras.AttnMass != nil {
		if B != 1 {
			return nil, fmt.Errorf("GenerateBatched: AttnMass measures one sequence per call (got %d)", B)
		}
		extras.AttnMass.StoppedAfter = 0
		attnMassBuildOn()
	}
	buildBatchedLayers(pb, memPlanP, BT, B)
	if extras.AttnMass != nil {
		var aerr error
		if attn, aerr = attnMassBuildOff(extras.AttnMass); aerr != nil {
			return nil, aerr
		}
		// Layers behind the last weighted one cannot change the reduced vector: build the program again without them (attnMassStopLayers: where the slot of the last weight sits). The KV of the layers left out is not written, so the prefix cache is cleared afterwards.
		if limit := attnMassStopLayers(extras.AttnMass.Layers, attn.lastWeighted(), numLayers, qwen35Hybrid); !extras.AttnMass.Detail && mr.chunk.store == nil && limit > 0 {
			pb = gprogram.NewProgramBuilder()
			layerLimit = limit
			attnMassBuildOn()
			buildBatchedLayers(pb, memPlanP, BT, B)
			layerLimit = 0
			if attn, aerr = attn.cutTo(); aerr != nil {
				return nil, aerr
			}
			extras.AttnMass.StoppedAfter = limit
		}
		if aerr = attn.begin(driver); aerr != nil {
			return nil, aerr
		}
		own(attn.buf)
	}
	graphs.UseMRoPE = false
	graphs.MRoPESections = [2]int{}
	var layeredPrefill gengine.LayeredPrograms
	if streamNative {
		// A streamed model prefills with one program per layer (streamLayers). The attention measurement taps those programs exactly as the one program of a resident model: same
		// layers, same slots (numbered across the programs in build order), the same accumulator buffer (prefillBufs.AttnMass), and the same early stop (graphs.LayerLimit).
		if attn != nil {
			attnMassBuildOn()
			graphs.LayerLimit = extras.AttnMass.StoppedAfter
		}
		var lperr error
		layeredPrefill, lperr = buildLayeredBatched(memPlanP, BT)
		graphs.LayerLimit = 0
		if attn != nil {
			if got := takeAttnMassLayers(); lperr == nil && len(got) != attn.cfg.NSlots {
				lperr = fmt.Errorf("AttnMass: the per-layer programs carry %d tapped layers, the weights cover %d", len(got), attn.cfg.NSlots)
			}
		}
		if lperr != nil {
			return nil, fmt.Errorf("GenerateBatched: build layered prefill: %w", lperr)
		}
	}
	prefillProg, perr := pb.Build()
	if perr == nil {
		perr = archBuildErr
	}
	if perr != nil {
		return nil, fmt.Errorf("GenerateBatched: build prefill program: %w", perr)
	}

	dNormBuf, e1 := driver.Alloc(int64(decodeRows) * int64(embDim) * 4)
	dLogits, e2 := driver.Alloc(int64(decodeRows) * int64(headVocab) * 4)
	if e1 != nil || e2 != nil || dNormBuf == nil || dLogits == nil {
		return nil, fmt.Errorf("GenerateBatched: alloc LM-head tail buffers")
	}
	own(dNormBuf)
	own(dLogits)

	constrainer := extras.Grammar
	defer constrainer.Close(driverCtx)

	topKFilter := 256
	greedyNoPenalty := true
	for _, rc := range allCfg {
		greedyNoPenalty = greedyNoPenalty && rc.Temperature <= 0 &&
			rc.RepetitionPenalty <= 1.0 &&
			rc.FrequencyPenalty == 0 &&
			rc.PresencePenalty == 0
	}
	if greedyNoPenalty && constrainer == nil {
		// A grammar chooses among the candidates, so it needs more than the best one.
		topKFilter = 1
	}
	if topKFilter > headVocab {
		topKFilter = headVocab
	}
	if topKFilter > backend.SamplerMaxCandidates {
		topKFilter = backend.SamplerMaxCandidates // the device sampler keeps one thread per candidate
	}
	dTopV, e3 := driver.Alloc(int64(decodeRows) * int64(topKFilter) * 4)
	dTopI, e4 := driver.Alloc(int64(decodeRows) * int64(topKFilter) * 4)
	if e3 != nil || e4 != nil || dTopV == nil || dTopI == nil {
		return nil, fmt.Errorf("GenerateBatched: alloc top-K filter buffers")
	}
	own(dTopV)
	own(dTopI)
	histCap := samplerHistCap(allCfg, allMax)
	smp, smpErr := newDeviceSampler(driver, mr.Gpuer.Engine, B, specT, topKFilter, histCap, samplerSeed(allCfg), own)
	if smpErr != nil {
		return nil, fmt.Errorf("GenerateBatched: %w", smpErr)
	}
	defer func() {
		_ = driver.SynchronizeDevice()
		smp.release()
	}()
	var kOff []uint64
	var totalKFloats, perSeqFloats, totalFloats uint64
	var treeRegions []kvRegion                // every K/V plane of the pool, for tree-path compaction
	layerShape := func(j int) (nKV, hd int) { // the head count and head dim the graph uses for layer j
		nKV, hd = nKVHeads, headDim
		if j < len(cfg.LayerKVHeadCounts) && cfg.LayerKVHeadCounts[j] > 0 {
			nKV = int(cfg.LayerKVHeadCounts[j])
		}
		if j < len(mr.layouts) && mr.layouts[j].HeadDim > 0 {
			hd = int(mr.layouts[j].HeadDim)
		} else if j < len(cfg.LayerHeadDims) && cfg.LayerHeadDims[j] > 0 {
			hd = int(cfg.LayerHeadDims[j])
		}
		return nKV, hd
	}
	switch {
	case gemma4E:
		l := graphs.Gemma4EBatchedKVLayout(kvSlots, kvBatch, numLayers, nKVHeads, headDim, int(cfg.SlidingWindow), cfg.LayerIsSWA)
		kOff, totalKFloats, perSeqFloats, totalFloats = l.KOffsets, l.TotalKFloats, l.PerSeqFloats, l.TotalFloats
		treeRegions = treeKVRegions(l, layerShape)
	case gemma4A:
		l := graphs.Gemma4ABatchedKVLayout(kvSlots, kvBatch, numLayers, nKVHeads, headDim, int(cfg.SlidingWindow), cfg.LayerIsSWA)
		perSeqFloats, totalFloats = l.PerSeqFloats, l.TotalFloats
		treeRegions = treeKVRegions(l, layerShape)
	case qwen35Hybrid:
		perSeqFloats, totalFloats = qwenFullAttnKVPerSeqFloats, qwenFullAttnKVTotalFloats
	case qwen4:
		l := kvlayout.Build(graphs.Qwen4KVSpec(qwen4GraphConfig(cfg), kvSlots, kvBatch))
		perSeqFloats, totalFloats = l.PerSeqFloats, l.TotalFloats
	case inkling:
		ic := inklingGraphConfig(cfg)
		ic.KVSlots = kvSlots
		l := graphs.InklingKVLayout(ic, kvBatch, cfg.LayerIsSWA)
		perSeqFloats, totalFloats = l.PerSeqFloats, l.TotalFloats
	default:
		l := graphs.LlamaBatchedKVLayout(kvSlots, kvBatch, numLayers, nKVHeads, headDim, graphs.SlidingWindowFor(cfg.LayerIsSWA, int(cfg.SlidingWindow)))
		perSeqFloats, totalFloats = l.PerSeqFloats, l.TotalFloats
		treeRegions = treeKVRegions(l, layerShape)
	}
	var keyPool, qPool backend.DevicePtr
	var kvChunks kvcache.WeightChunks
	if kvq == "" && kOff != nil && int64(totalFloats)*4 > kvcache.KV_CHUNK_SAFETY_BYTES && kOffStrictlyIncreasing(kOff, totalKFloats) {
		regionBytes := buildKVRegionBytes(kOff, totalKFloats, B)
		var kcErr error
		kvChunks, kcErr = mr.kvChunkPool.ensure(driverCtx, regionBytes)
		if kcErr != nil {
			return nil, fmt.Errorf("GenerateBatched: chunked KV pool (%d floats): %w", totalFloats, kcErr)
		}
	} else if kvq != "" {
		// One quantized pool replaces the fp32 one for prefill AND decode: every
		// float offset the graph uses maps to a block offset / 32.
		var kerr error
		qBytes := int64(totalFloats/32) * int64(kvBlockBytes(kvq))
		qPool, kerr = mr.kvPool.ensure(driverCtx, mr.Gpuer.Engine, qBytes)
		if kerr != nil {
			return nil, fmt.Errorf("GenerateBatched: %s KV pool (%d floats): %w", kvq, totalFloats, kerr)
		}
	} else {
		var kerr error
		keyPool, kerr = mr.kvPool.ensure(driverCtx, mr.Gpuer.Engine, int64(totalFloats)*4)
		if kerr != nil {
			return nil, fmt.Errorf("GenerateBatched: KV pool (%d floats): %w", totalFloats, kerr)
		}
	}

	// Bind the cache to this pool and run the window of regions the plan chose.
	// Rows 0..B-1 address regions 0..B-1 of whatever base pointer the buffers
	// carry, so shifting the base pointer by cacheR0 regions puts them on regions
	// cacheR0..cacheR0+B-1 without touching a single kernel.
	cacheOK := false
	if cacheN > 0 {
		if kvChunks.Buffers != nil && len(kvChunks.Buffers) > 0 {
			return nil, fmt.Errorf("GenerateBatched: the KV cache regions (%d floats) exceed one buffer; lower the KV budget or use a quantized KV cache", totalFloats)
		}
		poolPtr, regionBytes, totalBytes := keyPool, int64(perSeqFloats)*4, int64(totalFloats)*4
		if kvq != "" {
			blk := int64(kvBlockBytes(kvq))
			poolPtr, regionBytes, totalBytes = qPool, int64(perSeqFloats/32)*blk, int64(totalFloats/32)*blk
		}
		chunkPool, chunkRegionBytes = poolPtr, regionBytes
		mr.prefixKV.mu.Lock()
		mr.prefixKV.regionBytes = regionBytes
		mr.prefixKV.mu.Unlock()
		parkErr := mr.prefixKV.uploadParked(driverCtx.Driver, poolPtr, regionBytes)
		if parkErr != nil {
			fmt.Fprintf(os.Stderr, "[KV] parked cache dropped: %v\n", parkErr)
		}
		if !mr.prefixKV.bindPool(poolPtr.Uintptr()) || parkErr != nil {
			// The pool was freed or reallocated since the plan was made: nothing
			// it described is still there.
			cacheR0, cacheReuse, maxPrefill = 0, make([]int, B), maxPromptLen-1
			chunks.abort()
			chunks = nil
			mr.prefixKV.invalidate(0, cacheN)
			cacheSwaps = nil
		} else if len(cacheSwaps) > 0 {
			// Carry out on the pool the swaps the plan made on the entries, so each row's
			// region holds its own conversation.
			tmp, terr := driver.Alloc(regionBytes)
			if terr != nil || tmp == nil {
				mr.prefixKV.invalidate(0, cacheN)
				return nil, fmt.Errorf("GenerateBatched: alloc region swap buffer: %v", terr)
			}
			own(tmp)
			for _, sw := range cacheSwaps {
				a, bb := int64(sw[0])*regionBytes, int64(sw[1])*regionBytes
				for _, step := range []func() error{
					func() error { return driver.MemcpyD2D(tmp, 0, poolPtr, a, regionBytes) },
					func() error { return driver.MemcpyD2D(poolPtr, a, poolPtr, bb, regionBytes) },
					func() error { return driver.MemcpyD2D(poolPtr, bb, tmp, 0, regionBytes) },
				} {
					if derr := step(); derr != nil {
						mr.prefixKV.invalidate(0, cacheN)
						return nil, fmt.Errorf("GenerateBatched: move cache region: %w", derr)
					}
				}
			}
			if err := driver.SynchronizeDevice(); err != nil {
				mr.prefixKV.invalidate(0, cacheN)
				return nil, fmt.Errorf("GenerateBatched: move cache regions: %w", err)
			}
		}
		chunks.load(poolPtr, regionBytes, cacheR0, cacheReuse)
		shift := int64(cacheR0) * regionBytes
		if kvq != "" {
			qPool = qPool.Offset(shift, totalBytes-shift)
		} else {
			keyPool = keyPool.Offset(shift, totalBytes-shift)
		}
		defer func() {
			if !cacheOK {
				mr.prefixKV.invalidate(cacheR0, B)
			}
		}()
	}

	var deltaStatePool, deltaHistPool backend.DevicePtr
	var deltaStateBase, deltaHistBase backend.DevicePtr // the pools whole, before a prefix-cache window shifts them
	var deltaIO *recurrentRegionIO
	var newCkpts [][]kvCkpt                    // hybrid prefix cache: checkpoints this call took, per row
	var inklingStateRow, inklingHistRow uint64 // per-sequence strides of the two inkling conv-history pools
	var inklingConvOffs [][4]uint64            // per slot: K, V (state pool), attention / FFN output (history pool) sites
	var qwen4Sites []graphs.Qwen4StateSite     // the per-sequence sites of the two Qwen4 recurrent pools
	var qwen4StateRow, qwen4HistRow uint64     // floats per sequence of every site of the two Qwen4 pools
	if inkling {
		ic := inklingGraphConfig(cfg)
		var stateTotal, histTotal uint64
		inklingConvOffs, stateTotal, histTotal = graphs.InklingConvLayout(ic, kvBatch)
		inklingStateRow, inklingHistRow = graphs.InklingConvRowFloats(ic)
		recurrentStateFloats, recurrentHistFloats = stateTotal, histTotal
		// With prefix caching the pools hold one region per cached sequence and have to survive from call to
		// call, so they are zeroed only when freshly allocated and every row is set up explicitly below.
		// Without it a call starts all its sequences from empty histories.
		mr.deltaStatePool.zeroOnlyWhenFresh = cacheN > 0
		mr.deltaHistPool.zeroOnlyWhenFresh = cacheN > 0
		var derr1, derr2 error
		deltaStatePool, derr1 = mr.deltaStatePool.ensure(driverCtx, mr.Gpuer.Engine, int64(stateTotal)*4)
		deltaHistPool, derr2 = mr.deltaHistPool.ensure(driverCtx, mr.Gpuer.Engine, int64(histTotal)*4)
		if derr1 != nil || derr2 != nil {
			return nil, fmt.Errorf("GenerateBatched: inkling conv-history pools: %v / %v", derr1, derr2)
		}
		deltaStateBase, deltaHistBase = deltaStatePool, deltaHistPool
		if cacheN > 0 {
			deltaIO = newInklingRecurrentIO(driverCtx, deltaStatePool, deltaHistPool, inklingConvOffs, inklingStateRow, inklingHistRow)
			for i := 0; i < B; i++ {
				region := cacheR0 + i
				if cacheReuse[i] > 0 {
					blob := mr.prefixKV.checkpointAt(region, cacheReuse[i])
					if blob == nil {
						return nil, fmt.Errorf("GenerateBatched: prefix cache planned a reuse of %d tokens but region %d holds no checkpoint there", cacheReuse[i], region)
					}
					if err := deltaIO.load(region, blob); err != nil {
						return nil, fmt.Errorf("GenerateBatched: %w", err)
					}
				} else if err := deltaIO.zero(region); err != nil {
					return nil, fmt.Errorf("GenerateBatched: %w", err)
				}
			}
			// Rows 0..B-1 address regions 0..B-1 of whatever base the pools carry.
			deltaStatePool = deltaStatePool.Offset(int64(cacheR0)*int64(inklingStateRow)*4, int64(stateTotal)*4-int64(cacheR0)*int64(inklingStateRow)*4)
			deltaHistPool = deltaHistPool.Offset(int64(cacheR0)*int64(inklingHistRow)*4, int64(histTotal)*4-int64(cacheR0)*int64(inklingHistRow)*4)
		}
	}
	if qwen35Hybrid {
		// With prefix caching the pools hold one slot per region that has to
		// survive from call to call, so they are zeroed only when freshly
		// allocated and each row of a call is set up explicitly below. Without it
		// the whole pool is zeroed every call, as before.
		mr.deltaStatePool.zeroOnlyWhenFresh = cacheN > 0
		mr.deltaHistPool.zeroOnlyWhenFresh = cacheN > 0
		var derr1, derr2 error
		deltaStatePool, derr1 = mr.deltaStatePool.ensure(driverCtx, mr.Gpuer.Engine, int64(qwenDeltaTotalStateFloats)*4)
		deltaHistPool, derr2 = mr.deltaHistPool.ensure(driverCtx, mr.Gpuer.Engine, int64(qwenDeltaTotalHistFloats)*4)
		if derr1 != nil || derr2 != nil {
			return nil, fmt.Errorf("GenerateBatched: DeltaNet state/history pools: %v / %v", derr1, derr2)
		}
		deltaStateBase, deltaHistBase = deltaStatePool, deltaHistPool
		if cacheN > 0 {
			perSeqState := uint64(qwenNumVHeads * qwenDeltaHeadDim * qwenDeltaHeadDim)
			perSeqHist := uint64(qwenConvDim * (qwenConvKernel - 1))
			deltaIO = newQwenRecurrentIO(driverCtx, deltaStatePool, deltaHistPool, qwenDeltaStateOffsets, qwenDeltaHistOffsets, perSeqState, perSeqHist)
			for i := 0; i < B; i++ {
				region := cacheR0 + i
				if cacheReuse[i] > 0 {
					blob := mr.prefixKV.checkpointAt(region, cacheReuse[i])
					if blob == nil {
						return nil, fmt.Errorf("GenerateBatched: prefix cache planned a hybrid reuse of %d tokens but region %d holds no checkpoint there", cacheReuse[i], region)
					}
					if err := deltaIO.load(region, blob); err != nil {
						return nil, fmt.Errorf("GenerateBatched: %w", err)
					}
				} else if err := deltaIO.zero(region); err != nil {
					return nil, fmt.Errorf("GenerateBatched: %w", err)
				}
			}
			// Rows 0..B-1 address regions 0..B-1 of whatever base the pools carry.
			deltaStatePool = deltaStatePool.Offset(int64(cacheR0)*int64(perSeqState)*4, int64(qwenDeltaTotalStateFloats)*4-int64(cacheR0)*int64(perSeqState)*4)
			deltaHistPool = deltaHistPool.Offset(int64(cacheR0)*int64(perSeqHist)*4, int64(qwenDeltaTotalHistFloats)*4-int64(cacheR0)*int64(perSeqHist)*4)
		}
	}
	if qwen4 {
		// Every site of a pool holds the same floats per sequence (graphs.Qwen4Config.ConvTaps), so a window of regions
		// is a shift of the pool bases, exactly as for the hybrid.
		var stateTotal, histTotal uint64
		qc := qwen4GraphConfig(cfg)
		qwen4StateRow, qwen4HistRow = qc.StateFloats(), qc.HistFloats()
		qwen4Sites, stateTotal, histTotal = graphs.Qwen4StateLayout(qc, kvBatch)
		recurrentStateFloats, recurrentHistFloats = stateTotal, histTotal
		mr.deltaStatePool.zeroOnlyWhenFresh = cacheN > 0
		mr.deltaHistPool.zeroOnlyWhenFresh = cacheN > 0
		var derr1, derr2 error
		deltaStatePool, derr1 = mr.deltaStatePool.ensure(driverCtx, mr.Gpuer.Engine, int64(stateTotal)*4)
		deltaHistPool, derr2 = mr.deltaHistPool.ensure(driverCtx, mr.Gpuer.Engine, int64(histTotal)*4)
		if derr1 != nil || derr2 != nil {
			return nil, fmt.Errorf("GenerateBatched: Qwen4 recurrent pools: %v / %v", derr1, derr2)
		}
		deltaStateBase, deltaHistBase = deltaStatePool, deltaHistPool
		deltaIO = newQwen4RecurrentIO(driverCtx, deltaStatePool, deltaHistPool, qwen4Sites)
		if cacheN > 0 {
			for i := 0; i < B; i++ {
				region := cacheR0 + i
				if cacheReuse[i] > 0 {
					blob := mr.prefixKV.checkpointAt(region, cacheReuse[i])
					if blob == nil {
						return nil, fmt.Errorf("GenerateBatched: prefix cache planned a reuse of %d tokens but region %d holds no checkpoint there", cacheReuse[i], region)
					}
					if err := deltaIO.load(region, blob); err != nil {
						return nil, fmt.Errorf("GenerateBatched: %w", err)
					}
				} else if err := deltaIO.zero(region); err != nil {
					return nil, fmt.Errorf("GenerateBatched: %w", err)
				}
			}
			deltaStatePool = deltaStatePool.Offset(int64(cacheR0)*int64(qwen4StateRow)*4, int64(stateTotal)*4-int64(cacheR0)*int64(qwen4StateRow)*4)
			deltaHistPool = deltaHistPool.Offset(int64(cacheR0)*int64(qwen4HistRow)*4, int64(histTotal)*4-int64(cacheR0)*int64(qwen4HistRow)*4)
		}
	}

	if len(kvChunks.Buffers) > 0 || (keyPool == nil && qPool == nil) || len(treeRegions) == 0 {
		treeCap = 0 // trees need one plain KV pool
	}
	// A tree tile's sequence-position buffer carries five blocks (treeTileLayout).
	dSeqPos, _ := driver.Alloc(int64(max(BT, decodeRows)) * 4 * 5)
	if dSeqPos == nil {
		return nil, fmt.Errorf("GenerateBatched: alloc seq-pos buffer")
	}
	own(dSeqPos)
	treePool, treeBlockBytes := keyPool, 0 // the KV pool tree-path compaction moves rows in
	if kvq != "" {
		treePool, treeBlockBytes = qPool, kvBlockBytes(kvq)
	}
	var treeSeq treeTileLayout // non-nil while a tree verify tile is in flight
	var treeSeqBuf treeTileLayout
	var treeEng treeCompactor
	var dTreeTab, dTreeMoves backend.DevicePtr
	if treeCap > 0 {
		treeSeqBuf = make(treeTileLayout, 5*max(BT, decodeRows))
		treeEng, _ = mr.Gpuer.Engine.(treeCompactor)
		tab := make([]int64, 0, 5*len(treeRegions))
		for _, r := range treeRegions {
			tab = append(tab, r.off, r.nKV, r.hd, r.slots, r.ring)
		}
		var e1, e2 error
		dTreeTab, e1 = driver.Alloc(int64(len(tab)) * 8)
		dTreeMoves, e2 = driver.Alloc(int64(B) * int64(1+2*treeCap) * 4)
		if e1 != nil || e2 != nil || dTreeTab == nil || dTreeMoves == nil || treeEng == nil {
			treeCap = 0
		} else {
			own(dTreeTab)
			own(dTreeMoves)
			if err := driver.MemcpyH2D(dTreeTab, unsafe.Slice((*byte)(unsafe.Pointer(&tab[0])), len(tab)*8)); err != nil {
				return nil, fmt.Errorf("GenerateBatched: upload tree KV table: %w", err)
			}
		}
	}

	var dMRoPEPositions backend.DevicePtr
	if mropeActive {
		dMRoPEPositions, _ = driver.Alloc(3 * int64(max(BT, decodeRows)) * 4)
		if dMRoPEPositions == nil {
			return nil, fmt.Errorf("GenerateBatched: alloc M-RoPE position buffer")
		}
		own(dMRoPEPositions)
	}

	// The activation pool must fit the widest dispatch of the call: a prefill tile or
	// a speculative round, whichever has more rows, and the one-token programs.
	memPlanWide := withArch(gengine.CreateActivationMemoryPlan(embDim, interDim, 16, 4, 512, 4096, max(BT, decodeRows)).WithLoRA(max(BT, decodeRows), mr.loraRank, mr.loraMaxOut), max(BT, decodeRows))
	actFloatsMax := max(int(memPlan.TotalAllocFloats), int(memPlanP.TotalAllocFloats), int(memPlanWide.TotalAllocFloats))
	var qwenDecodeScratch, qwenPrefillScratch graphs.Qwen35Scratch
	if qwen35Hybrid {
		convDim := qwenConvDim
		qwenDecodeScratch = graphs.CreateQwen35Scratch(embDim, interDim, nHeads, nKVHeads, headDim, qwenNumVHeads, qwenNumKHeads, qwenDeltaHeadDim, convDim, B, B).WithLoRA(B, mr.loraRank, mr.loraMaxOut)
		qwenPrefillScratch = graphs.CreateQwen35Scratch(embDim, interDim, nHeads, nKVHeads, headDim, qwenNumVHeads, qwenNumKHeads, qwenDeltaHeadDim, convDim, B, max(BT, decodeRows)).WithLoRA(max(BT, decodeRows), mr.loraRank, mr.loraMaxOut)
		if int(qwenDecodeScratch.TotalFloats) > actFloatsMax {
			actFloatsMax = int(qwenDecodeScratch.TotalFloats)
		}
		if int(qwenPrefillScratch.TotalFloats) > actFloatsMax {
			actFloatsMax = int(qwenPrefillScratch.TotalFloats)
		}
	}
	if qwen4 {
		for _, r := range []int{B, BT, max(BT, decodeRows)} {
			mp := withArch(gengine.CreateActivationMemoryPlan(embDim, interDim, 16, 4, 512, 4096, r).WithLoRA(r, mr.loraRank, mr.loraMaxOut), r)
			actFloatsMax = max(actFloatsMax, int(graphs.CreateQwen4Scratch(qwen4Cfg(r, 1), mp).TotalFloats))
		}
	}
	if inkling {
		ic := inklingGraphConfig(cfg)
		for _, r := range []int{B, BT, max(BT, decodeRows)} {
			mp := withArch(gengine.CreateActivationMemoryPlan(embDim, interDim, 16, 4, 512, 4096, r).WithLoRA(r, mr.loraRank, mr.loraMaxOut), r)
			actFloatsMax = max(actFloatsMax, int(graphs.CreateInklingScratch(ic, mp, r).TotalFloats))
		}
	}
	if err := mr.EnsureBuffers(actFloatsMax * 4); err != nil {
		return nil, fmt.Errorf("GenerateBatched: ensure activation buffers: %w", err)
	}

	dActPool := mr.actPool
	if dActPool == nil {
		return nil, fmt.Errorf("GenerateBatched: no activation pool")
	}

	layerBufs := gengine.VMBuffers{Weights: mr.residentLayers[0], WeightChunks: mr.weightChunks, KV: keyPool, KVChunks: kvChunks, SeqPos: dSeqPos, HadamardSigns: mr.hadamard.signsPtr(), LoRA: mr.loraPool,
		KVQuant: qPool, KVQuantFmt: kvq, KVQuantBlkBytes: kvBlockBytes(kvq)}
	if recurrent {
		layerBufs.DeltaNetState = deltaStatePool
		layerBufs.DeltaNetConvHistory = deltaHistPool
	}
	if mr.pinnedStore != nil {
		layerBufs.PinnedRows = mr.pinnedStore.Buffer()
	}
	if moeStore {
		layerBufs.MoETable, layerBufs.MoEUsage = mr.experts.table, mr.experts.usage
	}

	numResident := mr.residencePlan.NumResident
	var stagingSlots [2]backend.DevicePtr
	var streamScratch []byte
	if streamNative && stagingRing {
		for i := range stagingSlots {
			s, e := driver.Alloc(mr.residencePlan.SlotBytes)
			if e != nil || s == nil {
				return nil, fmt.Errorf("GenerateBatched: alloc staging slot %d (%d MB): %w", i, mr.residencePlan.SlotBytes>>20, e)
			}
			own(s)
			stagingSlots[i] = s
		}
	}
	// callCache holds, for this call only, one dedicated VRAM buffer per
	// cold layer this call can afford to keep resident for its own
	// duration -- streamLayers below runs once per decode step (prefill,
	// every generated token, and speculative verify/replay), and
	// residencyMu is only held for read for the whole call (see its own
	// doc comment above), so a cold layer would otherwise be re-read from
	// coldStore and re-copied to the GPU on every single step, not once.
	// callCache[ci] is populated the first time layer numResident+ci is
	// streamed (via a device-to-device copy out of the transient staging
	// slot it just landed in) and reused directly on every later step of
	// THIS call -- it never touches mr.residentLayers/NumResident, so it
	// needs no extra locking and leaves cross-call promotion (see
	// promote.go) exactly as it was. Freed via `own` like every other
	// buffer this call allocates, so a call that can only afford a few
	// (or zero) of these still behaves exactly as before for the rest.
	numCold := numLayers - numResident
	callCache := make([]backend.DevicePtr, 0)
	callCacheFilled := make([]bool, 0)
	if numCold > 0 {
		if mi, ok := driver.(backend.MemoryInfoer); ok {
			free, _ := mi.FreeMemory()
			// Leave headroom rather than spending every spare byte here:
			// EnsureBuffers/KV-cache growth later in a long generation
			// still needs room, and this is a nice-to-have, not load-bearing.
			const safetyMarginBytes = 512 << 20
			if budget := free - safetyMarginBytes; budget > 0 && mr.residencePlan.SlotBytes > 0 {
				affordable := int(budget / mr.residencePlan.SlotBytes)
				if affordable > numCold {
					affordable = numCold
				}
				callCache = make([]backend.DevicePtr, affordable)
				callCacheFilled = make([]bool, affordable)
				for i := 0; i < affordable; i++ {
					s, e := driver.Alloc(mr.residencePlan.SlotBytes)
					if e != nil || s == nil {
						callCache = callCache[:i]
						callCacheFilled = callCacheFilled[:i]
						break
					}
					callCache[i] = own(s)
				}
			}
		}
	}
	var (
		asyncCopier    backend.AsyncCopier
		copyStream     backend.Stream
		slotDone       [2]uintptr
		slotReady      [2]uintptr
		passStartEv    uintptr
		flashScratch   [coldReadAhead][]byte
		scratchEv      [coldReadAhead]uintptr // completion of the last copy out of flashScratch[k]
		scratchEvValid [coldReadAhead]bool
		coldRd         *coldReader // the reader of the pass in flight (file-backed cold store only)
		coldJobOf      []int       // layer -> job of coldRd, -1 for a layer the call holds in VRAM
		flashFrees     []func()
	)
	defer func() {
		for _, f := range flashFrees {
			f()
		}
	}()
	if streamNative && stagingRing {
		if ac, ok := driver.(backend.AsyncCopier); ok {
			asyncOK := true
			cs, cerr := driver.CreateStream()
			if cerr != nil {
				asyncOK = false
			}
			mkEv := func() uintptr {
				ev, eerr := ac.NewEvent()
				if eerr != nil {
					asyncOK = false
				}
				return ev
			}
			if asyncOK {
				slotDone[0], slotDone[1], slotReady[0], slotReady[1], passStartEv = mkEv(), mkEv(), mkEv(), mkEv(), mkEv()
			}
			if asyncOK {
				if mr.coldStore != nil && mr.coldStore.Streamable() {
					for i := range flashScratch {
						buf, fr, pinned := backend.AllocHostBuffer(driver, int64(mr.coldStore.MaxLayerBytes()))
						flashScratch[i] = buf
						flashFrees = append(flashFrees, fr)
						if !pinned {
							asyncOK = false
						}
						scratchEv[i] = mkEv()
					}
				} else {
					for l := numResident; l < len(mr.packedLayers); l++ {
						_ = ac.PinHost(mr.packedLayers[l])
					}
				}
			}
			if asyncOK {
				asyncCopier, copyStream = ac, cs
				defer func() {
					for _, ev := range []uintptr{slotDone[0], slotDone[1], slotReady[0], slotReady[1], passStartEv} {
						ac.DestroyEvent(ev)
					}
					for _, ev := range scratchEv {
						if ev != 0 {
							ac.DestroyEvent(ev)
						}
					}
					_ = driver.DestroyStream(cs)
				}()
			}
		}
	}

	// issueCopy stages the weights of piece pi of the pass in flight (see streamPlan: for a looped stack a
	// piece is a layer VISIT, so pi and the layer it reads are not the same number).
	issueCopy := func(plan streamPlan, pi int) error {
		l := plan.layer(pi)
		c := plan.rank(pi)
		slot := c % 2
		if ci := plan.cache(pi); ci >= 0 && ci < len(callCache) && callCacheFilled[ci] {
			return nil // this call keeps the layer in VRAM: nothing to read or copy
		}
		blob := mr.packedLayers[l]
		coldJob := -1
		if coldRd != nil {
			coldJob = coldJobOf[pi]
			var rerr error
			if blob, rerr = coldRd.take(coldJob); rerr != nil {
				return fmt.Errorf("stream layer %d: %w", l, rerr)
			}
		}
		if len(blob) == 0 {
			return fmt.Errorf("stream layer %d: no packed blob", l)
		}
		if int64(len(blob)) > mr.residencePlan.SlotBytes {
			return fmt.Errorf("stream layer %d: blob %d B > slot %d B", l, len(blob), mr.residencePlan.SlotBytes)
		}
		if c >= 2 {
			if err := asyncCopier.StreamWaitEvent(copyStream, slotDone[slot]); err != nil {
				return err
			}
		}
		if err := driver.MemcpyH2DAsync(stagingSlots[slot].Offset(0, int64(len(blob))), blob, copyStream); err != nil {
			return fmt.Errorf("stream layer %d: async stage: %w", l, err)
		}
		if err := asyncCopier.RecordEvent(slotReady[slot], copyStream); err != nil {
			return err
		}
		if coldJob >= 0 {
			k := coldJob % coldReadAhead
			if err := asyncCopier.RecordEvent(scratchEv[k], copyStream); err != nil {
				return err
			}
			scratchEvValid[k] = true
			coldRd.release(coldJob)
		}
		return nil
	}
	streamLayers := func(lp gengine.LayeredPrograms, st gprogram.VMRuntimeState, actF int, base gengine.VMBuffers) error {
		if lp.Pre != nil {
			b := base
			b.Weights = mr.residentLayers[0]
			if err := mr.vmRunner.ExecutePlanned(driverCtx, lp.Pre, st, actF, b); err != nil {
				return fmt.Errorf("stream PLE: %w", err)
			}
			if err := driver.CommitDeferred(driverCtx.Stream); err != nil {
				return fmt.Errorf("stream PLE commit: %w", err)
			}
		}

		plan := newStreamPlan(lp, numResident)
		coldSeen := 0
		syncedUpTo := -1
		if asyncCopier != nil && mr.coldStore != nil && mr.coldStore.Streamable() && plan.numCold() > 0 {
			// the cold layers this pass copies, read ahead of the copies by their own goroutine
			coldJobOf = make([]int, len(lp.Layers))
			var jobs []int
			for _, pi := range plan.coldSeq {
				if ci := plan.cache(pi); ci < len(callCache) && callCacheFilled[ci] {
					coldJobOf[pi] = -1
					continue
				}
				coldJobOf[pi] = len(jobs)
				jobs = append(jobs, plan.layer(pi))
			}
			coldRd = startColdReader(jobs, flashScratch[:], mr.coldStore.ReadLayer, func(k int) error {
				if scratchEvValid[k] {
					return asyncCopier.EventSynchronize(scratchEv[k])
				}
				return nil
			})
			defer func() {
				coldRd.close()
				coldRd = nil
			}()
		}
		if asyncCopier != nil && plan.numCold() > 0 {
			if err := asyncCopier.RecordEvent(passStartEv, driverCtx.Stream); err != nil {
				return err
			}
			if err := asyncCopier.StreamWaitEvent(copyStream, passStartEv); err != nil {
				return err
			}
			for r := 0; r < 2; r++ {
				if pi := plan.coldAt(r); pi >= 0 {
					if err := issueCopy(plan, pi); err != nil {
						return err
					}
				}
			}
		}
		for pi := 0; pi < len(lp.Layers); pi++ {
			b := base
			l := plan.layer(pi)
			ci := plan.cache(pi)
			cacheHit := ci >= 0 && ci < len(callCache) && callCacheFilled[ci]
			if !plan.cold(pi) {
				b.Weights = mr.residentLayers[0]
			} else if cacheHit {
				// Already streamed earlier in THIS call -- see callCache's
				// own doc comment above. Skip coldStore/the staging ring
				// entirely; no disk read, no H2D copy.
				b.Weights = callCache[ci]
				b.WeightChunks = kvcache.WeightChunks{}
			} else if asyncCopier != nil {
				slot := plan.rank(pi) % 2
				if err := asyncCopier.StreamWaitEvent(driverCtx.Stream, slotReady[slot]); err != nil {
					return err
				}
				b.Weights = stagingSlots[slot]
				b.WeightChunks = kvcache.WeightChunks{}
				if ci < len(callCache) {
					if err := asyncCopier.SynchronizeStream(copyStream); err != nil {
						return err
					}
					if err := driver.MemcpyD2D(callCache[ci], 0, stagingSlots[slot], 0, mr.residencePlan.SlotBytes); err != nil {
						return fmt.Errorf("stream layer %d: cache copy: %w", l, err)
					}
					callCacheFilled[ci] = true
				}
			} else if mr.coldStore != nil && !mr.coldStore.Streamable() {
				b.Weights = mr.coldStore.Buffer(l)
				if b.Weights == nil {
					return fmt.Errorf("stream layer %d: cold store has no buffer", l)
				}
				b.WeightChunks = kvcache.WeightChunks{}
			} else {
				blob := mr.packedLayers[l]
				if mr.coldStore != nil && mr.coldStore.Streamable() {
					if streamScratch == nil {
						streamScratch = make([]byte, mr.coldStore.MaxLayerBytes())
					}
					n, rerr := mr.coldStore.ReadLayer(l, streamScratch)
					if rerr != nil {
						return fmt.Errorf("stream layer %d: %w", l, rerr)
					}
					blob = streamScratch[:n]
				}
				if len(blob) == 0 {
					return fmt.Errorf("stream layer %d: no packed blob", l)
				}
				if int64(len(blob)) > mr.residencePlan.SlotBytes {
					return fmt.Errorf("stream layer %d: blob %d B > slot %d B", l, len(blob), mr.residencePlan.SlotBytes)
				}
				slot := coldSeen % len(stagingSlots)
				if coldSeen-len(stagingSlots) > syncedUpTo {
					if err := driver.CommitDeferred(driverCtx.Stream); err != nil {
						return err
					}
					if err := driver.SynchronizeDevice(); err != nil {
						return err
					}
					syncedUpTo = coldSeen - 1
				}
				if err := driver.MemcpyH2D(stagingSlots[slot].Offset(0, int64(len(blob))), blob); err != nil {
					return fmt.Errorf("stream layer %d: stage: %w", l, err)
				}
				b.Weights = stagingSlots[slot]
				b.WeightChunks = kvcache.WeightChunks{}
				if ci < len(callCache) {
					if err := driver.MemcpyD2D(callCache[ci], 0, stagingSlots[slot], 0, int64(len(blob))); err != nil {
						return fmt.Errorf("stream layer %d: cache copy: %w", l, err)
					}
					callCacheFilled[ci] = true
				}
				coldSeen++
			}
			if err := mr.vmRunner.ExecutePlanned(driverCtx, lp.Layers[pi], st, actF, b); err != nil {
				return fmt.Errorf("stream layer %d: %w", l, err)
			}

			if err := driver.CommitDeferred(driverCtx.Stream); err != nil {
				return fmt.Errorf("stream layer %d commit: %w", l, err)
			}
			if asyncCopier != nil && plan.cold(pi) {
				slot := plan.rank(pi) % 2
				if err := asyncCopier.RecordEvent(slotDone[slot], driverCtx.Stream); err != nil {
					return err
				}
				if nxt := plan.coldAt(plan.rank(pi) + 2); nxt >= 0 {
					if err := issueCopy(plan, nxt); err != nil {
						return err
					}
				}
			}
			if (pi+1)%streamSyncEvery == 0 {
				var serr error
				if asyncCopier != nil {
					serr = asyncCopier.SynchronizeStream(driverCtx.Stream)
				} else {
					serr = driver.SynchronizeDevice()
				}

				if serr != nil {
					return fmt.Errorf("stream layer %d sync: %w", l, serr)
				}
			}
		}
		if lp.Tail != nil {
			// The tail reads its weights from the resident pool, as the pre-program does (Inkling's depth mix over the
			// block bank).
			b := base
			b.Weights = mr.residentLayers[0]
			if err := mr.vmRunner.ExecutePlanned(driverCtx, lp.Tail, st, actF, b); err != nil {
				return fmt.Errorf("stream tail: %w", err)
			}
			if err := driver.CommitDeferred(driverCtx.Stream); err != nil {
				return fmt.Errorf("stream tail commit: %w", err)
			}
		}
		return nil
	}

	maxOf := func(v []int32) int32 {
		m := v[0]
		for _, x := range v[1:] {
			if x > m {
				m = x
			}
		}
		return m
	}

	vlmActive := anyVisual && extras.hasMediaTokens()
	var imgPatchAt [][]int
	if vlmActive {
		imgPatchAt = make([][]int, B)
		for b := 0; b < B; b++ {
			imgPatchAt[b] = extras.mediaRowIndex(prompts[b], rowVis[b].Embeds != nil && rowVis[b].NumTokens > 0)
		}
	}

	inDecode := false // set once prefill is over: the profile hooks tell the two apart
	// prefillShape is one compiled prefill dispatch: n rows of T positions each.
	type prefillShape struct {
		n, T int
		mp   gengine.ActivationMemoryPlan
		prog *gprogram.KernelProgram
		// layered, for a model streamed layer by layer, replaces prog.
		layered *gengine.LayeredPrograms
	}

	var mropeTri []int32
	if mropeActive {
		mropeTri = make([]int32, 3*BT)
	}

	// runPrefillTile runs one prefill dispatch of shape sh over the sh.n rows
	// starting at row lo: rowPos/rowTok/rowSrcPos hold sh.n*sh.T entries, row-major.
	// Rows lo..lo+n-1 are addressed as rows 0..n-1 of pools shifted by lo regions,
	// the trick the prefix cache already uses for its window, so a dispatch over
	// fewer rows than the batch needs no kernel of its own.
	var ple4 *qwen4PLE // the host side of Qwen4's n-gram embeddings
	if qwen4 {
		ple4 = newQwen4PLE(mr.qwen4PLE, kvBatch, cfg.Qwen4.EOS)
		for b := range prompts {
			ple4.seed(b, prompts[b], cacheReuse[b])
		}
	}
	runPrefillTile := func(sh prefillShape, lo int, rowPos, rowTok, rowSrcPos []int32) error {
		T, BT, memPlanP, prefillProg := sh.T, sh.n*sh.T, sh.mp, sh.prog
		if treeSeq != nil {
			// A tree verify tile: position, KV slot and ancestor mask of every row position.
			if err := driver.MemcpyH2D(dSeqPos, sliceAsBytes(treeSeq[:5*BT])); err != nil {
				return err
			}
		} else if err := driver.MemcpyH2D(dSeqPos, sliceAsBytes(rowPos)); err != nil {
			return err
		}

		tokIDs := dActPool.Offset(int64(memPlanP.TokenIds*4), int64(BT)*4)
		if err := driver.MemcpyH2D(tokIDs, sliceAsBytes(rowTok)); err != nil {
			return err
		}
		if ple4 != nil {
			emb, err := ple4.rows(lo, T, rowPos, rowTok)
			if err != nil {
				return err
			}
			at := graphs.CreateQwen4Scratch(qwen4Cfg(BT, sh.n), memPlanP).PLEEmb
			if err := driver.MemcpyH2D(dActPool.Offset(int64(at)*4, int64(len(emb))*4), sliceAsBytes(emb)); err != nil {
				return err
			}
		}
		hiddenIn := dActPool.Offset(int64(memPlanP.HiddenIn*4), int64(BT*embDim*4))
		embedProg, err := embedProgs.GetOr(embedProgKey{hidden: hiddenIn.Uintptr() + uintptr(backend.PtrOffsetBytes(hiddenIn)), ids: tokIDs.Uintptr() + uintptr(backend.PtrOffsetBytes(tokIDs)), rows: BT}, func() (*backend.Program, error) {
			r := backend.NewRec(mr.Gpuer.Engine, driverCtx)
			mr.recordEmbedRows(r, hiddenIn, tokIDs, BT, embDim, mr.EmbeddingScale)
			return r.Build(nil)
		})
		if err != nil {
			return fmt.Errorf("embedding program: %w", err)
		}
		if err := embedProg.Launch(); err != nil {
			return err
		}
		if vlmActive {
			if err := driver.CommitDeferred(driverCtx.Stream); err != nil {
				return err
			}
			if err := driver.SynchronizeDevice(); err != nil {
				return err
			}
		}

		if vlmActive {
			for bt := 0; bt < BT; bt++ {
				b := lo + bt/T
				sp := int(rowSrcPos[bt])
				if sp < 0 || sp >= len(imgPatchAt[b]) {
					continue
				}
				k := imgPatchAt[b][sp]
				if k < 0 {
					continue
				}
				dst := dActPool.Offset(int64((memPlanP.HiddenIn+uint64(bt*embDim))*4), int64(embDim*4))
				src := rowVis[b].Embeds.Offset(int64((k%rowVis[b].NumTokens)*embDim*4), int64(embDim*4))
				if err := driver.MemcpyD2DAsync(dst, 0, src, 0, int64(embDim*4), driverCtx.Stream); err != nil {
					return err
				}
			}
		}

		prefillBufs := layerBufs
		prefillBufs.RowsPerSeq = T
		if attn != nil {
			prefillBufs.AttnMass = attn.buf
		}
		if inDecode {
			// A decode / speculative-verification tile keeps the exact fp32 per-row attention and
			// PLE kernels: the prefill-tile kernels (f16 matrix-unit attention and PLE projection,
			// used when RowsPerSeq >= 16) differ from the T=1 path by ~1e-3 relative.
			prefillBufs.RowsPerSeq = 0
		}
		if lo > 0 {
			// Rows lo.. of the batch are rows 0.. of this dispatch: move every
			// per-sequence pool to region lo.
			shiftPtr := func(p backend.DevicePtr, by int64) backend.DevicePtr {
				if p == nil || by == 0 {
					return p
				}
				return p.Offset(by, p.Size()-by)
			}
			prefillBufs.KV = shiftPtr(prefillBufs.KV, int64(lo)*int64(perSeqFloats)*4)
			if kvq != "" {
				prefillBufs.KVQuant = shiftPtr(prefillBufs.KVQuant, int64(lo)*int64(perSeqFloats/32)*int64(kvBlockBytes(kvq)))
			}
			if inkling {
				prefillBufs.DeltaNetState = shiftPtr(prefillBufs.DeltaNetState, int64(lo)*int64(inklingStateRow)*4)
				prefillBufs.DeltaNetConvHistory = shiftPtr(prefillBufs.DeltaNetConvHistory, int64(lo)*int64(inklingHistRow)*4)
			}
			if qwen4 {
				prefillBufs.DeltaNetState = shiftPtr(prefillBufs.DeltaNetState, int64(lo)*int64(qwen4StateRow)*4)
				prefillBufs.DeltaNetConvHistory = shiftPtr(prefillBufs.DeltaNetConvHistory, int64(lo)*int64(qwen4HistRow)*4)
			}
			if qwen35Hybrid {
				prefillBufs.DeltaNetState = shiftPtr(prefillBufs.DeltaNetState, int64(lo)*int64(qwenNumVHeads*qwenDeltaHeadDim*qwenDeltaHeadDim)*4)
				prefillBufs.DeltaNetConvHistory = shiftPtr(prefillBufs.DeltaNetConvHistory, int64(lo)*int64(qwenConvDim*(qwenConvKernel-1))*4)
			}
		}
		if mropeActive {
			for bt := 0; bt < BT; bt++ {
				rv := &rowVis[lo+bt/T]
				sp := int(rowSrcPos[bt])
				if sp < 0 {
					sp = 0
				}
				if len(rv.MRoPETPos) == 0 {
					// A text-only row: all three axes advance with the plain position,
					// which is what M-RoPE reduces to for text.
					mropeTri[bt], mropeTri[BT+bt], mropeTri[2*BT+bt] = int32(sp), int32(sp), int32(sp)
					continue
				}
				if sp >= len(rv.MRoPETPos) {
					// A decoded position: every axis advances with it, offset by the
					// row's delta (see RowVisual.MRoPEPositionDelta).
					v := int32(sp) + rv.MRoPEPositionDelta
					mropeTri[bt], mropeTri[BT+bt], mropeTri[2*BT+bt] = v, v, v
					continue
				}
				mropeTri[bt] = rv.MRoPETPos[sp]
				mropeTri[BT+bt] = rv.MRoPEHPos[sp]
				mropeTri[2*BT+bt] = rv.MRoPEWPos[sp]
			}
			if err := driver.MemcpyH2D(dMRoPEPositions, sliceAsBytes(mropeTri)); err != nil {
				return err
			}
			prefillBufs.MRoPEPositions = dMRoPEPositions

		}

		st := gprogram.VMRuntimeState{
			TokenPos: maxOf(rowPos), MaxSeqLen: int32(kvSlots), ActiveBatchSize: int32(BT),
			MaxTokensToGen: 1, PrefillLength: int32(maxPromptLen), VocabSize: uint32(headVocab),
		}
		st.Pad[0] = memPlanP.GridBarrierOffset
		st.Pad[1] = uint32(perSeqFloats)
		st.Pad[2] = uint32(T)
		if treeSeq != nil {
			st.Pad[3] = 1 // tree verification: the KV store and attention kernels read the tree blocks of the sequence-position buffer
		}

		if sh.layered != nil {
			if err := streamLayers(*sh.layered, st, int(memPlanP.TotalAllocFloats), prefillBufs); err != nil {
				return err
			}
		} else if err := mr.vmRunner.ExecutePlanned(driverCtx, prefillProg, st, int(memPlanP.TotalAllocFloats), prefillBufs); err != nil {
			return err
		}
		if err := driver.CommitDeferred(driverCtx.Stream); err != nil {
			return err
		}
		return nil
	}

	eng := mr.Gpuer.Engine
	history := make([][]int32, B)
	var tLayers, tHead, tSync, tGPUWait, tHost, tGemv time.Duration

	clamp := func(x, lo, hi int) int {
		if x < lo {
			return lo
		}
		if x > hi {
			return hi
		}
		return x
	}

	cur := make([]int32, B)

	rowPos := make([]int32, max(BT, decodeRows))
	rowTok := make([]int32, max(BT, decodeRows))
	plePadID, plePadActive := int32(0), false
	if vlmActive && extras.PLETokenIdentityPadID != nil {
		plePadID, plePadActive = *extras.PLETokenIdentityPadID, true
	}
	prefillStart := time.Now()
	// prefillSpan prefills, for every row b, positions [from[b], to[b]) of its
	// prompt, in tiles of T positions per row. A row with nothing left in the span is
	// padded, and padding must change nothing:
	//   - attention-only models repeat the row's last position, which rewrites the
	//     same K/V;
	//   - a recurrent (hybrid) model on a driver that knows the marker pads with a
	//     negative position, which its DeltaNet kernels skip -- repeating the last
	//     position advances the recurrent state once more for every padded row, and
	//     a short row padded through the longest row's extra tiles ended up with a
	//     state from far past its own prompt. Elsewhere the kernels ignore only a
	//     row whose position equals the previous row of its tile, which covers the
	//     tail of a row's last tile but not a whole padded tile.
	// A dispatch that covers only the rows still prefilling needs the rows to be a
	// contiguous run, KV pools that can be shifted by whole regions (not the chunked
	// layout) and a graph built per row count (not the streamed per-layer programs).
	activeRows := B > 1 && !streamNative && len(kvChunks.Buffers) == 0
	shapes := map[[2]int]prefillShape{{B, T}: {n: B, T: T, mp: memPlanP, prog: prefillProg}}
	if streamNative {
		// A streamed model runs the layer programs it was built with, and only at
		// the full batch.
		shapes[[2]int{B, T}] = prefillShape{n: B, T: T, mp: memPlanP, layered: &layeredPrefill}
		if T > 1 || attn == nil { // with one-position tiles the prefill tile IS the decode shape; the measurement keeps its tapped programs there (the tap reads only the question rows, so a decode token adds nothing)
			shapes[[2]int{B, 1}] = prefillShape{n: B, T: 1, mp: memPlan, layered: &layeredDecode}
		}
	}
	shapeFor := func(n, t int) (prefillShape, error) {
		if s, ok := shapes[[2]int{n, t}]; ok {
			return s, nil
		}
		mp := withArch(gengine.CreateActivationMemoryPlan(embDim, interDim, 16, 4, 512, 4096, n*t).WithLoRA(n*t, mr.loraRank, mr.loraMaxOut), n*t)
		graphs.UseMRoPE = mropeActive
		graphs.MRoPESections = extras.MRoPESections
		sb := gprogram.NewProgramBuilder()
		buildBatchedLayers(sb, mp, n*t, n)
		graphs.UseMRoPE = false
		graphs.MRoPESections = [2]int{}
		prog, err := sb.Build()
		if err == nil {
			err = archBuildErr
		}
		if err != nil {
			return prefillShape{}, fmt.Errorf("build %d-row prefill program: %w", n, err)
		}
		s := prefillShape{n: n, T: t, mp: mp, prog: prog}
		shapes[[2]int{n, t}] = s
		return s, nil
	}
	prefillSpan := func(from, to []int) error {
		pos := append([]int(nil), from...)
		for {
			select {
			case <-ctx.Done():
				return ctx.Err()
			default:
			}
			// The rows still prefilling, as the smallest contiguous run of rows that
			// holds them all: rows past the end of their own prompt inside the run are
			// padding, rows outside it cost nothing. A batch ordered by descending
			// prompt length keeps this run a prefix, so each row stops costing compute
			// the moment its own prompt is done instead of riding along until the
			// longest one is.
			lo, hi, maxRem := -1, 0, 0
			for b := 0; b < B; b++ {
				if rem := to[b] - pos[b]; rem > 0 {
					if lo < 0 {
						lo = b
					}
					hi = b + 1
					maxRem = max(maxRem, rem)
				}
			}
			if lo < 0 {
				return nil
			}
			sh := shapes[[2]int{B, T}]
			if activeRows && hi-lo < B {
				t := tileFor(maxRem+1, hi-lo)
				if t*(hi-lo) > B*T {
					t = max(1, B*T/(hi-lo))
				}
				var err error
				if sh, err = shapeFor(hi-lo, t); err != nil {
					return fmt.Errorf("GenerateBatched: %w", err)
				}
			} else {
				lo, hi = 0, B
			}
			for b := lo; b < hi; b++ {
				last := to[b] - 1
				for t := 0; t < sh.T; t++ {
					p := pos[b] + t
					ep := clamp(p, 0, last)
					if ep < 0 {
						ep = 0
					}
					i := (b-lo)*sh.T + t
					// A row past the end of its own prompt is padding. Repeating the last token
					// is harmless to attention (it rewrites the same K/V) but advances a recurrent
					// layer state once more for every padded row, so where the kernels know the
					// marker a hybrid model pads with a negative position instead: no state moves,
					// nothing is stored.
					if hybridPadSkip && p > last {
						rowPos[i] = -1
					} else {
						rowPos[i] = int32(ep)
					}
					tok := prompts[b][ep]
					if plePadActive && extras.isMediaToken(tok) {
						tok = plePadID
					}
					rowTok[i] = tok
				}
			}
			cnt := sh.n * sh.T
			if err := runPrefillTile(sh, lo, rowPos[:cnt], rowTok[:cnt], rowPos[:cnt]); err != nil {
				return fmt.Errorf("GenerateBatched: prefill tile @%d: %w", pos[lo], err)
			}
			if err := driver.SynchronizeDevice(); err != nil {
				return fmt.Errorf("GenerateBatched: prefill sync @%d: %w", pos[lo], err)
			}
			if extras.PrefillSink != nil { // W13: the write side of the memory head
				if err := mr.prefillSinkTile(driverCtx, eng, headProgs, dActPool.Offset(int64(sh.mp.HiddenIn*4), int64(cnt*embDim*4)), cnt, sh.T, lo, embDim, normType, rowPos[:cnt], rowTok[:cnt], extras.PrefillSink); err != nil {
					return err
				}
			}
			if moeStore && mr.experts.cache != nil {
				// A prefill tile touches most experts of every layer: whatever sits in VRAM saves its PCIe read in every later tile.
				if _, rerr := mr.experts.cache.refreshPrefill(cnt); rerr != nil {
					return rerr
				}
			}
			for b := lo; b < hi; b++ {
				pos[b] += sh.T
			}
			chunks.progress(chunkPool, chunkRegionBytes, cacheR0, cacheKeys, pos, to)
		}
	}
	kvPool, kvRegion := keyPool, int64(perSeqFloats)*4
	if kvq != "" {
		kvPool, kvRegion = qPool, int64(perSeqFloats/32)*int64(kvBlockBytes(kvq))
	}
	if continuous && len(kvChunks.Buffers) > 0 {
		return nil, fmt.Errorf("GenerateBatched: BatchedExtras.Slots (continuous batching) needs one KV pool buffer; this call's KV (%d floats) is chunked -- lower the KV budget or Slots", totalFloats)
	}
	var masterKV backend.DevicePtr   // the shared prefix's KV region, kept for later entries (continuous batching)
	var deltaZero *recurrentRegionIO // zeroes a slot's recurrent state when a new request enters it
	if continuous && qwen35Hybrid {
		deltaZero = newQwenRecurrentIO(driverCtx, deltaStateBase, deltaHistBase, qwenDeltaStateOffsets, qwenDeltaHistOffsets,
			uint64(qwenNumVHeads*qwenDeltaHeadDim*qwenDeltaHeadDim), uint64(qwenConvDim*(qwenConvKernel-1)))
	}
	if continuous && inkling {
		deltaZero = newInklingRecurrentIO(driverCtx, deltaStateBase, deltaHistBase, inklingConvOffs, inklingStateRow, inklingHistRow)
	}
	if continuous && qwen4 {
		deltaZero = newQwen4RecurrentIO(driverCtx, deltaStateBase, deltaHistBase, qwen4Sites)
	}
	if mr.diffusion != nil {
		return mr.decodeBlockDiffusion(ctx, prompts[0], rowMax[0], onToken, stats, blockDiffusionEngine{
			supported: !qwen35Hybrid && !qwen4 && !gemma4E && !gemma4A && !inkling && !flint && !streamNative && !mropeActive && !anyVisual &&
				extras.Grammar == nil && extras.MemHead == nil,
			tile: func(rows int, pos, tok []int32, layout treeTileLayout) (backend.DevicePtr, error) {
				sh, err := shapeFor(1, rows)
				if err != nil {
					return nil, err
				}
				treeSeq, inDecode = layout, true
				err = runPrefillTile(sh, 0, pos, tok, pos)
				treeSeq = nil
				if err != nil {
					return nil, err
				}
				return dActPool.Offset(int64(sh.mp.HiddenIn*4), int64(rows*embDim*4)), nil
			},
			headVocab: headVocab, embDim: embDim, normType: normType, normBuf: dNormBuf, logits: dLogits,
			topV: dTopV, topI: dTopI, progs: headProgs, own: own, driverCtx: driverCtx,
		})
	}
	promptEnd := make([]int, B) // positions [0, len-1) are prefilled; the last token is decode's first step
	for b := 0; b < B; b++ {
		promptEnd[b] = len(prompts[b]) - 1
	}
	if deltaIO != nil {
		// A recurrent model can only resume from a checkpoint, so take them while
		// prefilling: where a prompt departs from what its region held (that
		// boundary tends to recur), and at the end of the prompt, before decode
		// advances the state. Every row has its own stops, so the prefill runs in
		// phases: each phase takes every row to its next stop (or to the end of its
		// prompt if it has none left), then the rows that reached one are saved.
		// That is exact for several rows at once because a row that has nothing to
		// prefill in a phase is padding, and padding leaves its state alone.
		newCkpts = make([][]kvCkpt, B)
		stops := make([][]int, B)
		endToo := make([]bool, B)
		for b := 0; b < B; b++ {
			wanted, end := mr.prefixKV.checkpointStops(cacheR0+b, cacheKeys[b], cacheReuse[b])
			if b < len(extras.CheckpointAt) {
				wanted = mergeStops(wanted, extras.CheckpointAt[b], cacheReuse[b], len(prompts[b]))
			}
			wanted = chunks.addStops(b, wanted, cacheReuse[b], promptEnd[b])
			endToo[b] = end
			if B > 1 && !hybridPadSkip {
				// Without the padding marker a row's state is advanced by rows it does not
				// own, so no checkpoint of it is exact.
				endToo[b] = false
				continue
			}
			cur := cacheReuse[b]
			for _, stop := range wanted {
				// A span ends in a partial tile whose unused rows are computed anyway, so
				// a checkpoint at an arbitrary position costs up to a whole tile of
				// padding. Take it at the last tile boundary at or before the wanted
				// position instead: a later call then re-prefills at most T tokens,
				// which is far cheaper than padding every call.
				at := cur + (stop-cur)/T*T
				if chunks.exactStop(stop) || extras.ExactCheckpoints {
					at = stop
				}
				if at < cur+MIN_CHECKPOINT_SPAN || at >= promptEnd[b] {
					continue
				}
				stops[b] = append(stops[b], at)
				cur = at
			}
		}
		take := func(b, pos int) {
			// a lost checkpoint only costs a later reuse; the span is done either way
			if blob, err := deltaIO.save(cacheR0 + b); err == nil {
				newCkpts[b] = append(newCkpts[b], kvCkpt{pos: pos, blob: blob})
			}
		}
		from := append([]int(nil), cacheReuse...)
		next := make([]int, B)
		for more := true; more; {
			to := make([]int, B)
			more = false
			for b := 0; b < B; b++ {
				if next[b] < len(stops[b]) {
					to[b], more = stops[b][next[b]], true
				} else {
					to[b] = promptEnd[b]
				}
			}
			if err := prefillSpan(from, to); err != nil {
				return nil, err
			}
			for b := 0; b < B; b++ {
				if next[b] < len(stops[b]) {
					take(b, to[b])
					next[b]++
				}
			}
			from = to
		}
		for b := 0; b < B; b++ {
			if endToo[b] && promptEnd[b] > 0 {
				take(b, promptEnd[b])
			}
		}
	} else if chunks.hasFree() {
		if err := chunks.prefill(prefillSpan, cacheReuse, promptEnd); err != nil {
			return nil, err
		}
	} else if sharedPrefix > 0 {
		// Continuous batching: slot 0 prefills the prefix every request shares, its region is
		// copied into every other slot and into the master region later entries copy from.
		from, to := make([]int, B), make([]int, B)
		to[0] = sharedPrefix
		if err := prefillSpan(from, to); err != nil {
			return nil, err
		}
		if err := driver.SynchronizeDevice(); err != nil {
			return nil, fmt.Errorf("GenerateBatched: shared prefix sync: %w", err)
		}
		if masterKV, err = driver.Alloc(kvRegion); err != nil || masterKV == nil {
			return nil, fmt.Errorf("GenerateBatched: alloc shared-prefix master region (%d B): %v", kvRegion, err)
		}
		own(masterKV)
		if err := driver.MemcpyD2D(masterKV, 0, kvPool, 0, kvRegion); err != nil {
			return nil, fmt.Errorf("GenerateBatched: save shared prefix: %w", err)
		}
		for b := 1; b < B; b++ {
			if err := driver.MemcpyD2D(kvPool, int64(b)*kvRegion, kvPool, 0, kvRegion); err != nil {
				return nil, fmt.Errorf("GenerateBatched: copy shared prefix into slot %d: %w", b, err)
			}
		}
		if err := driver.SynchronizeDevice(); err != nil {
			return nil, fmt.Errorf("GenerateBatched: shared prefix copy sync: %w", err)
		}
		for b := range cacheReuse {
			cacheReuse[b] = sharedPrefix
		}
		if err := prefillSpan(cacheReuse, promptEnd); err != nil {
			return nil, err
		}
	} else if err := prefillSpan(cacheReuse, promptEnd); err != nil {
		return nil, err
	}
	if err := driver.SynchronizeDevice(); err != nil {
		return nil, fmt.Errorf("GenerateBatched: prefill final sync: %w", err)
	}
	if attn != nil {
		if err := attn.finish(driver); err != nil {
			return nil, err
		}
	}
	prefillDur := time.Since(prefillStart)
	if chunks != nil {
		if B == 1 {
			chunks.observePrefill(cacheReuse[0], promptEnd[0]-cacheReuse[0], prefillDur)
		}
		chunks.persist(chunkPool, chunkRegionBytes, cacheR0, cacheKeys, promptEnd, newCkpts)
	}

	// ---- decode ----------------------------------------------------------------
	//
	// Every step is one dispatch over the rows still decoding, which always occupy
	// slots [0, nActive): a row that finishes (stop token, or its own budget) is
	// swapped with the last active row, region and all, and drops out of the
	// dispatch. A step costs what the rows still working cost, not what the batch
	// started with.
	//
	// A step feeds each row T consecutive positions. T is 1 for plain decoding. With
	// speculation on, a round that has any draft feeds every row its confirmed last
	// token plus up to W guessed ones (T = W+1) and keeps the leading run of guesses
	// the model agrees with; see speculate.go.
	inDecode = true
	prompts = append([][]int32(nil), prompts...)
	// cacheKeys follows its row through swapSlots like prompts: the prefix cache commits region cacheR0+s under
	// cacheKeys[s], so a key left behind by a swap would file one conversation's K/V under another's tokens.
	cacheKeys = append([][]int32(nil), cacheKeys...)
	outToks := make([][]int32, B)
	done := make([]bool, B)   // the row produced a stop token
	capped := make([]bool, B) // the row reached its own budget: it stops, but is not "done"
	orig := make([]int, B)    // slot -> the caller's row
	pos := make([]int32, B)   // position of the row's last confirmed token cur
	for b := 0; b < B; b++ {
		orig[b] = queue[b]
		cur[b] = prompts[b][len(prompts[b])-1]
		pos[b] = int32(len(prompts[b]) - 1)
	}
	nActive, nLeft := B, B
	var decodeDur time.Duration
	decodeStart := time.Now()
	var specRounds, specDrafted, specAccepted, specTreeRounds int

	var props []proposer
	var specOn []bool
	var specIters, specTokens []int
	drafts := make([][]int32, B)
	treeDrafts := make([]*tree.Tree, B) // the row's draft tree when this round verifies trees
	treeAccepted := make([][]int, B)    // the accepted node path of a tree row
	treeMoves := make([]int32, B*(1+2*treeNodeCap))
	// The ledger of what this runner's verify tiles earned or lost per draft width (speculateCost.go): a width that loses is not offered for a while.
	mr.ledgerOnce.Do(func() { mr.ledger = newSpecLedger() })
	ledger := mr.ledger
	var stepGain float64 // summed expected accepted tokens of this step's drafts (node scores) and how many rows drafted
	var stepGainRows int
	// initSpec sets up slot s's speculation state for the request that just entered it.
	initSpec := func(s int) {
		if specW == 0 {
			return
		}
		sampledRowsDraft := brainDraft && draftTokens > 1 // the brain draft is exact under sampling too (acceptDraftFromTopK)
		rc := rowCfg[s]
		greedy := rc.Temperature <= 0 && rc.RepetitionPenalty <= 1.0 && rc.FrequencyPenalty == 0 && rc.PresencePenalty == 0
		props[s] = mr.newProposer(prompts[s])
		specOn[s] = greedy || (rc.Temperature > 0 && sampledRowsDraft)
		specIters[s], specTokens[s] = 0, 0
		drafts[s], treeDrafts[s] = nil, nil
	}
	if specW > 0 {
		props, specOn = make([]proposer, B), make([]bool, B)
		specIters, specTokens = make([]int, B), make([]int, B)
		for b := 0; b < B; b++ {
			initSpec(b)
		}
	}

	// Moving a row to another slot moves its region of every per-sequence pool.
	// Without a prefix cache nothing reads a finished row's region again, so the
	// last active row simply overwrites it; with one, the finished row's region is
	// what the cache is about to remember, so the two swap.
	preserve := cacheN > 0
	compactable := !streamNative && len(kvChunks.Buffers) == 0
	var tmpKV, tmpState, tmpHist backend.DevicePtr
	perSeqStateB := int64(qwenNumVHeads*qwenDeltaHeadDim*qwenDeltaHeadDim) * 4
	perSeqHistB := int64(qwenConvDim*(qwenConvKernel-1)) * 4
	if inkling { // one region of a site, the unit a swap moves (graphs.InklingConvLayout)
		perSeqStateB, perSeqHistB = int64(inklingStateRow)*4, int64(inklingHistRow)*4
	}
	if qwen4 {
		perSeqStateB, perSeqHistB = int64(qwen4StateRow)*4, int64(qwen4HistRow)*4
	}
	xfer := func(pool backend.DevicePtr, offA, offB, n int64, tmp backend.DevicePtr) error {
		if preserve {
			if err := driver.MemcpyD2D(tmp, 0, pool, offA, n); err != nil {
				return err
			}
		}
		if err := driver.MemcpyD2D(pool, offA, pool, offB, n); err != nil {
			return err
		}
		if preserve {
			return driver.MemcpyD2D(pool, offB, tmp, 0, n)
		}
		return nil
	}
	swapRegions := func(a, b int) error {
		if preserve && tmpKV == nil {
			var terr error
			if tmpKV, terr = driver.Alloc(kvRegion); terr != nil || tmpKV == nil {
				return fmt.Errorf("alloc KV swap buffer: %v", terr)
			}
			own(tmpKV)
			if recurrent {
				tmpState, _ = driver.Alloc(perSeqStateB)
				tmpHist, _ = driver.Alloc(perSeqHistB)
				if tmpState == nil || tmpHist == nil {
					return fmt.Errorf("alloc recurrent swap buffers")
				}
				own(tmpState)
				own(tmpHist)
			}
		}
		if err := driver.SynchronizeDevice(); err != nil {
			return err
		}
		if err := xfer(kvPool, int64(a)*kvRegion, int64(b)*kvRegion, kvRegion, tmpKV); err != nil {
			return fmt.Errorf("move KV region: %w", err)
		}
		if inkling {
			sB, hB := int64(inklingStateRow)*4, int64(inklingHistRow)*4
			for j, so := range inklingConvOffs {
				for site, off := range so {
					pool, rowB, tmp := deltaStatePool, sB, tmpState
					if site >= 2 {
						pool, rowB, tmp = deltaHistPool, hB, tmpHist
					}
					if err := xfer(pool, int64(off)*4+int64(a)*rowB, int64(off)*4+int64(b)*rowB, rowB, tmp); err != nil {
						return fmt.Errorf("move inkling conv history, slot %d site %d: %w", j, site, err)
					}
				}
			}
		}
		if qwen4 {
			for _, st := range qwen4Sites {
				pool, rowB, tmp := deltaStatePool, perSeqStateB, tmpState
				if st.Hist {
					pool, rowB, tmp = deltaHistPool, perSeqHistB, tmpHist
				}
				if err := xfer(pool, int64(st.Off)*4+int64(a)*rowB, int64(st.Off)*4+int64(b)*rowB, rowB, tmp); err != nil {
					return fmt.Errorf("move Qwen4 recurrent site of layer %d: %w", st.Layer, err)
				}
			}
		}
		if qwen35Hybrid {
			for l, so := range qwenDeltaStateOffsets {
				if err := xfer(deltaStatePool, int64(so)*4+int64(a)*perSeqStateB, int64(so)*4+int64(b)*perSeqStateB, perSeqStateB, tmpState); err != nil {
					return fmt.Errorf("move DeltaNet state, layer %d: %w", l, err)
				}
				ho := qwenDeltaHistOffsets[l]
				if err := xfer(deltaHistPool, int64(ho)*4+int64(a)*perSeqHistB, int64(ho)*4+int64(b)*perSeqHistB, perSeqHistB, tmpHist); err != nil {
					return fmt.Errorf("move DeltaNet history, layer %d: %w", l, err)
				}
			}
		}
		return driver.SynchronizeDevice()
	}
	swapSlots := func(a, b int) error {
		if err := swapRegions(a, b); err != nil {
			return fmt.Errorf("GenerateBatched: compact decode batch: %w", err)
		}
		prompts[a], prompts[b] = prompts[b], prompts[a]
		cacheKeys[a], cacheKeys[b] = cacheKeys[b], cacheKeys[a]
		rowVis[a], rowVis[b] = rowVis[b], rowVis[a]
		cacheReuse[a], cacheReuse[b] = cacheReuse[b], cacheReuse[a]
		if newCkpts != nil {
			newCkpts[a], newCkpts[b] = newCkpts[b], newCkpts[a]
		}
		outToks[a], outToks[b] = outToks[b], outToks[a]
		history[a], history[b] = history[b], history[a]
		if ple4 != nil {
			ple4.hist.swap(a, b)
		}
		done[a], done[b] = done[b], done[a]
		capped[a], capped[b] = capped[b], capped[a]
		rowCfg[a], rowCfg[b] = rowCfg[b], rowCfg[a]
		rowMax[a], rowMax[b] = rowMax[b], rowMax[a]
		cur[a], cur[b] = cur[b], cur[a]
		pos[a], pos[b] = pos[b], pos[a]
		orig[a], orig[b] = orig[b], orig[a]
		if specW > 0 {
			props[a], props[b] = props[b], props[a]
			specOn[a], specOn[b] = specOn[b], specOn[a]
			specIters[a], specIters[b] = specIters[b], specIters[a]
			specTokens[a], specTokens[b] = specTokens[b], specTokens[a]
			drafts[a], drafts[b] = drafts[b], drafts[a]
			treeDrafts[a], treeDrafts[b] = treeDrafts[b], treeDrafts[a]
		}
		constrainer.Swap(a, b)
		return nil
	}

	// Continuous batching: results are written per request the moment it finishes.
	results := make([]string, N)
	truncated := make([]bool, N)
	finalized := make([]bool, N)
	decTokens := 0
	finalize := func(s int) error {
		r := orig[s]
		if finalized[r] {
			return nil
		}
		finalized[r] = true
		decTokens += len(outToks[s])
		truncated[r] = !done[s]
		if mr.Tokenizer != nil {
			txt, derr := mr.Tokenizer.Decode(outToks[s])
			if derr != nil {
				return fmt.Errorf("GenerateBatched: decode seq %d: %w", r, derr)
			}
			results[r] = txt
		} else {
			results[r] = fmt.Sprintf("%v", outToks[s])
		}
		if extras.OnRowDone != nil {
			extras.OnRowDone(r, results[r], truncated[r])
		}
		return nil
	}
	reqKey := func(r int) int {
		if len(extras.RowKeys) == N {
			return extras.RowKeys[r]
		}
		return r
	}
	slotKeys := make([]int, B)
	var admitDur time.Duration
	var decodeSteps, decodeRowSteps int
	var refills int
	totalCached := 0
	// admit moves queued requests into the free slots [nActive, B) and prefills them, between two
	// decode rounds. The other rows are not touched: the new rows are a contiguous run at the end
	// of the active slots, so prefillSpan dispatches over just that run (pools shifted to its first
	// region), exactly like a ragged first wave.
	admit := func() error {
		lo := nActive
		for nActive < B && nextReq < N {
			s, r := nActive, queue[nextReq]
			nextReq++
			prompts[s], rowVis[s], rowCfg[s], rowMax[s] = allPrompts[r], allVis[r], allCfg[r], allMax[r]
			cacheReuse[s] = sharedPrefix
			history[s], outToks[s], done[s], capped[s], orig[s] = nil, nil, false, false, r
			cur[s], pos[s] = prompts[s][len(prompts[s])-1], int32(len(prompts[s])-1)
			initSpec(s)
			nActive++
			nLeft++
			refills++
			totalCached += sharedPrefix
		}
		if nActive == lo {
			return nil
		}
		t0 := time.Now()
		if err := driver.SynchronizeDevice(); err != nil {
			return err
		}
		from, to := make([]int, B), make([]int, B)
		for s := lo; s < nActive; s++ {
			if sharedPrefix > 0 {
				if err := driver.MemcpyD2D(kvPool, int64(s)*kvRegion, masterKV, 0, kvRegion); err != nil {
					return fmt.Errorf("copy shared prefix into slot %d: %w", s, err)
				}
			}
			if deltaZero != nil {
				if err := deltaZero.zero(s); err != nil {
					return err
				}
			}
			if ple4 != nil {
				ple4.hist.reset(s)
			}
			from[s], to[s] = sharedPrefix, len(prompts[s])-1
		}
		if err := driver.CommitDeferred(driverCtx.Stream); err != nil {
			return err
		}
		inDecode = false // the prefill tile kernels, as for the first wave
		err := prefillSpan(from, to)
		inDecode = true
		if err != nil {
			return err
		}
		if err := driver.SynchronizeDevice(); err != nil {
			return err
		}
		admitDur += time.Since(t0)
		return nil
	}

	// Hybrid models verify a round with the recurrent state advanced for every
	// position fed, accepted or not; a round with a rejection restores the state
	// from before the round and feeds only what was accepted.
	var snapState, snapHist backend.DevicePtr
	if specW > 0 && recurrent {
		snapState, _ = driver.Alloc(int64(recurrentStateFloats) * 4)
		snapHist, _ = driver.Alloc(int64(recurrentHistFloats) * 4)
		if snapState == nil || snapHist == nil {
			return nil, fmt.Errorf("GenerateBatched: alloc recurrent-state snapshot buffers")
		}
		own(snapState)
		own(snapHist)
	}

	topVHost := make([]float32, decodeRows*topKFilter)
	topIHost := make([]int32, decodeRows*topKFilter)
	choice := make([]int32, specT)
	emitted := make([][]int32, B)
	replayTok, replayPos := make([]int32, decodeRows), make([]int32, decodeRows)

	for step := 0; nLeft > 0; step++ {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		default:
		}
		if moeStore && mr.experts.cache != nil && step%mr.experts.cache.every == 0 {
			if _, rerr := mr.experts.cache.refresh(); rerr != nil {
				return nil, rerr
			}
		}
		if moeStore && step == 0 {
			mr.experts.cache.markDecodeStart()
		}
		stepT0 := time.Now()
		stepGain, stepGainRows = 0, 0
		n := nActive
		decodeSteps++
		decodeRowSteps += n
		T := 1
		treeRound := false
		if specW > 0 {
			anyDraft, maxDraft, anyBranch := false, 0, false
			stepGain, stepGainRows = 0, 0
			for s := 0; s < n; s++ {
				drafts[s], treeDrafts[s] = nil, nil
				if !specOn[s] || done[s] || capped[s] {
					continue
				}
				room := int(kvSlots) - 2 - int(pos[s])
				var d []int32
				if tp, ok := props[s].(treeProposer); ok && treeCap > 0 {
					if tr := tp.draftTree(cur[s], min(treeCap, max(room, 0))); tr.Len() > 0 {
						if tr.Len() > room {
							tr = tr.Prune(max(room, 0))
						}
						// The ledger knows which draft widths pay for drafts this confident (speculateCost.go).
						g := treeGain(tr)
						stepGain, stepGainRows = stepGain+g, stepGainRows+1
						if k := ledger.allow(tr.Len(), gainBucket(g)); k < tr.Len() {
							tr = tr.Prune(k)
						}

						d = treeTokens(tr)
						if !isChain(tr) {
							treeDrafts[s], anyBranch = tr, true
						}
					}
				} else {
					d = nil
					if w := ledger.allow(specW, gainMid); w > 0 {
						d = props[s].draft(cur[s], w)
					}
					if len(d) > room {
						d = d[:max(room, 0)]
					}
				}
				drafts[s] = d
				anyDraft = anyDraft || len(d) > 0
				maxDraft = max(maxDraft, len(d))
			}
			if anyDraft {
				T = chainT

				if anyBranch {
					// A branching tree somewhere in the batch: the whole tile is a tree tile (a
					// chain is the tree whose every node has one child).
					treeRound = true
					for s := 0; s < n; s++ {
						if treeDrafts[s] == nil && len(drafts[s]) > 0 {
							drafts[s] = drafts[s][:min(len(drafts[s]), treeCap)]
							treeDrafts[s] = chainTree(drafts[s])
						}
					}
					T = treeTileNodes(maxDraft, treeCap) + 1
				} else {
					// Chains only. With trees available the verify tile is flat in width up to
					// treeCap+1 positions, so a chain from a treeProposer may use all of it;
					// every other chain stays within the chain window.
					maxDraft = 0
					for s := 0; s < n; s++ {
						lim := specW
						if _, ok := props[s].(treeProposer); ok && treeCap > 0 {
							lim = treeCap
						}
						if len(drafts[s]) > lim {
							drafts[s] = drafts[s][:lim]
						}
						maxDraft = max(maxDraft, len(drafts[s]))
					}
					if maxDraft > specW {
						T = treeTileNodes(maxDraft, treeCap) + 1
					} else if brainDraft {
						T = specTile(maxDraft, specW) + 1 // the brain drafts short when it is unsure: verify only what was drafted
					}
				}
			}
		}
		cnt := n * T
		if treeRound {
			for s := 0; s < n; s++ {
				tr := treeDrafts[s]
				if tr == nil {
					tr = &tree.Tree{}
				}
				treeSeqBuf.fillRow(cnt, s, T, pos[s], cur[s], tr, rowTok)
			}
			copy(rowPos[:cnt], treeSeqBuf[:cnt])
			treeSeq = treeSeqBuf
		}
		for s := 0; s < n && !treeRound; s++ {
			base := s * T
			rowTok[base], rowPos[base] = cur[s], pos[s]
			for k := 1; k < T; k++ {
				d := drafts[s]
				switch {
				case k <= len(d):
					rowTok[base+k], rowPos[base+k] = d[k-1], pos[s]+int32(k)
				case hybridPadSkip:
					rowTok[base+k], rowPos[base+k] = cur[s], -1
				default:
					// Padding repeats the row's last real position, which rewrites the
					// same K/V.
					tok, p := cur[s], pos[s]
					if len(d) > 0 {
						tok, p = d[len(d)-1], pos[s]+int32(len(d))
					}
					rowTok[base+k], rowPos[base+k] = tok, p
				}
			}
		}

		sh, serr := shapeFor(n, T)
		if serr != nil {
			return nil, fmt.Errorf("GenerateBatched: %w", serr)
		}
		if T > 1 && recurrent {
			if err := driver.MemcpyD2D(snapState, 0, deltaStateBase, 0, int64(recurrentStateFloats)*4); err != nil {
				return nil, fmt.Errorf("GenerateBatched: snapshot recurrent state: %w", err)
			}
			if err := driver.MemcpyD2D(snapHist, 0, deltaHistBase, 0, int64(recurrentHistFloats)*4); err != nil {
				return nil, fmt.Errorf("GenerateBatched: snapshot recurrent history: %w", err)
			}
		}
		tL0 := time.Now()
		err := runPrefillTile(sh, 0, rowPos[:cnt], rowTok[:cnt], rowPos[:cnt])
		treeSeq = nil
		if err != nil {
			return nil, fmt.Errorf("GenerateBatched: decode step %d: %w", step, err)
		}

		tLayers += time.Since(tL0)

		hidden := dActPool.Offset(int64(sh.mp.HiddenIn*4), int64(cnt*embDim*4))
		tH0 := time.Now()
		// The head behind the layers is compiled like them: final norm (+ the Hadamard head rotation), LM head and top-k are ONE
		// recorded program per (hidden address, rows). A memory head or a grammar needs the logits on the way (their own device work
		// runs between the two halves), so those rounds replay the program in two parts.
		topRows := cnt
		splitHead := extras.MemHead != nil || (T == 1 && constrainer != nil)
		recordLogits := func(r *backend.Rec) {
			// A model without a final norm (Qwen4: its last hyper-connection mixer ends in the head's input) reads hidden.
			headIn := hidden
			if mr.finalNormPtr != nil {
				r.Call("RMSNorm", r.Ext(hidden), r.Ext(mr.finalNormPtr), r.Ext(dNormBuf), cnt, embDim, 1e-6, normType)
				headIn = dNormBuf
			}
			mr.recordRotateHeadInput(r, headIn, cnt, embDim)
			if mr.lmHeadPtr != nil {
				r.Call("QuantizedMatMul", r.Ext(headIn), r.Ext(mr.lmHeadPtr), r.Ext(dLogits), cnt, headVocab, embDim, false, false, mr.lmHeadQuantType)
				if inkling && cfg.FinalLogitSoftcapping > 0 {
					// the cap is monotonic, so top-k is unchanged, but the sampled distribution is the capped one
					r.Call("SoftCap", r.Ext(dLogits), r.Ext(dLogits), float32(cfg.FinalLogitSoftcapping), cnt*headVocab)
				}
			}
		}
		recordTopK := func(r *backend.Rec) {
			r.Call("GPUTopKBatch", r.Ext(dLogits), r.Ext(dTopV), r.Ext(dTopI), topKFilter, headVocab, topRows)
		}
		launchHead := func(part headPart) error {
			p, perr := headProgs.GetOr(headProgKey{hidden: hidden.Uintptr() + uintptr(backend.PtrOffsetBytes(hidden)), rows: cnt, part: part}, func() (*backend.Program, error) {
				r := backend.NewRec(eng, driverCtx)
				if part != headTopK {
					recordLogits(r)
				}
				if part != headLogits {
					recordTopK(r)
				}
				return r.Build(nil)
			})
			if perr != nil {
				return fmt.Errorf("head program: %w", perr)
			}
			return p.Launch()
		}
		if !splitHead {
			if err := launchHead(headFused); err != nil {
				return nil, err
			}
		} else {
			if err := launchHead(headLogits); err != nil {
				return nil, err
			}
			if extras.MemHead != nil { // W13: every row is corrected by a pure function of its own head input (draft-tree and verification rows alike)
				if err := extras.MemHead.Apply(driverCtx, dNormBuf, dLogits, cnt, headVocab); err != nil {
					return nil, fmt.Errorf("GenerateBatched: decode step %d: memory head: %w", step, err)
				}
			}
			if T == 1 {
				constrainer.Step()
				constrainer.Gather(driverCtx, eng, dLogits, headVocab)
			}
			if err := launchHead(headTopK); err != nil {
				return nil, err
			}
		}
		if T == 1 {
			if err := constrainer.LaunchWide(driverCtx, eng, dTopI, topKFilter); err != nil {
				return nil, fmt.Errorf("GenerateBatched: decode step %d: grammar: %w", step, err)
			}
		}

		tHead += time.Since(tH0)
		for s := 0; s < n; s++ {
			slotKeys[s] = reqKey(orig[s])
		}
		if err := smp.launch(driverCtx, samplerRound{n: n, tile: T, topV: dTopV, topI: dTopI,
			skip: func(s int) bool { return done[s] || capped[s] }, cfg: rowCfg, history: history, drafts: drafts, trees: treeDrafts,
			pos: pos, key: slotKeys, cons: constrainer}); err != nil {
			return nil, fmt.Errorf("GenerateBatched: decode step %d: %w", step, err)
		}
		tS0 := time.Now()
		if err := driver.CommitDeferred(driverCtx.Stream); err != nil {
			return nil, err
		}
		if err := driver.SynchronizeDevice(); err != nil {
			return nil, err
		}
		tHostStart := time.Now()
		tGPUWait += tHostStart.Sub(tS0)
		if err := smp.read(driver); err != nil {
			return nil, err
		}
		if T == 1 {
			if err := constrainer.ReadWide(driver); err != nil {
				return nil, err
			}
		}
		// The candidates themselves are only read back for the few host decisions that
		// remain: grammar rows the sampler cannot take.
		candsFetched := false
		if T == 1 && constrainer.NeedsCandidates() {
			if err := driver.MemcpyD2H(sliceAsBytes(topIHost[:cnt*topKFilter]), dTopI); err != nil {
				return nil, err
			}
			candsFetched = true
		}
		row := func(s, k int) ([]float32, []int32) {
			lo := (s*T + k) * topKFilter
			return topVHost[lo : lo+topKFilter], topIHost[lo : lo+topKFilter]
		}

		// What each row confirmed this round: the model's own choice at position 0,
		// then one more for every guess that matched it. The device sampler decided it
		// all (greedy arg max, exact speculative acceptance for chains and trees); the
		// host unpacks the records.
		accepts := make([]int, n)
		replay := false
		for s := 0; s < n; s++ {
			if done[s] || capped[s] {
				emitted[s] = nil
				continue
			}
			d := drafts[s]
			nAcc, em, path, ch := smp.result(s)
			emitted[s] = append(emitted[s][:0], em...)
			if T == 1 {
				if constrainer.DeviceRow(s) {
					constrainer.Accept(s, emitted[s][0])
				} else if constrainer.WideRow(s) {
					if tok, ok := constrainer.AcceptWide(s); ok {
						emitted[s][0] = tok
					}
				} else if candsFetched {
					_, ix := row(s, 0)
					if tok, constrained := constrainer.Pick(s, ix, nil); constrained {
						emitted[s][0] = tok
					}
				}
				continue
			}
			treeAccepted[s] = nil
			accepts[s] = nAcc
			copy(choice[:T], ch)
			if treeDrafts[s] != nil {
				acc := make([]int, len(path))
				for i, nd := range path {
					acc[i] = int(nd)
				}
				treeAccepted[s] = acc
			}
			specRounds++
			specDrafted += len(d)
			specAccepted += accepts[s]
			if accepts[s] < len(d) {
				replay = true
			}
			if len(d) > 0 && props[s] != nil {
				choiceCopy := append([]int32(nil), choice[:T]...)
				specIters[s]++
				specTokens[s] += len(emitted[s])
				if props[s].advance(choiceCopy, accepts[s], emitted[s], specIters[s], specTokens[s]) {
					specOn[s] = false
				}
			}
		}
		if treeRound {
			specTreeRounds++
			// Bring each row's accepted path to the contiguous KV slots the next round
			// expects (its K/V sit in scratch slots base+1+node).
			stride, any := 1+2*(T-1), false
			for s := 0; s < n; s++ {
				treeMoves[s*stride] = 0
				if !done[s] && !capped[s] {
					m := treePathMoves(treeMoves[s*stride:s*stride:s*stride+stride], pos[s], treeAccepted[s])
					treeMoves[s*stride] = m[0]
					any = any || m[0] > 0
				}
			}
			if any {
				if err := driver.MemcpyH2D(dTreeMoves, sliceAsBytes(treeMoves[:n*stride])); err != nil {
					return nil, fmt.Errorf("GenerateBatched: upload tree moves: %w", err)
				}
				if err := treeEng.KVTreeCompact(driverCtx, treePool, dTreeTab, dTreeMoves, len(treeRegions), n, T-1, perSeqFloats, treeBlockBytes); err != nil {
					return nil, fmt.Errorf("GenerateBatched: compact accepted tree path: %w", err)
				}
				if err := driver.CommitDeferred(driverCtx.Stream); err != nil {
					return nil, err
				}
			}
		}
		if T > 1 && recurrent && replay {
			// Put the recurrent state back to where the round started and feed each row
			// only the positions it kept; the rest of its tile is padding.
			if err := driver.MemcpyD2D(deltaStateBase, 0, snapState, 0, int64(recurrentStateFloats)*4); err != nil {
				return nil, fmt.Errorf("GenerateBatched: restore recurrent state: %w", err)
			}
			if err := driver.MemcpyD2D(deltaHistBase, 0, snapHist, 0, int64(recurrentHistFloats)*4); err != nil {
				return nil, fmt.Errorf("GenerateBatched: restore recurrent history: %w", err)
			}
			// The replay only has to cover the longest run any row kept, so it feeds a
			// narrower tile than the verification did.
			tr := 1
			for s := 0; s < n; s++ {
				tr = max(tr, accepts[s]+1)
			}
			shR, rerr := shapeFor(n, tr)
			if rerr != nil {
				return nil, fmt.Errorf("GenerateBatched: %w", rerr)
			}
			for s := 0; s < n; s++ {
				for k := 0; k < tr; k++ {
					i := s*tr + k
					if k <= accepts[s] {
						replayTok[i], replayPos[i] = rowTok[s*T+k], rowPos[s*T+k]
					} else {
						replayTok[i], replayPos[i] = rowTok[s*T], -1
					}
				}
			}
			if err := runPrefillTile(shR, 0, replayPos[:n*tr], replayTok[:n*tr], replayPos[:n*tr]); err != nil {
				return nil, fmt.Errorf("GenerateBatched: replay after a rejected guess: %w", err)
			}
			if err := driver.SynchronizeDevice(); err != nil {
				return nil, err
			}
		}

		for s := 0; s < n; s++ {
			if done[s] || capped[s] {
				continue
			}
			for _, tok := range emitted[s] {
				if tok < 0 || int(tok) >= vocabSize {
					return nil, fmt.Errorf("GenerateBatched: step %d seq %d sampled out-of-range token %d (vocab %d)", step, orig[s], tok, vocabSize)
				}
				history[s] = append(history[s], tok)
				if mr.Tokenizer != nil && mr.Tokenizer.IsStopToken(tok) {
					// A stop token ends the row and is not part of its answer: the
					// tokens a speculative round confirmed after it are dropped too.
					done[s] = true
					nLeft--
					break
				}
				outToks[s] = append(outToks[s], tok)
				if watching := constrainer.Watching(); (onToken != nil || watching) && mr.Tokenizer != nil {
					if txt, derr := mr.Tokenizer.Decode([]int32{tok}); derr == nil {
						if onToken != nil {
							onToken(orig[s], txt)
						}
						if watching {
							constrainer.Observe(s, txt)
						}
					}
				}
				if len(outToks[s]) >= rowMax[s] {
					capped[s] = true
					nLeft--
					break
				}
			}
			if !done[s] && !capped[s] {
				cur[s] = emitted[s][len(emitted[s])-1]
				pos[s] += int32(len(emitted[s]))
				if specW > 0 && len(drafts[s]) == 0 && props[s] != nil {
					props[s].observe(emitted[s])
				}
			}
		}
		tHost += time.Since(tHostStart)
		tSync += time.Since(tS0)
		if specW > 0 {
			stepEmitted := 0
			for s := 0; s < n; s++ {
				stepEmitted += len(emitted[s])
			}
			bucket := gainMid
			if stepGainRows > 0 {
				bucket = gainBucket(stepGain / float64(stepGainRows))
			}
			ledger.observe(n, T, stepEmitted, time.Since(stepT0), bucket)
		}

		if compactable {
			for s := 0; s < nActive; {
				if !done[s] && !capped[s] {
					s++
					continue
				}
				if continuous {
					// The slot is about to be refilled: write the finished request's result now.
					if err := finalize(s); err != nil {
						return nil, err
					}
				}
				if last := nActive - 1; s != last {
					if err := swapSlots(s, last); err != nil {
						return nil, err
					}
				}
				nActive--
			}
			if continuous && nextReq < N && (B-nActive >= min(admitMin, N-nextReq) || nActive == 0) {
				if err := admit(); err != nil {
					return nil, fmt.Errorf("GenerateBatched: admit queued requests: %w", err)
				}
			}
		}
	}
	decodeDur = time.Since(decodeStart) - admitDur
	for s := 0; s < B; s++ {
		if err := finalize(s); err != nil {
			return nil, err
		}
	}
	cachedTokens := 0
	for _, n := range cacheReuse {
		cachedTokens += n
	}
	if continuous {
		// The prefix every request shares was computed once (for slot 0's first wave entry).
		cachedTokens = totalCached + sharedPrefix*(B-1)
	}
	if cacheN > 0 {
		// Remember what each region now holds: the prompt plus every generated
		// token whose K/V was written. Slot s is region cacheR0+s, whichever row it
		// currently carries.
		mr.prefixKV.commit(cacheR0, cacheKeys, outToks, cacheReuse, newCkpts)
		if extras.AttnMass != nil { // the measurement prompt (candidates and question, maybe fewer layers) is nobody's prefix: only its own region is emptied, the other conversations keep theirs
			mr.prefixKV.invalidate(cacheR0, B)
		}
		chunks.invalidateApprox(cacheR0)
		cacheOK = true
	}
	if stats != nil {
		pt := 0
		for _, p := range allPrompts {
			pt += len(p)
		}
		*stats = BatchedStats{
			B: B, PrefillTokens: pt - cachedTokens, CachedTokens: cachedTokens, PrefillDur: prefillDur + admitDur,
			DecodeTokens: decTokens, DecodeDur: decodeDur,
			DecodeLayersDur: tLayers, DecodeHeadDur: tHead, DecodeSyncDur: tSync,
			DecodeGPUWaitDur: tGPUWait, DecodeHostDur: tHost, DecodeLMGemvDur: tGemv,
			Truncated:   truncated,
			SpecRounds:  specRounds,
			SpecDrafted: specDrafted, SpecAccepted: specAccepted, SpecTreeRounds: specTreeRounds,
			Requests: N, Slots: B, Refills: refills, SharedPrefix: sharedPrefix, DecodeSteps: decodeSteps, DecodeRowSteps: decodeRowSteps,
		}
	}
	return results, nil
}
