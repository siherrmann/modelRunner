package llm

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"

	gengine "github.com/siherrmann/gpuer/core/engine"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/formats/onnx"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/llm/graphs"
)

// Model loading: the constructors and the weight/tokenizer/graph setup they
// drive. This is the longest single concern in the package, which is why it is
// its own file rather than sitting at the top of engine.go.

// coldFileCounter makes each load's disk-offload scratch-file name unique
// within this process, even when multiple loads race concurrently (each
// increments before reading, so two concurrent loads can never see the same
// value). See its one call site's comment for why PID alone isn't enough.
var coldFileCounter atomic.Uint64

func nextColdFileID() uint64 { return coldFileCounter.Add(1) }

// weightChunkSafetyBytesFor returns the largest byte offset this driver
// allows binding into a single weight buffer -- gkvcache.
// WEIGHT_CHUNK_SAFETY_BYTES (the Apple Silicon/Metal buffer-offset
// wraparound limit) for Metal, or a value no real model will ever reach
// for any backend that binds kernel arguments as raw pointers instead
// (NeedsPointerArgICBKernels -- ROCm, CUDA, CPU all implement it and
// return true; Metal doesn't implement it at all). See gkvcache.
// PlanWeightChunksWithLimit's doc comment for why this matters: splitting
// a model into more separate VRAM allocations than the hardware actually
// requires measured real decode throughput loss on ROCm from those
// allocations landing far apart in address space.
func weightChunkSafetyBytesFor(driver backend.GPUDriver) int64 {
	if t, ok := driver.(interface{ NeedsPointerArgICBKernels() bool }); ok && t.NeedsPointerArgICBKernels() {
		return int64(1) << 60
	}
	return gkvcache.WEIGHT_CHUNK_SAFETY_BYTES
}

// TODO: add comment
func resolveKVBudgetBytes(explicit int64, gpuLimitMB int) int64 {
	if explicit > 0 {
		return explicit
	}
	if gpuLimitMB > 0 {
		return int64(gpuLimitMB) * (1 << 20) / 4
	}
	return DEFAULT_KV_BUDGET_BYTES
}

// resolveKVQuantMode picks the KV-cache format for a load: "q8_0" or "q4_1"
// (block formats the batched attention kernels read and write directly), or ""
// for the fp32 pool.
//
// kvQuant is the caller's request (RunnerOptions.KVQuant, default "q8_0"):
// "q8_0" is the default and is near-lossless; "q4_0"/"q4_1" are the smaller
// optional format (both map onto the 24-byte block_q4_1); "fp32"/"none" keep the
// full-precision pool. Formats this engine does not implement (fp16, fp8, fp4,
// turbo4) fall back to fp32 with a note, as does a backend whose math engine
// lacks the quantized-KV kernels (Metal, CUDA and the older ROCm kernel
// bundles) -- so asking for quantization never breaks a load, it just may not
// shrink the cache.
//
// The returned note is non-empty when the result differs from the request.
func resolveKVQuantMode(kvQuant string, engine any) (mode, note string) {
	want := canonicalKVQuantMode(strings.ToLower(strings.TrimSpace(kvQuant)))
	switch want {
	case "", "fp32", "f32", "none", "off":
		return "", ""
	case "q8_0", "q4_1":
	default:
		return "", fmt.Sprintf("KV quantization %q is not implemented; using the fp32 KV cache (supported: q8_0, q4_0/q4_1, fp32)", kvQuant)
	}

	if !backend.SupportsKVQuant(engine, want) {
		return "", fmt.Sprintf("this backend has no %s KV-cache kernels; using the fp32 KV cache (about %.1fx more VRAM per token)", want, 1/kvBytesPerFP32Byte(want))
	}
	return want, ""
}

// kvBlockBytes is the size in bytes of one 32-value block of a KV quantization format.
func kvBlockBytes(mode string) int {
	if mode == "q4_1" {
		return 24
	}
	return 36
}

// canonicalKVQuantMode maps the q4_0 spelling onto the block format that
// implements it (block_q4_1).
func canonicalKVQuantMode(kvQuant string) string {
	if kvQuant == "q4_0" {
		return "q4_1"
	}
	return kvQuant
}

// TODO: add comment
func quantizeWholeTensorToQ4_K(packedQuant string, tInfo formats.TensorInfo) ([]byte, bool) {
	n, ok := q4KRequantPlan(packedQuant, tInfo, tInfo.Data, true)
	if !ok {
		return nil, false
	}
	if len(tInfo.Dims) < 2 {
		return nil, false
	}
	rowElems := int(tInfo.Dims[len(tInfo.Dims)-1])
	if rowElems <= 0 || n%rowElems != 0 {
		return nil, false
	}
	rows := n / rowElems
	bytesPerElem := len(tInfo.Data) / n

	rowsPerChunk := (1 << 20) / (rowElems * 4)
	if rowsPerChunk < 1 {
		rowsPerChunk = 1
	}

	out := make([]byte, formats.Q4_KBytesForElemCount(n))
	f32 := make([]byte, rowsPerChunk*rowElems*4)
	for r0 := 0; r0 < rows; r0 += rowsPerChunk {
		r1 := r0 + rowsPerChunk
		if r1 > rows {
			r1 = rows
		}
		chunkElems := (r1 - r0) * rowElems

		chunk := tInfo
		chunk.Data = tInfo.Data[r0*rowElems*bytesPerElem : r1*rowElems*bytesPerElem]
		chunk.Dims = []uint64{uint64(r1 - r0), uint64(rowElems)}
		if err := formats.DequantizeTensor(chunk, f32[:chunkElems*4]); err != nil {
			return nil, false
		}
		dstFrom := formats.Q4_KBytesForElemCount(r0 * rowElems)
		dstTo := formats.Q4_KBytesForElemCount(r1 * rowElems)
		if err := formats.QuantizeF32ToQ4_KBytes(f32[:chunkElems*4], out[dstFrom:dstTo]); err != nil {
			return nil, false
		}
	}
	return out, true
}

// pageCacheReleaser is whichever checkpoint reader is backing this load
// -- GGUF or safetensors, single-file or sharded.
//
// It exists so the load path can drop the mapped copy of the weights as
// it goes without caring which format it came from. Before this the
// releases below were written against the GGUF reader specifically, so a
// safetensors checkpoint kept its entire mapping resident alongside the
// device copy for the whole load: the process held the model twice, and
// the unquantized safetensors copy is the larger of the two.
type pageCacheReleaser interface {
	ReleasePageCache() error
}

func resolveWeightQuant(detected, requested string, explicit bool) (string, error) {
	canon := func(q string) string {
		switch strings.ToLower(q) {
		case "q4_k", "q4_k_m", "q4_k_s":
			return "q4_k"
		default:
			return strings.ToLower(q)
		}
	}
	want := canon(requested)
	asksForNothing := want == "" || want == "none" || want == "f32" || want == "fp32"

	if detected != "none" && detected != "" {
		if explicit && !asksForNothing && want != canon(detected) {
			return "", fmt.Errorf("weight quantization %q was requested but this checkpoint is already %s; "+
				"re-quantizing between quantized formats is not supported (omit the option to load it as %s)",
				requested, detected, detected)
		}
		return detected, nil
	}

	if asksForNothing {
		return "none", nil
	}
	switch want {
	case "q4_k":
		return "q4_k", nil
	default:
		if explicit {
			return "", fmt.Errorf("weight quantization %q is not implemented for an unquantized checkpoint; "+
				"supported: q4_k (or omit the option to load the weights unquantized)", requested)
		}
		return "none", nil
	}
}

// NewModelRunner loads the language model checkpoint at modelPath (a GGUF
// file, a safetensors file or folder) with the options o.
func NewModelRunner(modelPath string, o RunnerOptions) (_ *ModelRunner, retErr error) {
	platform, gpuLimitMB, verbose := o.Platform, o.GPULimitMB, o.Verbose
	offloadStorage, pinnedRatio := o.OffloadStorage, o.PinnedRatio
	weightQuant, kvQuant, qos := o.WeightQuant, o.KVQuant, o.QoS
	weightQuantExplicit := weightQuant != ""
	if kvQuant == "" {
		kvQuant = "q8_0"
	}

	g, err := gpuer.New(platform, gpuer.WithQoS(qos))
	if err != nil {
		return nil, fmt.Errorf("failed to initialize gpuer engine: %w", err)
	}
	// Every error return below would otherwise leak the driver context created
	// above: the caller only gets a ModelRunner (whose Close releases it) on
	// success. A leaked live ROCm context makes process exit hang.
	defer func() {
		if retErr != nil {
			_ = g.Close()
		}
	}()

	stream, errS := g.Driver.CreateStream()
	if errS != nil {
		return nil, fmt.Errorf("failed to create stream: %w", errS)
	}
	driverCtx := backend.DriverContext{Driver: g.Driver, Stream: stream}

	var reader *gguf.Reader
	var mappedSource pageCacheReleaser
	var extractor formats.LayerWeightExtractor
	var tok *text.BPETokenizer
	var sourceCloser io.Closer       // the safetensors file(s) the weights are read from, closed with the runner
	var expertFold *formats.Hadamard // the Hadamard fold of the routed experts (ternary Qwen4), rotated at run time

	if strings.HasSuffix(modelPath, ".onnx") {
		onnxModel, err := onnx.ParseFile(modelPath)
		if err != nil {
			return nil, fmt.Errorf("failed to parse ONNX file: %w", err)
		}
		extractor = onnx.NewONNXExtractor(onnxModel)

		dir := filepath.Dir(modelPath)
		tokJsonPath := filepath.Join(dir, "text.json")
		tok, err = LoadTokenizerFromJSON(tokJsonPath)
		if err != nil {
			return nil, fmt.Errorf("failed to load external tokenizer from JSON: %w", err)
		}
	} else if strings.HasSuffix(modelPath, ".safetensors") || strings.HasSuffix(modelPath, ".json") || isDir(modelPath) {
		var stProvider safetensors.TensorProvider
		isDisk := offloadStorage == core.OFFLOAD_DISK

		if strings.HasSuffix(modelPath, ".safetensors") {
			stR, err := safetensors.ParseFileWithDirectDisk(modelPath, isDisk)
			if err != nil {
				return nil, fmt.Errorf("failed to parse safetensors file: %w", err)
			}
			stProvider = stR
		} else if strings.HasSuffix(modelPath, ".json") {
			stM, err := safetensors.ParseIndexFile(modelPath)
			if err != nil {
				return nil, fmt.Errorf("failed to parse safetensors index file: %w", err)
			}
			stProvider = stM
		} else {
			stM, err := safetensors.ParseDir(modelPath)
			if err != nil {
				return nil, fmt.Errorf("failed to parse safetensors directory: %w", err)
			}
			stProvider = stM
		}
		if c, ok := stProvider.(io.Closer); ok {
			sourceCloser = c
		}
		if pc, ok := stProvider.(pageCacheReleaser); ok {
			mappedSource = pc
		}

		stEx := safetensors.NewSafetensorsExtractor(stProvider)
		if err := stEx.ConfigErr(); err != nil {
			if sourceCloser != nil {
				_ = sourceCloser.Close()
			}
			return nil, fmt.Errorf("model config: %w", err)
		}
		extractor = stEx

		dir := modelPath
		if !isDir(modelPath) {
			dir = filepath.Dir(modelPath)
		}
		// Qwen4 ships its own tiktoken tokenizer and keeps the Hugging Face one in tokenizer-compat/.
		tokJsonPath := filepath.Join(dir, "vocab.json")
		for _, p := range []string{"tokenizer.json", filepath.Join("tokenizer-compat", "tokenizer.json")} {
			if _, err := os.Stat(filepath.Join(dir, p)); err == nil {
				tokJsonPath = filepath.Join(dir, p)
				break
			}
		}
		tok, err = LoadTokenizerFromJSON(tokJsonPath)
		if err != nil {
			tok = &text.BPETokenizer{}
		}
		if stopIDs, serr := resolveGenerationStopIDs(dir); serr == nil {
			for _, id := range stopIDs {
				tok.AddStopID(id)
			}
		}
	} else {
		isDisk := offloadStorage == core.OFFLOAD_DISK
		r, err := gguf.ParseFileWithDirectDisk(modelPath, isDisk)
		if err != nil {
			return nil, fmt.Errorf("failed to parse GGUF file: %w", err)
		}
		tok, err = LoadTokenizer(r)
		if err != nil {
			r.Close()
			return nil, fmt.Errorf("failed to initialize tokenizer: %w", err)
		}
		if gguf.IsQwen4Exp(r) {
			// The ternary Qwen4 is read through its Hugging Face view and loads like that checkpoint; the view owns the
			// fold of its dense weights, the experts' fold becomes the run-time rotation below.
			q, qerr := gguf.OpenQwen4Exp(r, isDisk)
			if qerr != nil {
				r.Close()
				return nil, qerr
			}
			extractor, mappedSource, sourceCloser = q, q, qwen4ExpCloser{q, r}
			expertFold = q.ExpertRotation()
		} else {
			reader = r
			mappedSource = r
			extractor = gguf.NewGGUFExtractor(reader)
		}
	}

	cfg := extractor.GetModelConfig()

	modelDir := modelPath
	if !isDir(modelPath) {
		modelDir = filepath.Dir(modelPath)
	}
	diffusion, err := resolveBlockDiffusion(cfg, o.BlockDiffusion, filepath.Join(modelDir, "tokenizer_config.json"), tok)
	if err != nil {
		if sourceCloser != nil {
			_ = sourceCloser.Close()
		}
		if reader != nil {
			reader.Close()
		}
		return nil, err
	}

	if reader != nil {
		if _, hasSSM := reader.GetMetadataUint32(cfg.Architecture + ".ssm.state_size"); hasSSM {
			archLower := strings.ToLower(cfg.Architecture)
			if !strings.Contains(archLower, "qwen35") && !strings.Contains(archLower, "qwen3.5") && !strings.Contains(archLower, "qwen3_5") {
				reader.Close()
				return nil, fmt.Errorf(
					"architecture %q is a hybrid state-space/linear-attention model (found %s.ssm.state_size in the GGUF metadata) -- "+
						"not supported yet: only \"qwen35\" has a graph builder + GPU kernels for its Gated-DeltaNet recurrence; "+
						"this architecture's alternating SSM/attention layer shape has neither",
					cfg.Architecture, cfg.Architecture,
				)
			}
		}
	}

	_, _ = extractor.GetNonLayerWeights()

	detectedQuant := detectWeightQuant(extractor.GetTensorInfo)
	packedQuant, errWQ := resolveWeightQuant(detectedQuant, weightQuant, weightQuantExplicit)
	if errWQ != nil {
		if reader != nil {
			reader.Close()
		}
		return nil, errWQ
	}
	if verbose && packedQuant != detectedQuant {
		fmt.Fprintf(os.Stderr, "Quantizing weights to %s as they load (checkpoint is unquantized)\n", packedQuant)
	}

	tokenEmbdInfo, ok := extractor.GetTensorInfo("token_embd.weight")
	if !ok {
		if reader != nil {
			reader.Close()
		}
		return nil, fmt.Errorf("token_embd.weight tensor is missing")
	}
	if len(tokenEmbdInfo.Data) == 0 {
		if tInfo, ok := extractor.GetTensorInfo("token_embd.weight"); ok && len(tInfo.Data) > 0 {
			tokenEmbdInfo.Data = tInfo.Data
		}
	}

	var tokenEmbdPtr backend.DevicePtr
	var tokenEmbdQuantType backend.QuantType = backend.QUANT_FP_32
	var tokenEmbdF32 []byte

	if q, ok := quantizeWholeTensorToQ4_K(packedQuant, tokenEmbdInfo); ok {
		tokenEmbdInfo.Data = q
		tokenEmbdInfo.Type = 12
	}

	switch tokenEmbdInfo.Type {
	case 0:
		tokenEmbdQuantType = backend.QUANT_FP_32
	case 1:
		tokenEmbdQuantType = backend.QUANT_FP_16
	case 2:
		tokenEmbdQuantType = backend.QUANT_Q_4_0
	case 8:
		tokenEmbdQuantType = backend.QUANT_Q_8_0
	case 12:
		tokenEmbdQuantType = backend.QUANT_Q_4_K
	case 14:
		tokenEmbdQuantType = backend.QUANT_Q_6_K
	case 142:
		tokenEmbdQuantType = backend.QUANT_PQ_2_0
	case 30:
		tokenEmbdQuantType = backend.QUANT_BF_16
	default:
		tokenEmbdQuantType = backend.QUANT_BF_16
	}
	var tokenEmbdHost []byte

	if tokenEmbdPtr == nil && len(tokenEmbdInfo.Data) > 0 {

		if ptr, errAlloc := g.Driver.Alloc(int64(len(tokenEmbdInfo.Data))); errAlloc == nil {
			if errMem := g.Driver.MemcpyH2D(ptr, tokenEmbdInfo.Data); errMem == nil {
				tokenEmbdPtr = ptr
			} else {
				g.Driver.Free(ptr)
			}
		}
	}

	lmHeadInfo, hasOutputWeight := extractor.GetTensorInfo("output.weight")
	if !hasOutputWeight {
		lmHeadInfo = tokenEmbdInfo
	}
	if len(lmHeadInfo.Data) == 0 {
		if info, ok := extractor.GetTensorInfo("output.weight"); ok && len(info.Data) > 0 {
			lmHeadInfo.Data = info.Data
		} else {
			lmHeadInfo.Data = tokenEmbdInfo.Data
			lmHeadInfo.Type = tokenEmbdInfo.Type
		}
	}
	if !hasOutputWeight && tokenEmbdPtr != nil && tiedHeadSharesEmbedding(lmHeadInfo, cfg) {
		// A tied head IS the token embedding table (same bytes, same quantization): it is uploaded once and the head reads the embedding buffer (the
		// fallback below). A second upload cost one extra copy of the table (360 MB on Gemma-4-E4B, baseline/VramAudit-report.md).
		lmHeadInfo.Data = nil
	}

	var lmHeadPtr backend.DevicePtr
	var lmHeadQuantized bool
	var lmHeadQuantType backend.QuantType

	if len(lmHeadInfo.Data) > 0 {
		if q, ok := quantizeWholeTensorToQ4_K(packedQuant, lmHeadInfo); ok {
			lmHeadInfo.Data = q
			lmHeadInfo.Type = 12
		}
	}
	switch lmHeadInfo.Type {
	case 0:
		if len(lmHeadInfo.Data) > 0 {
			if ptr, errAlloc := g.Driver.Alloc(int64(len(lmHeadInfo.Data))); errAlloc == nil {
				if errMem := g.Driver.MemcpyH2D(ptr, lmHeadInfo.Data); errMem == nil {
					lmHeadPtr = ptr
					lmHeadQuantized = false
				} else {
					g.Driver.Free(ptr)
				}
			}
		}
	case 2:
		if len(lmHeadInfo.Data) > 0 {
			if ptr, errAlloc := g.Driver.Alloc(int64(len(lmHeadInfo.Data))); errAlloc == nil {
				if errMem := g.Driver.MemcpyH2D(ptr, lmHeadInfo.Data); errMem == nil {
					lmHeadPtr = ptr
					lmHeadQuantized = true
					lmHeadQuantType = backend.QUANT_Q_4_0
				} else {
					g.Driver.Free(ptr)
				}
			}
		}
	case 8:
		if len(lmHeadInfo.Data) > 0 {
			if ptr, errAlloc := g.Driver.Alloc(int64(len(lmHeadInfo.Data))); errAlloc == nil {
				if errMem := g.Driver.MemcpyH2D(ptr, lmHeadInfo.Data); errMem == nil {
					lmHeadPtr = ptr
					lmHeadQuantized = true
					lmHeadQuantType = backend.QUANT_Q_8_0
				} else {
					g.Driver.Free(ptr)
				}
			}
		}
	case 12:
		if len(lmHeadInfo.Data) > 0 {
			expectedQ4KSize := int(cfg.VocabularySize) * ((int(cfg.EmbeddingDim) + 255) / 256) * 144
			expectedBF16Size := int(cfg.VocabularySize) * int(cfg.EmbeddingDim) * 2
			if ptr, errAlloc := g.Driver.Alloc(int64(len(lmHeadInfo.Data))); errAlloc == nil {
				if errMem := g.Driver.MemcpyH2D(ptr, lmHeadInfo.Data); errMem == nil {
					lmHeadPtr = ptr
					lmHeadQuantized = true
					lmHeadQuantType = backend.QUANT_Q_4_K
					if len(lmHeadInfo.Data) == expectedBF16Size {
						lmHeadQuantType = backend.QUANT_BF_16
					} else if len(lmHeadInfo.Data) < expectedQ4KSize {
						lmHeadQuantType = backend.QUANT_BF_16
					}
				} else {
					g.Driver.Free(ptr)
				}
			}
		}
	case 13:
		if len(lmHeadInfo.Data) > 0 {
			if ptr, errAlloc := g.Driver.Alloc(int64(len(lmHeadInfo.Data))); errAlloc == nil {
				if errMem := g.Driver.MemcpyH2D(ptr, lmHeadInfo.Data); errMem == nil {
					lmHeadPtr = ptr
					lmHeadQuantized = true
					lmHeadQuantType = backend.QUANT_Q_5_K
				} else {
					g.Driver.Free(ptr)
				}
			}
		}
	case 14:
		if len(lmHeadInfo.Data) > 0 {
			if ptr, errAlloc := g.Driver.Alloc(int64(len(lmHeadInfo.Data))); errAlloc == nil {
				if errMem := g.Driver.MemcpyH2D(ptr, lmHeadInfo.Data); errMem == nil {
					lmHeadPtr = ptr
					lmHeadQuantized = true
					lmHeadQuantType = backend.QUANT_Q_6_K
				} else {
					g.Driver.Free(ptr)
				}
			}
		}
	case 3:
		if len(lmHeadInfo.Data) > 0 && keepQ4_1Native(cfg) {
			if ptr, errAlloc := g.Driver.Alloc(int64(len(lmHeadInfo.Data))); errAlloc == nil {
				if errMem := g.Driver.MemcpyH2D(ptr, lmHeadInfo.Data); errMem == nil {
					lmHeadPtr = ptr
					lmHeadQuantized = true
					lmHeadQuantType = backend.QUANT_Q_4_1
				} else {
					g.Driver.Free(ptr)
				}
			}
		}
	case 142:
		if len(lmHeadInfo.Data) > 0 {
			if ptr, errAlloc := g.Driver.Alloc(int64(len(lmHeadInfo.Data))); errAlloc == nil {
				if errMem := g.Driver.MemcpyH2D(ptr, lmHeadInfo.Data); errMem == nil {
					lmHeadPtr = ptr
					lmHeadQuantized = true
					lmHeadQuantType = backend.QUANT_PQ_2_0
				} else {
					g.Driver.Free(ptr)
				}
			}
		}
	case 1, 30:
		if len(lmHeadInfo.Data) > 0 {
			if ptr, errAlloc := g.Driver.Alloc(int64(len(lmHeadInfo.Data))); errAlloc == nil {
				if errMem := g.Driver.MemcpyH2D(ptr, lmHeadInfo.Data); errMem == nil {
					lmHeadPtr = ptr
					lmHeadQuantized = true
					lmHeadQuantType = backend.QUANT_BF_16
					if lmHeadInfo.Type == 1 {
						lmHeadQuantType = backend.QUANT_FP_16
					}
				} else {
					g.Driver.Free(ptr)
				}
			}
		}
	default:
		if len(lmHeadInfo.Data) > 0 && len(lmHeadInfo.Dims) >= 2 {
			numElements := int(lmHeadInfo.Dims[0] * lmHeadInfo.Dims[1])
			dInRaw, errAllocIn := g.Driver.Alloc(int64(len(lmHeadInfo.Data)))
			if errAllocIn == nil {
				defer g.Driver.Free(dInRaw)
				if errMem := g.Driver.MemcpyH2D(dInRaw, lmHeadInfo.Data); errMem == nil {
					dOutF32, errAllocOut := g.Driver.Alloc(int64(numElements * 4))
					if errAllocOut == nil {
						qEnum := backend.QUANT_BF_16
						if lmHeadInfo.Type == 1 {
							qEnum = backend.QUANT_FP_16
						}
						dq := backend.NewRec(g.Engine, driverCtx)
						dq.Call("Dequantize", dq.Ext(dInRaw), dq.Ext(dOutF32), numElements, qEnum)
						_ = dq.RunOnce(nil)
						lmHeadPtr = dOutF32
						lmHeadQuantized = false
					}
				}
			}
		}
	}
	if lmHeadPtr == nil && tokenEmbdPtr != nil {
		lmHeadPtr = tokenEmbdPtr
		lmHeadQuantized = (tokenEmbdQuantType != backend.QUANT_FP_32)
		lmHeadQuantType = tokenEmbdQuantType
	}
	_ = lmHeadQuantized
	if lmHeadPtr == nil {
		if reader != nil {
			reader.Close()
		}
		return nil, fmt.Errorf("output.weight / lm_head is missing or failed to upload")
	}

	var finalNormPtr backend.DevicePtr
	findTensor := func(candidates []string) (formats.TensorInfo, bool) {
		for _, c := range candidates {
			if info, ok := extractor.GetTensorInfo(c); ok {
				if len(info.Data) == 0 {
					if info, ok := extractor.GetTensorInfo(c); ok && len(info.Data) > 0 {
						d := info.Data
						info.Data = d
					}
				}
				if len(info.Data) > 0 {
					return info, true
				}
			}
			if info, ok := extractor.GetTensorInfo(c); ok && len(info.Data) > 0 {
				d := info.Data
				tType := uint32(0)
				if info, okInfo := extractor.GetTensorInfo(c); okInfo {
					tType = info.Type
				}
				return formats.TensorInfo{Name: c, Data: d, Type: tType}, true
			}
		}
		return formats.TensorInfo{}, false
	}
	normInfo, ok := findTensor([]string{
		"output_norm.weight",
		"norm.weight",
		"model.language_model.norm.weight",
		"model.norm.weight",
		"language_model.norm.weight",
	})
	if ok {
		normF32 := make([]byte, cfg.EmbeddingDim*4)
		if normInfo.Type == 0 && len(normInfo.Data) >= len(normF32) {
			copy(normF32, normInfo.Data)
		} else {
			_ = formats.DequantizeTensor(normInfo, normF32)
		}

		if ptr, err := g.Driver.Alloc(int64(len(normF32))); err == nil {
			_ = g.Driver.MemcpyH2D(ptr, normF32)
			finalNormPtr = ptr
		}
	}

	maxHeadCount := int(cfg.HeadCount)
	for _, h := range cfg.LayerHeadCounts {
		if int(h) > maxHeadCount {
			maxHeadCount = int(h)
		}
	}
	maxKVHeadCount := int(cfg.KVHeadCount)
	for _, kv := range cfg.LayerKVHeadCounts {
		if int(kv) > maxKVHeadCount {
			maxKVHeadCount = int(kv)
		}
	}
	maxIntermediateDim := int(cfg.IntermediateDim)
	for _, idim := range cfg.LayerIntermediateDims {
		if int(idim) > maxIntermediateDim {
			maxIntermediateDim = int(idim)
		}
	}

	maxHeadDim := int(cfg.HeadDim)
	if int(cfg.GlobalHeadDim) > maxHeadDim {
		maxHeadDim = int(cfg.GlobalHeadDim)
	}
	if maxHeadDim <= 0 {
		maxHeadDim = 256
	}

	layout := gkvcache.NewTransformerWeightsLayoutQuantized(
		int(cfg.EmbeddingDim),
		maxHeadCount,
		maxKVHeadCount,
		maxHeadDim,
		maxIntermediateDim,
		packedQuant,
	)

	maxSeqLen := 2048
	if cfg.ContextLength > 0 && int(cfg.ContextLength) < maxSeqLen {
		maxSeqLen = int(cfg.ContextLength)
	}

	layerKVHeads := make([]int, cfg.BlockCount)
	var kvHeads int
	for i := 0; i < int(cfg.BlockCount); i++ {
		layerKVHeads[i] = int(cfg.KVHeadCount)
		for _, name := range []string{fmt.Sprintf("blk.%d.attn_k.weight", i), fmt.Sprintf("layers.%d.self_attn.k_proj.weight", i)} {
			if tInfo, ok := extractor.GetTensorInfo(name); ok && len(tInfo.Dims) >= 2 {
				kDim := int(tInfo.Dims[1])
				hDim := int(cfg.HeadDim)
				if hDim > 0 && kDim%hDim == 0 {
					layerKVHeads[i] = kDim / hDim
					break
				}
			}
		}
	}

	maxHeadDim = int(cfg.HeadDim)
	if cfg.GlobalHeadDim > 0 && int(cfg.GlobalHeadDim) > maxHeadDim {
		maxHeadDim = int(cfg.GlobalHeadDim)
	}
	for i := 0; i < int(cfg.BlockCount); i++ {
		candidates := []string{
			fmt.Sprintf("blk.%d.attn_q_norm.weight", i),
			fmt.Sprintf("model.language_model.layers.%d.self_attn.q_norm.weight", i),
			fmt.Sprintf("layers.%d.self_attn.q_norm.weight", i),
			fmt.Sprintf("model.layers.%d.self_attn.q_norm.weight", i),
		}
		for _, c := range candidates {
			if qnInfo, ok := extractor.GetTensorInfo(c); ok && len(qnInfo.Dims) > 0 {
				if int(qnInfo.Dims[0]) > maxHeadDim {
					maxHeadDim = int(qnInfo.Dims[0])
				}
			}
		}
	}

	for l := 0; l < int(cfg.BlockCount); l++ {
		if len(cfg.LayerKVHeadCounts) > l && cfg.LayerKVHeadCounts[l] > 0 {
			kvHeads = int(cfg.LayerKVHeadCounts[l])
		} else {
			kvHeads = 2
		}
		layerKVHeads[l] = kvHeads
	}

	quantization := packedQuant
	pleDim := 0
	var defaultEmbScale float32 = 1.0
	normType := ""
	if strings.Contains(strings.ToLower(cfg.Architecture), "gemma4") || strings.Contains(strings.ToLower(cfg.Architecture), "gemma-4") {
		normType = "rmsnorm"
		pleDim = 256
		defaultEmbScale = float32(math.Sqrt(float64(cfg.EmbeddingDim)))
	} else if strings.HasPrefix(strings.ToLower(cfg.Architecture), "gemma") {
		normType = "gemmarmsnorm"
		defaultEmbScale = float32(math.Sqrt(float64(cfg.EmbeddingDim)))
	}
	if normType == "gemmarmsnorm" {
		layout.NormType = 0
	} else {
		layout.NormType = 1
	}
	if reader != nil {
		for name, t := range reader.Tensors() {
			if strings.HasPrefix(name, "blk.5.") {
				sample := []float32{}
				if t.Type == 0 && len(t.Data) >= 16 {
					for i := 0; i < 4 && (i+1)*4 <= len(t.Data); i++ {
						sample = append(sample, math.Float32frombits(uint32(t.Data[i*4])|uint32(t.Data[i*4+1])<<8|uint32(t.Data[i*4+2])<<16|uint32(t.Data[i*4+3])<<24))
					}
				}
			}
		}
	}
	var residentLayers []backend.DevicePtr
	var layerLogicalOffset []uint64
	var weightChunks gkvcache.WeightChunks
	var packedLayers [][]byte
	var residencePlan gkvcache.ResidencePlan
	var minResidentLayers int
	var promoteCeiling int // > 0: promotion never makes more layers resident than this (RunnerOptions.MaxResidentLayers, or what the VRAM rule decided)
	var chunkOfLayerPlan []int
	var offsetInChunkPlan []int64
	var chunkSizesPlan []int64
	var chunkLogicalBasePlan []uint64
	var floorChunkCountPlan int
	closeCtx, closeCancel := context.WithCancel(context.Background())
	// closeCtx lives as long as the runner; if loading fails before there is one,
	// release it so an abandoned load leaks nothing.
	loaded := false
	defer func() {
		if !loaded {
			closeCancel()
			if sourceCloser != nil {
				_ = sourceCloser.Close()
			}
		}
	}()
	var coldStore *gkvcache.ColdStore
	allLayersResident := false
	var pinnedStore *gkvcache.PinnedRows

	var layouts []gkvcache.TransformerWeightsLayout
	var loraPoolFloats uint64
	var loraMaxOut int
	var loraPool backend.DevicePtr
	if cfg.BlockCount > 0 {
		layouts = make([]gkvcache.TransformerWeightsLayout, cfg.BlockCount)
		for i := range layouts {
			lay, errLay := computeLayerLayout(extractor, i, cfg, packedQuant)
			if errLay != nil && (cfg.Inkling != nil || cfg.Qwen4 != nil) {
				if reader != nil {
					reader.Close()
				}
				return nil, errLay
			}
			if errLay == nil {
				layouts[i] = lay
			} else {
				layouts[i] = layout
			}
		}
		if o.LoRARank > 0 {
			var perr error
			loraPoolFloats, loraMaxOut, perr = planLoRA(extractor, layouts, o.LoRARank, o.LoRATargets, o.LoRAMinLayer)
			if perr != nil {
				return nil, perr
			}
			if loraPool, perr = allocLoRAPool(g.Driver, loraPoolFloats); perr != nil {
				return nil, perr
			}
		}
		residentLayers = make([]backend.DevicePtr, cfg.BlockCount)
		packedLayers = make([][]byte, cfg.BlockCount)
		numResident := 0

		perLayerBytes := make([]int64, cfg.BlockCount)
		var totalPackedSize int64
		for i := range perLayerBytes {
			perLayerBytes[i] = layouts[i].TotalBytes
			totalPackedSize += layouts[i].TotalBytes
		}
		var limitBytes int64
		if gpuLimitMB > 0 {
			limitBytes = int64(gpuLimitMB) << 20
		}
		if o.MinimalFloor {
			// The smallest limit PlanResidence accepts: fixed cost, two stream
			// slots and room for three resident layers, each as big as the
			// largest layer. A parked model needs no more than that.
			var maxLayer int64
			for _, b := range perLayerBytes {
				if b > maxLayer {
					maxLayer = b
				}
			}
			if minimal := int64(1<<20) + 5*maxLayer; minimal < totalPackedSize {
				limitBytes = minimal
			}
		}
		// No explicit limit (GPULimitMB) and a device that reports its memory: the VRAM rule decides (vrambudget.go). A model that fits stays fully resident; one that does not
		// streams its tail from host memory, and the pinned rows of the cold layers are off (they would take the VRAM the resident layers need).
		planHot := float32(pinnedRatio)
		if k := o.MaxResidentLayers; k > 0 && k < len(perLayerBytes) && !o.MinimalFloor {
			// An explicit cap: the first k layers are resident, the rest streams, and promotion never goes beyond (ModelRunner.promoteCeiling).
			var prefix, maxLayer int64
			for i, b := range perLayerBytes {
				if i < k {
					prefix += b
				}
				maxLayer = max(maxLayer, b)
			}
			limitBytes, planHot, promoteCeiling = prefix+2*maxLayer+1<<20, 0, k
		}
		if gpuLimitMB <= 0 && !o.MinimalFloor && promoteCeiling == 0 {
			if mi, ok := g.Driver.(backend.MemoryInfoer); ok {
				if free, total := mi.FreeMemory(); free > 0 {
					kvMode, _ := resolveKVQuantMode(kvQuant, g.Engine)
					vp, vperr := PlanVRAM(VRAMInput{
						FreeBytes: free, TotalBytes: total, SafetyBytes: int64(o.VRAMSafetyMB) << 20, Small: o.SmallModels, LayerBytes: perLayerBytes,
						FixedBytes: estimateKVPoolBytes(cfg, o.ContextLength, resolveKVBudgetBytes(o.KVBudgetBytes, 0), kvMode, o.KVOffloadDisk) + VRAMScratchBytes,
						HostBytes:  PhysicalMemoryBytes(),
					})
					if vperr != nil {
						return nil, fmt.Errorf("weight residence: %w", vperr)
					}
					if verbose || vp.Streaming() {
						fmt.Fprintln(os.Stderr, vp.String())
					}
					if vp.Streaming() {
						limitBytes = vp.ResidentLayerBytes + 2*vp.SlotBytes + 1<<20 // PlanResidence then makes exactly this split
						planHot = 0
						promoteCeiling = vp.NumResident // the rule decided how many layers fit: the background promotion must not undo it
					}
				}
			}
		}
		rplan, planErr := gkvcache.PlanResidence(perLayerBytes, 1<<20, limitBytes, planHot)
		if planErr != nil {
			return nil, fmt.Errorf("weight residence: %w (model layer weights alone are %d MB)", planErr, totalPackedSize>>20)
		}
		residencePlan = rplan
		minResidentLayers = rplan.NumResident
		if gpuLimitMB > 0 && promoteCeiling == 0 && o.Arena == nil {
			// A standalone load's limit decides how many layers fit: the background promotion must not exceed it. With an
			// Arena the limit is only the floor, and the arena's owner promotes beyond it.
			promoteCeiling = rplan.NumResident
		}

		if totalPackedSize > 0 && rplan.NumResident > 0 {
			// Dynamic residency: plan weight chunks with an explicit
			// boundary cut at the floor (rplan.NumResident) -- see
			// stitchFloorAndBeyondChunks's doc comment (promote.go) for
			// why a plain unsplit PlanWeightChunks call is wrong here: it
			// let the floor's own chunk span every layer that fits under
			// the 3.5GB safety cap, not just the floor's own few layers,
			// so engineLoad.go allocated that whole chunk immediately even
			// though only the floor's bytes were used yet -- measured
			// directly, a 1-layer/108MB floor consumed 5.4GB of real VRAM
			// before this split existed. Every chunk the FLOOR touches
			// still gets allocated back-to-back, up front, in one pass
			// before copying any layer's bytes in (see
			// ensureAllChunksAllocatedLocked's doc comment for why
			// back-to-back allocation matters -- a separate, still-real
			// finding: the driver's own VRAM allocator scatters
			// same-model chunks allocated at different points in time).
			// The rest of the plan (now correctly starting AFTER the
			// floor, not partway through its own chunk) is stored on the
			// ModelRunner for promote.go's PromoteLayer/EvictLayer to
			// grow/shrink from.
			chunkOfLayer, offsetInChunk, logicalOffset, chunkSizes, chunkLogicalBase, floorChunks := stitchFloorAndBeyondChunks(perLayerBytes, rplan.NumResident, weightChunkSafetyBytesFor(g.Driver), beyondFloorChunkBytes(o.Arena != nil, weightChunkSafetyBytesFor(g.Driver)))

			chunkBufs := make([]backend.DevicePtr, len(chunkSizes))
			layerLogicalOffset = make([]uint64, cfg.BlockCount)
			var allocErr error
			for c := 0; c < floorChunks; c++ {
				buf, err := g.Driver.Alloc(chunkSizes[c])
				if err != nil {
					allocErr = err
					break
				}
				chunkBufs[c] = buf
				weightChunks.AppendChunk(chunkLogicalBase[c], buf)
			}
			if allocErr == nil {
				for i := 0; i < rplan.NumResident; i++ {
					sz := perLayerBytes[i]
					if sz <= 0 {
						continue
					}
					c := chunkOfLayer[i]
					pData, perr := packLayerData(extractor, i, layouts[i], quantization)
					if perr != nil || len(pData) == 0 {
						continue
					}
					dSub := chunkBufs[c].Offset(offsetInChunk[i], int64(len(pData)))
					_ = g.Driver.MemcpyH2D(dSub, pData)
					if mappedSource != nil && (i+1)%8 == 0 {
						_ = mappedSource.ReleasePageCache()
					}
					if i == 0 {
						residentLayers[0] = chunkBufs[0]
					} else {
						residentLayers[i] = dSub
					}
					layerLogicalOffset[i] = logicalOffset[i]
					numResident++
				}
			} else {
				fmt.Fprintf(os.Stderr, "⚠️ [Init] Failed to allocate %d MB resident layers in VRAM: %v\n", rplan.ResidentBytes>>20, allocErr)
			}
			for i := rplan.NumResident; i < int(cfg.BlockCount); i++ {
				if offloadStorage != core.OFFLOAD_DISK {
					pData, err := packLayerData(extractor, i, layouts[i], quantization)
					if err == nil && len(pData) > 0 {
						packedLayers[i] = pData
					}
				}
			}
			chunkOfLayerPlan = chunkOfLayer
			offsetInChunkPlan = offsetInChunk
			chunkSizesPlan = chunkSizes
			chunkLogicalBasePlan = chunkLogicalBase
			floorChunkCountPlan = floorChunks
		}

		if rplan.Streaming(int(cfg.BlockCount)) && rplan.PinnedRatio > 0 && cfg.RoutedExperts > 0 {
			return nil, fmt.Errorf("weight residence: pinned rows keep the leading rows of a dense FFN on the device, and this model routes its FFN through %d experts; load it without a pinned ratio", cfg.RoutedExperts)
		}
		if rplan.Streaming(int(cfg.BlockCount)) && rplan.PinnedRatio > 0 {
			// The planner bounded the pinned rows to what the VRAM limit leaves
			// (rplan.PinnedBytes). Sizing them from PinnedRatio alone ignored that
			// bound: a minimal-floor load that logged "216 MB pinned rows" really
			// allocated 4 GB (Bonsai) to 9 GB (Qwen), about 65% of every cold
			// layer's weights. So find what PinnedRatio would cost and scale the
			// effective ratio down to the planned budget.
			pinnedRatio := rplan.PinnedRatio
			{
				var want int64
				for l := rplan.NumResident; l < int(cfg.BlockCount); l++ {
					lay := layouts[l]
					inter := lay.IntermediateDim
					if inter <= 0 {
						inter = int(cfg.IntermediateDim)
					}
					hd := lay.HiddenDim
					if hd <= 0 {
						hd = int(cfg.EmbeddingDim)
					}
					gq := graphs.ToVMQuant(lay.WgateQuant, gprogram.QUANT_Q_4_K)
					uq := graphs.ToVMQuant(lay.WupQuant, gprogram.QUANT_Q_4_K)
					dq := graphs.ToVMQuant(lay.WdownQuant, gprogram.QUANT_Q_4_K)
					gRows := int(rplan.PinnedRatio*float32(inter)) / 8 * 8
					dRows := int(rplan.PinnedRatio*float32(hd)) / 8 * 8
					want += int64(gRows)*gkvcache.QuantRowBytes(hd, gq) + int64(gRows)*gkvcache.QuantRowBytes(hd, uq) + int64(dRows)*gkvcache.QuantRowBytes(inter, dq)
				}
				if want > 0 && rplan.PinnedBytes < want {
					pinnedRatio = rplan.PinnedRatio * float32(rplan.PinnedBytes) / float32(want)
				}
			}
			specs := make([]gkvcache.PinnedLayerSpec, 0, int(cfg.BlockCount)-rplan.NumResident)
			diskCold := offloadStorage == core.OFFLOAD_DISK
			for l := rplan.NumResident; l < int(cfg.BlockCount); l++ {
				blob := packedLayers[l]
				if !diskCold && len(blob) == 0 {
					continue
				}
				lay := layouts[l]
				gq := graphs.ToVMQuant(lay.WgateQuant, gprogram.QUANT_Q_4_K)
				uq := graphs.ToVMQuant(lay.WupQuant, gprogram.QUANT_Q_4_K)
				dq := graphs.ToVMQuant(lay.WdownQuant, gprogram.QUANT_Q_4_K)
				inter := lay.IntermediateDim
				if inter <= 0 {
					inter = int(cfg.IntermediateDim)
				}
				hd := lay.HiddenDim
				if hd <= 0 {
					hd = int(cfg.EmbeddingDim)
				}
				align8 := func(n int) int { return (n / 8) * 8 }
				gRows := align8(int(pinnedRatio * float32(inter)))
				uRows := gRows
				dRows := align8(int(pinnedRatio * float32(hd)))
				specs = append(specs, gkvcache.PinnedLayerSpec{
					Layer: l, Blob: blob,
					Pack: func(layer int) func() ([]byte, error) {
						if !diskCold {
							return nil
						}
						return func() ([]byte, error) {
							return packLayerData(extractor, layer, layouts[layer], quantization)
						}
					}(l),
					Gate: gkvcache.PinnedMatSpec{SrcOff: lay.WgateOffset, RowBytes: gkvcache.QuantRowBytes(hd, gq), Rows: gRows},
					Up:   gkvcache.PinnedMatSpec{SrcOff: lay.WupOffset, RowBytes: gkvcache.QuantRowBytes(hd, uq), Rows: uRows},
					Down: gkvcache.PinnedMatSpec{SrcOff: lay.WdownOffset, RowBytes: gkvcache.QuantRowBytes(inter, dq), Rows: dRows},
				})
			}
			hs, hsErr := gkvcache.NewPinnedRows(g.Driver, specs)
			if hsErr != nil {
				return nil, fmt.Errorf("weight residence: pinned-row store: %w", hsErr)
			}
			pinnedStore = hs
		}

		if rplan.Streaming(int(cfg.BlockCount)) {
			coldFile := ""
			persistKey := ""
			if offloadStorage == core.OFFLOAD_DISK {
				dir := os.TempDir()
				// %d-%d: PID plus a per-load counter. PID alone collides
				// the instant a single process loads more than one disk-
				// offloaded model (exactly coder's multi-model case): the
				// second load's os.Create on the same PID's filename fails
				// on Windows with "cannot be performed on a file with a
				// user-mapped section open", since the first model's cold
				// store still holds that file mapped for its whole life
				// (nothing closes it until that ModelRunner does).
				coldFile = filepath.Join(dir, fmt.Sprintf("gpuer-cold-%d-%d.bin", os.Getpid(), nextColdFileID()))
				if pf, pk := packedCache(o.PackedCacheDir, modelPath, quantization, rplan.NumResident); pf != "" {
					coldFile, persistKey = pf, pk
				}
			}
			var cs *gkvcache.ColdStore
			var csErr error
			if coldFile != "" {
				cs, csErr = gkvcache.NewColdStoreLazyPersistent(g.Driver, len(packedLayers), rplan.NumResident, coldFile, persistKey,
					func(layer int) int64 { return layouts[layer].TotalBytes },
					func(layer int) ([]byte, error) {
						return packLayerData(extractor, layer, layouts[layer], quantization)
					})
			} else {
				cs, csErr = gkvcache.NewColdStore(g.Driver, packedLayers, rplan.NumResident, coldFile)
			}
			if csErr != nil {
				return nil, fmt.Errorf("weight residence: cold store: %w", csErr)
			}
			if cs != nil {
				coldStore = cs
				for i := rplan.NumResident; i < len(packedLayers); i++ {
					packedLayers[i] = nil
				}
				if verbose && cs.FileBacked() {
					fmt.Fprintf(os.Stderr, "🌊 [Init] cold weights staged to scratch file (%s), mmap'd read-only\n", coldFile)
				}
			}
		}
		if verbose || rplan.Streaming(int(cfg.BlockCount)) {
			if rplan.Streaming(int(cfg.BlockCount)) {
				pinnedMsg := ""
				if rplan.PinnedBytes > 0 {
					pinnedMsg = fmt.Sprintf(" + %d MB pinned rows (ratio %.2f)", rplan.PinnedBytes>>20, rplan.PinnedRatio)
				}
				fmt.Fprintf(os.Stderr, "🌊 [Init] bounded VRAM: %d/%d layers resident (%d MB)%s; %d cold layers streamed (limit %d MB)\n",
					rplan.NumResident, cfg.BlockCount, rplan.ResidentBytes>>20, pinnedMsg,
					int(cfg.BlockCount)-rplan.NumResident, rplan.LimitBytes>>20)
			} else {
				fmt.Fprintf(os.Stderr, "📦 [Init] %d/%d layers resident in VRAM\n", numResident, cfg.BlockCount)
			}
		}
		allLayersResident = numResident == int(cfg.BlockCount)
		if numResident > 0 {
			touchStream, serr := g.Driver.CreateStream()
			if serr != nil {
				return nil, fmt.Errorf("model load: resident-layer touch stream: %w", serr)
			}
			touch := backend.NewRec(g.Engine, backend.DriverContext{Driver: g.Driver, Stream: touchStream})
			// The touch READS each layer and writes to a scratch slot; it must never write the layer itself. An
			// in-place "* 1.0" looks like a no-op and is one for every finite float, but a GPU multiply returns the
			// CANONICAL quiet NaN for a NaN input: sign and payload gone. Quantised weight bytes are arbitrary, so
			// roughly one aligned 4-byte window in 250 encodes a NaN, and an in-place touch of the first 32 floats
			// silently rewrote up to 4 bytes of the first weight block of every resident layer -- one wrong output
			// row per layer, for every architecture and quantisation.
			touchSink := touch.Buf(32 * 4)
			for _, rPtr := range residentLayers {
				if rPtr != nil {
					g.Driver.PrewarmMemory(rPtr)
					touch.Call("Scale", touch.Ext(rPtr), touchSink, 32, 1.0)
				}
			}
			serr = touch.RunOnce(nil) // one program touching every resident layer
			_ = g.Driver.DestroyStream(touchStream)
			if serr != nil {
				return nil, fmt.Errorf("model load: resident-layer touch: %w", serr)
			}
		}
	}

	embDim := int(cfg.EmbeddingDim)
	vocabSize := int(cfg.VocabularySize)
	dHidden, _ := g.Driver.Alloc(int64(embDim * 8))
	dLogits, _ := g.Driver.Alloc(int64(vocabSize * 4))

	var pleEmbedder *PerLayerEmbedder
	if _, okPLE := extractor.GetTensorInfo("per_layer_token_embd.weight"); okPLE {
		plDim := int(cfg.EmbeddingLengthPerLayerInput)
		if plDim <= 0 {
			plDim = 256
		}
		ple, errPLE := NewPerLayerEmbedder(g, extractor, int(cfg.BlockCount), embDim, plDim, cfg.RMSNormEPS)
		if errPLE == nil && ple != nil {
			pleEmbedder = ple
			pleDim = plDim
		}
	}

	if tokenEmbdPtr == nil {
		var embdBytes []byte
		if len(tokenEmbdInfo.Data) > 0 {
			embdBytes = tokenEmbdInfo.Data
		}
		if len(embdBytes) > 0 {
			dPtr, errAlloc := g.Driver.Alloc(int64(len(embdBytes)))
			if errAlloc == nil {
				_ = g.Driver.MemcpyH2D(dPtr, embdBytes)
				tokenEmbdPtr = dPtr
			}
		}
	}

	vmRunner := gengine.NewVMRunner(g.Driver, g.Engine)
	if residencePlan.Streaming(int(cfg.BlockCount)) {
		vmRunner.SetGraphCacheLimit(int(cfg.BlockCount)*2 + 16)
	}
	kvQuantMode, kvQuantNote := resolveKVQuantMode(kvQuant, g.Engine)
	if kvQuantNote != "" {
		fmt.Fprintln(os.Stderr, "[KV] "+kvQuantNote)
	}
	hadamard, herr := loadHadamardRuntime(reader, g.Driver, int(cfg.EmbeddingDim))
	if herr == nil && hadamard != nil {
		if a := strings.ToLower(cfg.Architecture); !strings.Contains(a, "qwen35") && !strings.Contains(a, "qwen3.5") && !strings.Contains(a, "qwen3_5") {
			hadamard.close(g.Driver)
			herr = fmt.Errorf("hadamard: Hadamard-folded checkpoints are only wired for the qwen35 graph (architecture %q)", cfg.Architecture)
		}
	}
	if herr == nil && expertFold != nil {
		hadamard, herr = newHadamardRuntime(expertFold, g.Driver)
	}
	if herr != nil {
		if reader != nil {
			reader.Close()
		}
		return nil, herr
	}
	var experts *expertStore
	if cfg.RoutedExperts > 0 {
		if ks, okKS := g.Engine.(backend.KernelSupport); okKS && !ks.HasKernel(backend.KERNEL_MOE_ROUTE) {
			if reader != nil {
				reader.Close()
			}
			return nil, fmt.Errorf("architecture %q routes tokens through mixture-of-experts layers, which this platform (%s) has no kernels for -- supported: rocm, cpu", cfg.Architecture, g.Driver.Name())
		}
		var eerr error
		for li, lay := range layouts {
			if lay.IsMoE && lay.RouterQuant != backend.QUANT_FP_32 {
				if reader != nil {
					reader.Close()
				}
				return nil, fmt.Errorf("layer %d: the MoE router weight must be F32 (got quant %v); quantised routers are not supported", li, lay.RouterQuant)
			}
		}
		experts, eerr = newExpertStore(g.Driver, extractor, cfg, verbose, func() {
			if mappedSource != nil {
				_ = mappedSource.ReleasePageCache()
			}
		})
		if eerr != nil {
			if reader != nil {
				reader.Close()
			}
			return nil, eerr
		}
		experts.autoCache(verbose, gpuLimitMB)
	}
	var qwen4Tables []*qwen4PLETable
	if cfg.Qwen4 != nil {
		for _, l := range cfg.Qwen4.PLELayers {
			t, terr := newQwen4PLETable(extractor, cfg, l)
			if terr != nil {
				if reader != nil {
					reader.Close()
				}
				return nil, terr
			}
			qwen4Tables = append(qwen4Tables, t)
		}
	}
	mr := &ModelRunner{
		Gpuer:              g,
		experts:            experts,
		qwen4PLE:           qwen4Tables,
		hadamard:           hadamard,
		Reader:             reader,
		Extractor:          extractor,
		weightSource:       sourceCloser,
		Tokenizer:          tok,
		diffusion:          diffusion,
		tokenEmbd:          tokenEmbdF32,
		tokenEmbdPtr:       tokenEmbdPtr,
		tokenEmbdHost:      tokenEmbdHost,
		tokenEmbdQuantType: tokenEmbdQuantType,
		lmHeadPtr:          lmHeadPtr,
		lmHeadQuantized:    lmHeadQuantized,
		lmHeadQuantType:    lmHeadQuantType,
		finalNormPtr:       finalNormPtr,
		pleEmbedder:        pleEmbedder,
		quantization:       quantization,
		kvQuantMode:        kvQuantMode,
		pleDim:             pleDim,
		layouts:            layouts,
		loraRank:           o.LoRARank,
		loraMaxOut:         loraMaxOut,
		loraPool:           loraPool,
		residentLayers:     residentLayers,
		layerLogicalOffset: layerLogicalOffset,
		weightChunks:       weightChunks,
		vmRunner:           vmRunner,

		packedLayers:      packedLayers,
		residencePlan:     residencePlan,
		minResidentLayers: minResidentLayers,
		promoteCeiling:    promoteCeiling,
		chunkOfLayer:      chunkOfLayerPlan,
		offsetInChunk:     offsetInChunkPlan,
		chunkSizes:        chunkSizesPlan,
		chunkLogicalBase:  chunkLogicalBasePlan,
		arena:             o.Arena,
		floorChunkCount:   floorChunkCountPlan,
		closeCtx:          closeCtx,
		closeCancel:       closeCancel,
		coldStore:         coldStore,
		pinnedStore:       pinnedStore,
		dHidden:           dHidden,
		dLogits:           dLogits,
		Platform:          platform,
		EmbeddingScale:    defaultEmbScale,
		Verbose:           verbose,

		RequestedContextLength: o.ContextLength,
		KVBudgetBytes: func() int64 {
			if o.KVOffloadDisk {
				return FlashKVBudget(g.Driver, os.TempDir())
			}
			return resolveKVBudgetBytes(o.KVBudgetBytes, gpuLimitMB)
		}(),
		KVOffloadDisk: o.KVOffloadDisk,
		kvCacheSeqs:   o.KVCacheSeqs,
		prefixKV:      prefixCache{parked: o.ParkedKV},
	}
	mr.initPools()
	mr.initChunkStore(modelPath, o)

	if allLayersResident && coldStore == nil && pinnedStore == nil && mappedSource != nil {
		_ = mappedSource.ReleasePageCache()
	}

	if g != nil && g.Driver != nil {
		if err := g.Driver.SynchronizeDevice(); err != nil {
			closeCancel()
			return nil, fmt.Errorf("model load: GPU work failed: %w", err)
		}
	}

	// Kick off automatic background promotion for a standalone load (no
	// Arena to conflict with) that isn't already fully resident, so it
	// gets progressively faster on its own -- without the caller needing
	// coder's kind of explicit orchestration -- as it streams the rest of
	// itself in via disk offload. Must be the last thing before the
	// success return: everything above this point can still fail and
	// return an error instead of mr, and a goroutine started against a
	// ModelRunner the caller never receives would leak (no Close() call
	// could ever reach it).
	if o.Arena == nil && mr.residencePlan.NumResident < int(cfg.BlockCount) {
		go mr.Promote(mr.closeCtx)
	}
	loaded = true
	return mr, nil
}

// detectWeightQuant reports the quantization a checkpoint's own layer weights
// are stored in ("none" when they are not one of the block formats known
// here), by probing real layer weights through getInfo.
//
// It probes several tensors across the first layers rather than just
// blk.0.attn_q.weight: hybrid architectures (qwen35's Gated-DeltaNet layers)
// have no attn_q in their first block, so that single probe missed them, and a
// natively quantized checkpoint (Ternary Bonsai's PQ2_0) was then treated as
// unquantized and offered for re-quantization.
func detectWeightQuant(getInfo func(name string) (formats.TensorInfo, bool)) string {
	byType := map[uint32]string{2: "q4_0", 8: "q8_0", 12: "q4_k", 14: "q6_k", 142: "pq2_0"}
	for layer := 0; layer < 8; layer++ {
		for _, suffix := range []string{
			"attn_q.weight", "attn_qkv.weight", "attn_k.weight", "attn_output.weight",
			"ffn_up.weight", "ffn_gate.weight", "ffn_down.weight",
		} {
			info, ok := getInfo(fmt.Sprintf("blk.%d.%s", layer, suffix))
			if !ok {
				continue
			}
			if q, known := byType[uint32(info.Type)]; known {
				return q
			}
		}
	}
	return "none"
}

// tiedHeadSharesEmbedding reports that the output head of a model without an output.weight tensor can read the token embedding buffer as it is: the tensor is stored in a
// quantization whose head kernel type is the one of the embedding lookup (Q4_0, Q8_0, Q4_K of the exact size, Q6_K, PQ2_0, F16, BF16). Anything else keeps its own upload
// (F32, Q4_1, a head that is converted on load).
func tiedHeadSharesEmbedding(info formats.TensorInfo, cfg formats.ModelConfig) bool {
	switch info.Type {
	case 2, 8, 14, 142, 1, 30:
		return len(info.Data) > 0
	case 12:
		return len(info.Data) == int(cfg.VocabularySize)*((int(cfg.EmbeddingDim)+255)/256)*144
	}
	return false
}

// qwen4ExpCloser closes the ternary Qwen4 view and then the file it was opened on.
type qwen4ExpCloser struct {
	view *gguf.Qwen4Exp
	file *gguf.Reader
}

// Close implements io.Closer.
func (c qwen4ExpCloser) Close() error {
	return errors.Join(c.view.Close(), c.file.Close())
}
