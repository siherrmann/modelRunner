package gguf

import (
	"encoding/binary"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/siherrmann/modelrunner/core/formats"
)

// GGUFExtractor implements formats.LayerWeightExtractor on GGUF files.
type GGUFExtractor struct {
	reader *Reader
	config formats.ModelConfig
}

// TODO: add comment
func NewGGUFExtractor(reader *Reader) *GGUFExtractor {
	arch, hasArch := reader.GetMetadataString("general.architecture")
	if !hasArch {
		arch = "llama"
	}
	prefix := arch // the key prefix of the stated values (arch itself may be normalized below)

	ctxLen, ok := reader.GetMetadataUint32(arch + ".context_length")
	if !ok {
		ctxLen, _ = reader.GetMetadataUint32("general.context_length")
	}

	embDim, _ := reader.GetMetadataUint32(arch + ".embedding_length")
	blockCount, _ := reader.GetMetadataUint32(arch + ".block_count")

	totalBlockCount := blockCount
	mtpPredictLayers, _ := reader.GetMetadataUint32(arch + ".nextn_predict_layers")
	var draftLayers uint32
	switch {
	case mtpPredictLayers >= blockCount:
		mtpPredictLayers = 0
	case arch == formats.ArchNemoChonk: // its draft head runs, see formats.ModelConfig.DraftLayers
		draftLayers = mtpPredictLayers
	default:
		blockCount -= mtpPredictLayers
	}
	headCount, _ := reader.GetMetadataUint32(arch + ".attention.head_count")

	kvHeadCount, ok := reader.GetMetadataUint32(arch + ".attention.head_count_kv")
	if !ok {
		kvHeadCount = headCount
	}

	headDim, ok := reader.GetMetadataUint32(arch + ".attention.head_dim")
	if !ok {
		headDim, ok = reader.GetMetadataUint32(arch + ".attention.key_length")
		if !ok {
			headDim, ok = reader.GetMetadataUint32(arch + ".attention.value_length")
		}
	}
	if !ok && headCount > 0 {
		if qTensor, exists := reader.Tensors()["blk.0.attn_q.weight"]; exists && len(qTensor.Dims) >= 2 {
			headDim = uint32(qTensor.Dims[1] / uint64(headCount))
		} else {
			headDim = embDim / headCount
		}
	}

	rmsNormEps, ok := reader.GetMetadataFloat32(arch + ".attention.layer_norm_rms_epsilon")
	if !ok {
		rmsNormEps, ok = reader.GetMetadataFloat32(arch + ".attention.layer_norm_epsilon")
	}
	if !ok {
		rmsNormEps = 1e-5
	}

	ropeTheta, ok := reader.GetMetadataFloat32(arch + ".attention.rope.freq_base")
	if !ok {
		ropeTheta, ok = reader.GetMetadataFloat32(arch + ".rope.freq_base")
	}
	if !ok {
		ropeTheta = 10000.0
	}

	scalingFactor, ok := reader.GetMetadataFloat32(arch + ".attention.rope.scaling.factor")
	if !ok {
		scalingFactor = 1.0
	}

	ropeDimCount, _ := reader.GetMetadataUint32(arch + ".rope.dimension_count")

	slidingWindow, ok := reader.GetMetadataUint32(arch + ".attention.sliding_window")
	if !ok {
		slidingWindow, _ = reader.GetMetadataUint32("attention.sliding_window")
	}

	vocabSize, ok := reader.GetMetadataUint32(arch + ".vocab_size")
	if !ok {
		vocabSize, ok = reader.GetMetadataUint32("general.vocab_size")
	}
	if !ok {
		if tokensVal, exists := reader.metadata["tokenizer.ggml.tokens"]; exists {
			if tokensArr, isArr := tokensVal.Value.([]any); isArr {
				vocabSize = uint32(len(tokensArr))
			}
		}
	}

	interDim, ok := reader.GetMetadataUint32(arch + ".feed_forward_length")
	if !ok {
		if embDim > 0 {
			interDim = (embDim * 8) / 3
		} else {
			interDim = 0
		}
	}

	var layerInterDims []uint32
	if ffVal, exists := reader.metadata[arch+".feed_forward_length"]; exists {
		if arr, isArr := ffVal.Value.([]any); isArr {
			for _, item := range arr {
				if val, ok := item.(int32); ok {
					layerInterDims = append(layerInterDims, uint32(val))
				} else if val, ok := item.(uint32); ok {
					layerInterDims = append(layerInterDims, val)
				} else if val, ok := item.(int64); ok {
					layerInterDims = append(layerInterDims, uint32(val))
				} else if val, ok := item.(uint64); ok {
					layerInterDims = append(layerInterDims, uint32(val))
				}
			}
		} else if arr, isArr := ffVal.Value.([]int32); isArr {
			for _, val := range arr {
				layerInterDims = append(layerInterDims, uint32(val))
			}
		} else if arr, isArr := ffVal.Value.([]uint32); isArr {
			layerInterDims = append(layerInterDims, arr...)
		}
	}

	if len(layerInterDims) == 0 {
		layerInterDims = make([]uint32, blockCount)
		for idx := range layerInterDims {
			layerInterDims[idx] = interDim
		}
	} else {
		// A per-layer width (Gemma 4 E2B: 6144, then 12288) is no single value;
		// the model's width is its widest layer, which the activation buffers
		// are sized for.
		interDim = slices.Max(layerInterDims)
	}
	pleDim, okPLE := reader.GetMetadataUint32(arch + ".embedding_length_per_layer_input")
	if !okPLE {
		pleDim, _ = reader.GetMetadataUint32("embedding_length_per_layer_input")
	}

	isGemma4 := strings.Contains(strings.ToLower(arch), "gemma4") || pleDim > 0
	if isGemma4 && (!hasArch || strings.Contains(strings.ToLower(arch), "gemma")) {
		arch = "gemma4"
	}

	layerHeadCounts := make([]uint32, blockCount)
	layerKVHeadCounts := make([]uint32, blockCount)
	for i := uint32(0); i < blockCount; i++ {
		curHeadDim := headDim
		qnName := fmt.Sprintf("blk.%d.attn_q_norm.weight", i)
		if qnTensor, exists := reader.Tensors()[qnName]; exists && len(qnTensor.Dims) > 0 {
			curHeadDim = uint32(qnTensor.Dims[0])
		}

		layerHeadCounts[i] = headCount
		layerKVHeadCounts[i] = kvHeadCount

		qName := fmt.Sprintf("blk.%d.attn_q.weight", i)
		if qTensor, exists := reader.Tensors()[qName]; exists && len(qTensor.Dims) >= 2 && curHeadDim > 0 {
			layerHeadCounts[i] = uint32(qTensor.Dims[1] / uint64(curHeadDim))
		}

		kName := fmt.Sprintf("blk.%d.attn_k.weight", i)
		if kTensor, exists := reader.Tensors()[kName]; exists && len(kTensor.Dims) >= 2 && curHeadDim > 0 {
			layerKVHeadCounts[i] = uint32(kTensor.Dims[1] / uint64(curHeadDim))
		}
	}

	sharedKV, okSharedKV := reader.GetMetadataUint32(arch + ".attention.shared_kv_layers")
	if !okSharedKV {
		sharedKV, _ = reader.GetMetadataUint32("attention.shared_kv_layers")
	}

	finalLogitSoftcapping, okSoftcap := reader.GetMetadataFloat32(arch + ".final_logit_softcapping")
	if !okSoftcap {
		finalLogitSoftcapping, _ = reader.GetMetadataFloat32("final_logit_softcapping")
	}

	attnSoftcapping, okAttnSoftcap := reader.GetMetadataFloat32(arch + ".attention.attn_logit_softcapping")
	if !okAttnSoftcap {
		attnSoftcapping, okAttnSoftcap = reader.GetMetadataFloat32(arch + ".attn_logit_softcapping") // llama.cpp's key (Gemma 2)
	}
	if !okAttnSoftcap {
		attnSoftcapping, _ = reader.GetMetadataFloat32("attention.attn_logit_softcapping")
	}

	embScale := float32(1.0)
	if !isGemma4 && strings.Contains(strings.ToLower(arch), "gemma") && embDim > 0 {
		embScale = float32(math.Sqrt(float64(embDim)))
	}
	if explicitScale, okScale := reader.GetMetadataFloat32(arch + ".embedding_scale"); okScale && explicitScale > 0 {
		embScale = explicitScale
	}

	layerOutputScales := make([]float32, blockCount)
	for i := 0; i < int(blockCount); i++ {
		layerOutputScales[i] = 1.0
		scaleName := fmt.Sprintf("blk.%d.layer_output_scale.weight", i)
		if scaleTensor, exists := reader.Tensors()[scaleName]; exists && len(scaleTensor.Data) >= 2 {
			if scaleTensor.Type == 30 || scaleTensor.Type == 16 || scaleTensor.Type == 1 {
				u16 := binary.LittleEndian.Uint16(scaleTensor.Data[:2])
				layerOutputScales[i] = formats.DecodeFloat16OrBF16(u16, scaleTensor.Type)
			} else if len(scaleTensor.Data) >= 4 {
				layerOutputScales[i] = math.Float32frombits(binary.LittleEndian.Uint32(scaleTensor.Data[:4]))
			}
			if layerOutputScales[i] <= 0 || layerOutputScales[i] > 10.0 {
				layerOutputScales[i] = 1.0
			}
		}
	}

	layerHeadDims := make([]uint32, blockCount)
	layerRotaryDims := make([]uint32, blockCount)
	layerRoPEThetas := make([]float32, blockCount)
	layerIsSWA := make([]bool, blockCount)
	// Gemma 4 states which layers attend globally; the period differs by size
	// (every 5th layer on E2B, every 6th on E4B), so it is never assumed.
	swaPattern, _ := reader.GetMetadataBoolSlice(prefix + ".attention.sliding_window_pattern")

	for i := uint32(0); i < blockCount; i++ {
		curHeadDim := headDim
		qnName := fmt.Sprintf("blk.%d.attn_q_norm.weight", i)
		if qnTensor, exists := reader.Tensors()[qnName]; exists && len(qnTensor.Dims) > 0 {
			curHeadDim = uint32(qnTensor.Dims[0])
		}
		layerHeadDims[i] = curHeadDim

		if isGemma4 {
			if int(i) < len(swaPattern) && swaPattern[i] {
				layerIsSWA[i] = true
				layerRoPEThetas[i] = 10000.0
				layerRotaryDims[i] = 256
				layerHeadDims[i] = 256
			} else {
				layerIsSWA[i] = false
				layerRoPEThetas[i] = float32(math.Pow(1000000.0, 128.0/512.0))
				layerRotaryDims[i] = 128
				layerHeadDims[i] = 512
			}
		} else {
			layerIsSWA[i] = (slidingWindow > 0)
			layerRoPEThetas[i] = ropeTheta
			if ropeDimCount > 0 && ropeDimCount < curHeadDim {
				layerRotaryDims[i] = ropeDimCount
			} else {
				layerRotaryDims[i] = curHeadDim
			}
		}
	}

	ssmStateSize, hasSSM := reader.GetMetadataUint32(arch + ".ssm.state_size")
	var layerIsLinearAttn []bool
	var ssmConvKernel, ssmGroupCount, ssmInnerSize, ssmTimeStepRank uint32
	if hasSSM {
		ssmConvKernel, _ = reader.GetMetadataUint32(arch + ".ssm.conv_kernel")
		ssmGroupCount, _ = reader.GetMetadataUint32(arch + ".ssm.group_count")
		ssmInnerSize, _ = reader.GetMetadataUint32(arch + ".ssm.inner_size")
		ssmTimeStepRank, _ = reader.GetMetadataUint32(arch + ".ssm.time_step_rank")

		layerIsLinearAttn = make([]bool, blockCount)
		for i := uint32(0); i < blockCount; i++ {
			convName := fmt.Sprintf("blk.%d.ssm_conv1d.weight", i)
			_, layerIsLinearAttn[i] = reader.Tensors()[convName]
		}
	}

	// Routed mixture of experts and per-layer attention traits (see formats.ModelConfig.RoutedExperts).
	routedExperts, _ := reader.GetMetadataUint32(arch + ".expert_count")
	var routedUsed, routedFF, sharedFF, leadingDense uint32
	var routerSigmoid, routerRenorm bool
	routerScale := float32(1)
	var layerIsMoE, layerNoRoPE []bool
	if routedExperts > 0 {
		routedUsed, _ = reader.GetMetadataUint32(arch + ".expert_used_count")
		routedFF, _ = reader.GetMetadataUint32(arch + ".expert_feed_forward_length")
		sharedFF, _ = reader.GetMetadataUint32(arch + ".expert_shared_feed_forward_length")
		leadingDense, _ = reader.GetMetadataUint32(arch + ".leading_dense_block_count")
		if g, okG := reader.GetMetadataUint32(arch + ".expert_gating_func"); okG {
			routerSigmoid = g == 2
		}
		routerRenorm, _ = reader.GetMetadataBool(arch + ".expert_weights_norm")
		if sc, okS := reader.GetMetadataFloat32(arch + ".expert_weights_scale"); okS && sc > 0 {
			routerScale = sc
		}
		layerIsMoE = make([]bool, blockCount)
		for i := uint32(0); i < blockCount; i++ {
			_, hasRouter := reader.Tensors()[fmt.Sprintf("blk.%d.ffn_gate_inp.weight", i)]
			layerIsMoE[i] = hasRouter && i >= leadingDense
		}
		// per-layer FFN width: the shared expert (or dense FFN) width the layer blob carries
		for i := range layerInterDims {
			if i < len(layerIsMoE) && layerIsMoE[i] {
				layerInterDims[i] = sharedFF
			}
		}
	}
	hasSinks := false
	if blockCount > 0 {
		_, hasSinks = reader.Tensors()["blk.0.attn_sinks.weight"]
	}
	// <arch>.attention.rope_pattern (bool per block): false = no positional encoding on that layer.
	if rp, okRP := reader.GetMetadataBoolSlice(arch + ".attention.rope_pattern"); okRP && uint32(len(rp)) == blockCount {
		layerNoRoPE = make([]bool, blockCount)
		for i := range rp {
			layerNoRoPE[i] = !rp[i]
		}
	}
	// <arch>.attention.sliding_window_pattern (bool per block): true = sliding-window layer. Applied only next to routed experts / a
	// rope pattern (Recursive Flint); other architectures keep their existing per-layer window rule.
	if sp, okSP := reader.GetMetadataBoolSlice(arch + ".attention.sliding_window_pattern"); okSP && uint32(len(sp)) == blockCount && !isGemma4 && (routedExperts > 0 || layerNoRoPE != nil) {
		copy(layerIsSWA, sp)
	}

	var inkling *formats.InklingConfig
	if strings.HasPrefix(strings.ToLower(arch), "inkling2") {
		inkling = readInklingConfig(reader, arch)
		if headCount == 0 && blockCount > 0 {
			headCount, kvHeadCount = layerHeadCounts[0], layerKVHeadCounts[0]
		}
		if inkling.VocabUnpadded > 0 {
			vocabSize = uint32(inkling.VocabUnpadded)
		}
		routerSigmoid, routerRenorm = true, true
		for i := range layerInterDims {
			layerInterDims[i] = routedFF
		}
		interDim = routedFF
	}

	actType := "swiglu"
	if strings.Contains(strings.ToLower(arch), "gemma") {
		actType = "geglu"
	}

	sharedKVStart := uint32(0)
	if sharedKV > 0 {
		sharedKVStart = blockCount - sharedKV
	}

	keyLength, _ := reader.GetMetadataUint32(prefix + ".attention.key_length")
	keyLengthSWA, _ := reader.GetMetadataUint32(prefix + ".attention.key_length_swa")
	ropeDimSWA, _ := reader.GetMetadataUint32(prefix + ".rope.dimension_count_swa")
	ropeThetaSWA, _ := reader.GetMetadataFloat32(prefix + ".rope.freq_base_swa")
	ropePattern, _ := reader.GetMetadataBoolSlice(prefix + ".attention.rope_pattern")
	fullAttnInterval, _ := reader.GetMetadataUint32(prefix + ".full_attention_interval")
	leadingDenseBlocks, _ := reader.GetMetadataUint32(prefix + ".leading_dense_block_count")

	cfg := formats.ModelConfig{
		KeyLength:                    keyLength,
		KeyLengthSWA:                 keyLengthSWA,
		RopeDimensionCount:           ropeDimCount,
		RopeDimensionCountSWA:        ropeDimSWA,
		RopeThetaSWA:                 ropeThetaSWA,
		SlidingWindowPattern:         swaPattern,
		RopePattern:                  ropePattern,
		FullAttentionInterval:        fullAttnInterval,
		LeadingDenseBlocks:           leadingDenseBlocks,
		Architecture:                 arch,
		ContextLength:                ctxLen,
		EmbeddingDim:                 embDim,
		BlockCount:                   blockCount,
		MTPPredictLayers:             mtpPredictLayers,
		TotalBlockCount:              totalBlockCount,
		DraftLayers:                  draftLayers,
		HeadCount:                    headCount,
		HeadDim:                      headDim,
		KVHeadCount:                  kvHeadCount,
		IntermediateDim:              interDim,
		LayerIntermediateDims:        layerInterDims,
		LayerHeadCounts:              layerHeadCounts,
		LayerKVHeadCounts:            layerKVHeadCounts,
		LayerHeadDims:                layerHeadDims,
		LayerRotaryDims:              layerRotaryDims,
		LayerRoPEThetas:              layerRoPEThetas,
		LayerIsSWA:                   layerIsSWA,
		PartialRotaryFactor:          scalingFactor,
		ActivationType:               actType,
		RMSNormEPS:                   rmsNormEps,
		RopeTheta:                    ropeTheta,
		ScalingFactor:                scalingFactor,
		FinalLogitSoftcapping:        finalLogitSoftcapping,
		AttnSoftcapping:              attnSoftcapping,
		EmbeddingScale:               embScale,
		LayerOutputScales:            layerOutputScales,
		VocabularySize:               vocabSize,
		SlidingWindow:                slidingWindow,
		EmbeddingLengthPerLayerInput: pleDim,
		SharedKVLayers:               sharedKV,
		SharedKVLayerIndex:           sharedKVStart,
		LayerIsLinearAttn:            layerIsLinearAttn,
		SSMConvKernel:                ssmConvKernel,
		SSMGroupCount:                ssmGroupCount,
		SSMInnerSize:                 ssmInnerSize,
		SSMStateSize:                 ssmStateSize,
		SSMTimeStepRank:              ssmTimeStepRank,
		RoutedExperts:                routedExperts,
		RoutedExpertsUsed:            routedUsed,
		RoutedExpertFF:               routedFF,
		SharedExpertFF:               sharedFF,
		RouterSigmoid:                routerSigmoid,
		RouterRenorm:                 routerRenorm,
		RouterScale:                  routerScale,
		LayerIsMoE:                   layerIsMoE,
		LayerNoRoPE:                  layerNoRoPE,
		HasAttnSinks:                 hasSinks,
		Inkling:                      inkling,
	}
	if arch == formats.ArchNemoChonk {
		applyNemoChonk(reader, &cfg)
	}

	return &GGUFExtractor{
		reader: reader,
		config: cfg,
	}
}

// TODO: add comment
func (e *GGUFExtractor) Reader() *Reader {
	return e.reader
}

// TODO: add comment
func (e *GGUFExtractor) GetModelConfig() formats.ModelConfig {
	return e.config
}

// TODO: add comment
func (e *GGUFExtractor) ExtractLayerWeights(layerIdx int) (map[string][]byte, error) {
	maxBlock := e.config.BlockCount
	if e.config.TotalBlockCount > maxBlock {
		maxBlock = e.config.TotalBlockCount
	}
	if layerIdx < 0 || (maxBlock > 0 && uint32(layerIdx) >= maxBlock) {
		return nil, fmt.Errorf("requested layer index %d out of bounds (blocks present: %d)", layerIdx, maxBlock)
	}

	weights := make(map[string][]byte)
	for _, t := range e.reader.tensorList {
		idx, ok := parseLayerIndex(t.Name)
		if ok && idx == layerIdx {
			weights[t.Name] = t.Data
		}
	}
	return weights, nil
}

// TODO: add comment
func (e *GGUFExtractor) GetNonLayerWeights() (map[string][]byte, error) {
	weights := make(map[string][]byte)
	for _, t := range e.reader.tensorList {
		_, ok := parseLayerIndex(t.Name)
		if !ok {
			weights[t.Name] = t.Data
		}
	}
	return weights, nil
}

// TODO: add comment
func parseLayerIndex(name string) (int, bool) {
	parts := strings.Split(name, ".")
	for i := 0; i < len(parts)-1; i++ {
		p := parts[i]
		if p == "blk" || p == "layers" || p == "layer" || p == "h" {
			idx, err := strconv.Atoi(parts[i+1])
			if err == nil {
				return idx, true
			}
		}
	}
	return -1, false
}

// TODO: add comment
func (e *GGUFExtractor) GetTensorInfo(name string) (formats.TensorInfo, bool) {
	t, ok := e.reader.Tensors()[name]
	if !ok {
		return formats.TensorInfo{}, false
	}
	return formats.TensorInfo{
		Name:        t.Name,
		Dims:        t.Dims,
		Type:        t.Type,
		Offset:      t.Offset,
		Data:        t.Data,
		SizeInBytes: t.SizeInBytes,
	}, true
}

// readInklingConfig reads the Inkling 2 keys of the llama.cpp GGUF (convert_hf_to_gguf.py, conversion/inkling2.py).
func readInklingConfig(reader *Reader, arch string) *formats.InklingConfig {
	u := func(key string) int {
		v, _ := reader.GetMetadataUint32(arch + "." + key)
		return int(v)
	}
	f := func(key string) float32 {
		v, _ := reader.GetMetadataFloat32(arch + "." + key)
		return v
	}
	c := &formats.InklingConfig{
		BlockSize: u("attn_res.block_size"), ConvKernel: u("shortconv.l_cache"),
		RelLength: u("attention.relative_length"), RelExtent: u("attention.relative_extent"),
		QKClip: f("attention.qk_clip"), RelClip: f("attention.relative_clip"),
		LogFloor: float32(u("attention.log_scale_floor")), LogAlpha: f("attention.log_scale_alpha"),
		SituBeta: f("activation.situ_beta"), SituLinBeta: f("activation.situ_linear_beta"),
		VocabPadded: u("vocab_size"), VocabUnpadded: u("vocab_size_unpadded"),
	}
	if c.LogFloor == 0 { // llama.cpp writes it as an integer; accept a float too
		c.LogFloor = f("attention.log_scale_floor")
	}
	if _, ok := reader.GetMetadataUint32(arch + ".loop.count"); ok {
		c.Loop = true
		c.LoopStart, c.LoopEnd, c.LoopPass, c.GateRank = u("loop.start"), u("loop.end"), u("loop.count"), u("loop.gate_rank")
	}
	return c
}
