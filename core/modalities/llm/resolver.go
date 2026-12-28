package llm

import (
	"fmt"
	"strings"

	"github.com/siherrmann/gpuer/backend"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// TODO: add comment
func isSafetensorsExtractor(extractor formats.LayerWeightExtractor) bool {
	_, ok := extractor.(*safetensors.SafetensorsExtractor)
	return ok
}

// TODO: add comment
func ggufArchUsesNeoXRope(arch string) bool {
	arch = strings.ToLower(arch)
	if strings.HasPrefix(arch, "flint") {
		return true
	}
	if strings.Contains(arch, "qwen35") || strings.Contains(arch, "qwen3.5") || strings.Contains(arch, "qwen3next") {
		return false
	}
	return strings.HasPrefix(arch, "qwen2") || strings.HasPrefix(arch, "qwen3")
}

func computeLayerLayout(extractor formats.LayerWeightExtractor, blockIdx int, cfg formats.ModelConfig, quant weightQuant) (gkvcache.TransformerWeightsLayout, error) {
	if cfg.Inkling != nil {
		return computeInklingLayerLayout(extractor, blockIdx, cfg, quant)
	}
	if cfg.Qwen4 != nil {
		return computeQwen4LayerLayout(extractor, blockIdx, cfg, quant)
	}
	if cfg.NemoChonk != nil {
		return computeNemoChonkLayout(extractor, blockIdx, cfg, quant)
	}
	weights, err := extractor.ExtractLayerWeights(blockIdx)
	if err != nil {
		return gkvcache.TransformerWeightsLayout{}, err
	}

	headDim := int(cfg.HeadDim)
	candidatesQNorm := []string{
		fmt.Sprintf("blk.%d.attn_q_norm.weight", blockIdx),
		fmt.Sprintf("model.language_model.layers.%d.self_attn.q_norm.weight", blockIdx),
		fmt.Sprintf("model.layers.%d.self_attn.q_norm.weight", blockIdx),
		fmt.Sprintf("layers.%d.self_attn.q_norm.weight", blockIdx),
	}
	for _, c := range candidatesQNorm {
		if qnInfo, ok := extractor.GetTensorInfo(c); ok && len(qnInfo.Dims) > 0 {
			headDim = intconv.To[int](qnInfo.Dims[0])
			break
		}
	}
	if cfg.GlobalHeadDim > 0 && blockIdx < len(cfg.LayerIsSWA) && !cfg.LayerIsSWA[blockIdx] {
		headDim = int(cfg.GlobalHeadDim)
	}

	numHeads := int(cfg.HeadCount)
	for _, name := range []string{fmt.Sprintf("blk.%d.attn_q.weight", blockIdx), fmt.Sprintf("layers.%d.self_attn.q_proj.weight", blockIdx)} {
		if tInfo, ok := extractor.GetTensorInfo(name); ok && len(tInfo.Dims) >= 2 {
			qDim := intconv.To[int](tInfo.Dims[1])
			if headDim > 0 && qDim%headDim == 0 {
				numHeads = qDim / headDim
				break
			}
		}
	}
	if numHeads == int(cfg.HeadCount) && len(cfg.LayerHeadCounts) > blockIdx && cfg.LayerHeadCounts[blockIdx] > 0 {
		numHeads = int(cfg.LayerHeadCounts[blockIdx])
	}

	numKVHeads := int(cfg.KVHeadCount)
	for _, name := range []string{fmt.Sprintf("blk.%d.attn_k.weight", blockIdx), fmt.Sprintf("layers.%d.self_attn.k_proj.weight", blockIdx)} {
		if tInfo, ok := extractor.GetTensorInfo(name); ok && len(tInfo.Dims) >= 2 {
			kDim := intconv.To[int](tInfo.Dims[1])
			if headDim > 0 && kDim%headDim == 0 {
				numKVHeads = kDim / headDim
				break
			}
		}
	}
	if numKVHeads == int(cfg.KVHeadCount) && len(cfg.LayerKVHeadCounts) > blockIdx && cfg.LayerKVHeadCounts[blockIdx] > 0 {
		numKVHeads = int(cfg.LayerKVHeadCounts[blockIdx])
	}
	if numKVHeads <= 0 {
		numKVHeads = numHeads
	}

	intermediateDim := int(cfg.IntermediateDim)
	if len(cfg.LayerIntermediateDims) > blockIdx && cfg.LayerIntermediateDims[blockIdx] > 0 {
		intermediateDim = int(cfg.LayerIntermediateDims[blockIdx])
	}

	findMatchingTensor := func(roles []string) (string, []byte, formats.TensorInfo, bool) {
		for _, role := range roles {
			candidates := []string{
				fmt.Sprintf("blk.%d.%s", blockIdx, role),
				fmt.Sprintf("model.language_model.layers.%d.%s", blockIdx, role),
				fmt.Sprintf("model.language_model.layers.%d.self_attn.%s", blockIdx, role),
				fmt.Sprintf("model.language_model.layers.%d.mlp.%s", blockIdx, role),
				fmt.Sprintf("model.layers.%d.%s", blockIdx, role),
				fmt.Sprintf("model.layers.%d.self_attn.%s", blockIdx, role),
				fmt.Sprintf("model.layers.%d.mlp.%s", blockIdx, role),
				fmt.Sprintf("layers.%d.%s", blockIdx, role),
				fmt.Sprintf("layers.%d.self_attn.%s", blockIdx, role),
				fmt.Sprintf("layers.%d.mlp.%s", blockIdx, role),
			}
			for _, c := range candidates {
				if data, ok := weights[c]; ok {
					tInfo, _ := extractor.GetTensorInfo(c)
					return c, data, tInfo, true
				}
				if tInfo, ok := extractor.GetTensorInfo(c); ok {
					return c, tInfo.Data, tInfo, true
				}
			}
			layerPrefix := fmt.Sprintf("layers.%d.", blockIdx)
			strictSuffix := "." + role
			for name, data := range weights {
				if strings.Contains(name, layerPrefix) && strings.HasSuffix(name, strictSuffix) {
					tInfo, _ := extractor.GetTensorInfo(name)
					return name, data, tInfo, true
				}
			}
		}
		return "", nil, formats.TensorInfo{}, false
	}

	getTensorSize := func(roles []string, defaultSize int64, isWeight bool) int64 {
		if _, data, tInfo, ok := findMatchingTensor(roles); ok {
			if isWeight && len(data) > 0 {
				_, _, kept := keptWeight(extractor, quant, tInfo, data, defaultSize)
				return kept.bytes
			}
			if tInfo.Type == 0 && len(data) > 0 {
				return int64(len(data))
			}
			return defaultSize
		}
		if isWeight {
			return defaultSize
		}
		return 0
	}

	isLinearAttn := blockIdx < len(cfg.LayerIsLinearAttn) && cfg.LayerIsLinearAttn[blockIdx]

	var current int64

	inputRMSNormOffset := current
	current += getTensorSize([]string{"attn_norm.weight", "attention_norm.weight", "input_layernorm.weight"}, int64(cfg.EmbeddingDim*4), false)

	var wqOffset, wqBiasOffset, wkOffset, wkBiasOffset, wvOffset, wvBiasOffset, woOffset int64 = -1, -1, -1, -1, -1, -1, -1
	if !isLinearAttn {
		wqOffset = current
		current += getTensorSize([]string{"attn_q.weight", "q_proj.weight"}, int64(int(cfg.EmbeddingDim)*numHeads*headDim*4), true)

		if sz := getTensorSize([]string{"attn_q.bias", "q_proj.bias"}, int64(numHeads*headDim*4), false); sz > 0 {
			wqBiasOffset = current
			current += sz
		}

		wkOffset = current
		current += getTensorSize([]string{"attn_k.weight", "k_proj.weight"}, int64(int(cfg.EmbeddingDim)*numKVHeads*headDim*4), true)

		if sz := getTensorSize([]string{"attn_k.bias", "k_proj.bias"}, int64(numKVHeads*headDim*4), false); sz > 0 {
			wkBiasOffset = current
			current += sz
		}

		wvOffset = current
		current += getTensorSize([]string{"attn_v.weight", "v_proj.weight"}, int64(int(cfg.EmbeddingDim)*numKVHeads*headDim*4), true)

		if sz := getTensorSize([]string{"attn_v.bias", "v_proj.bias"}, int64(numKVHeads*headDim*4), false); sz > 0 {
			wvBiasOffset = current
			current += sz
		}

		woOffset = current
		current += getTensorSize([]string{"attn_output.weight", "o_proj.weight"}, int64(numHeads*headDim*int(cfg.EmbeddingDim)*4), true)
	}

	var postAttnRMSNormOffset int64 = -1
	var ffnRMSNormOffset int64 = -1
	var postRMSNormOffset int64 = -1

	szPostAttn := getTensorSize([]string{"post_attention_norm.weight", "post_attention_layernorm.weight", "attn_post_norm.weight"}, int64(cfg.EmbeddingDim*4), false)
	szFFNNorm := getTensorSize([]string{"ffn_norm.weight", "pre_feedforward_layernorm.weight"}, int64(cfg.EmbeddingDim*4), false)

	if szPostAttn > 0 && szFFNNorm > 0 {
		postAttnRMSNormOffset = current
		current += szPostAttn
		ffnRMSNormOffset = current
		current += szFFNNorm
		postRMSNormOffset = postAttnRMSNormOffset
	} else if szPostAttn > 0 {
		postRMSNormOffset = current
		postAttnRMSNormOffset = current
		ffnRMSNormOffset = current
		current += szPostAttn
	} else if szFFNNorm > 0 {
		postRMSNormOffset = current
		ffnRMSNormOffset = current
		postAttnRMSNormOffset = current
		current += szFFNNorm
	} else {
		postRMSNormOffset = current
		current += getTensorSize([]string{"post_attention_norm.weight", "post_attention_layernorm.weight", "attn_post_norm.weight", "ffn_norm.weight", "pre_feedforward_layernorm.weight"}, int64(cfg.EmbeddingDim*4), false)
		postAttnRMSNormOffset = postRMSNormOffset
	}

	var postFFWRMSNormOffset int64 = -1
	if sz := getTensorSize([]string{"post_ffw_norm.weight", "post_feedforward_layernorm.weight", "ffn_post_norm.weight"}, int64(cfg.EmbeddingDim*4), false); sz > 0 {
		postFFWRMSNormOffset = current
		current += sz
	}

	var postLayerNormOffset int64 = -1
	if sz := getTensorSize([]string{"post_norm.weight", "post_per_layer_input_norm.weight"}, int64(cfg.EmbeddingDim*4), false); sz > 0 {
		postLayerNormOffset = current
		current += sz
	}

	wgateOffset := current
	current += getTensorSize([]string{"ffn_gate.weight", "ffn_gate_shexp.weight", "gate_proj.weight"}, int64(int(cfg.EmbeddingDim)*intermediateDim*4), true)

	wupOffset := current
	current += getTensorSize([]string{"ffn_up.weight", "ffn_up_shexp.weight", "up_proj.weight"}, int64(int(cfg.EmbeddingDim)*intermediateDim*4), true)

	wdownOffset := current
	current += getTensorSize([]string{"ffn_down.weight", "ffn_down_shexp.weight", "down_proj.weight"}, int64(intermediateDim*int(cfg.EmbeddingDim)*4), true)

	var inpGateOffset int64 = -1
	if _, _, _, hasInpGate := findMatchingTensor([]string{"inp_gate.weight", "per_layer_input_gate.weight"}); hasInpGate {
		sz := getTensorSize([]string{"inp_gate.weight", "per_layer_input_gate.weight"}, int64(int(cfg.EmbeddingDim)*256*4), true)
		inpGateOffset = current
		current += sz
	}

	var projOffset int64 = -1
	if _, _, _, hasProj := findMatchingTensor([]string{"proj.weight", "per_layer_projection.weight"}); hasProj {
		sz := getTensorSize([]string{"proj.weight", "per_layer_projection.weight"}, int64(256*int(cfg.EmbeddingDim)*4), true)
		projOffset = current
		current += sz
	}

	wqNormSize := getTensorSize([]string{"attn_q_norm.weight", "q_norm.weight", "attn_q_a_norm.weight", "query_norm.weight"}, int64(headDim*4), false)
	var wqNormOffset int64 = -1
	if wqNormSize > 0 {
		wqNormOffset = current
		current += wqNormSize
	}

	wkNormSize := getTensorSize([]string{"attn_k_norm.weight", "k_norm.weight", "attn_k_a_norm.weight", "key_norm.weight"}, int64(headDim*4), false)
	var wkNormOffset int64 = -1
	if wkNormSize > 0 {
		wkNormOffset = current
		current += wkNormSize
	}

	// Routed-expert router (F32 [experts, hidden]) and learned attention sinks (F32 [heads]); both absent -> offset -1.
	var routerOffset, sinksOffset int64 = -1, -1
	if sz := getTensorSize([]string{"ffn_gate_inp.weight"}, 0, false); sz > 0 {
		routerOffset = current
		current += sz
	}
	if sz := getTensorSize([]string{"attn_sinks.weight"}, 0, false); sz > 0 {
		sinksOffset = current
		current += sz
	}

	var ssmConv1DOffset, ssmQKVOffset, ssmGateOffset, ssmAlphaOffset, ssmBetaOffset int64 = -1, -1, -1, -1, -1
	var ssmAOffset, ssmDtBiasOffset, ssmNormOffset, ssmOutOffset int64 = -1, -1, -1, -1
	numVHeads := int(cfg.SSMTimeStepRank)
	numKHeads := int(cfg.SSMGroupCount)
	ssmStateSize := int(cfg.SSMStateSize)
	if isLinearAttn {
		convDim := 2*numKHeads*ssmStateSize + numVHeads*ssmStateSize
		valueDim := numVHeads * ssmStateSize

		if sz := getTensorSize([]string{"ssm_conv1d.weight"}, int64(int(cfg.SSMConvKernel)*convDim*4), false); sz > 0 {
			ssmConv1DOffset = current
			current += sz
		}
		if sz := getTensorSize([]string{"attn_qkv.weight"}, int64(int(cfg.EmbeddingDim)*convDim*4), true); sz > 0 {
			ssmQKVOffset = current
			current += sz
		}
		if sz := getTensorSize([]string{"attn_gate.weight"}, int64(int(cfg.EmbeddingDim)*valueDim*4), true); sz > 0 {
			ssmGateOffset = current
			current += sz
		}
		if sz := getTensorSize([]string{"ssm_alpha.weight"}, int64(int(cfg.EmbeddingDim)*numVHeads*4), true); sz > 0 {
			ssmAlphaOffset = current
			current += sz
		}
		if sz := getTensorSize([]string{"ssm_beta.weight"}, int64(int(cfg.EmbeddingDim)*numVHeads*4), true); sz > 0 {
			ssmBetaOffset = current
			current += sz
		}
		if sz := getTensorSize([]string{"ssm_a"}, int64(numVHeads*4), false); sz > 0 {
			ssmAOffset = current
			current += sz
		}
		if sz := getTensorSize([]string{"ssm_dt.bias"}, int64(numVHeads*4), false); sz > 0 {
			ssmDtBiasOffset = current
			current += sz
		}
		if sz := getTensorSize([]string{"ssm_norm.weight"}, int64(ssmStateSize*4), false); sz > 0 {
			ssmNormOffset = current
			current += sz
		}
		if sz := getTensorSize([]string{"ssm_out.weight"}, int64(valueDim*int(cfg.EmbeddingDim)*4), true); sz > 0 {
			ssmOutOffset = current
			current += sz
		}
	}

	getTensorQuantType := func(roles []string) backend.QuantType {
		if _, data, tInfo, ok := findMatchingTensor(roles); ok {
			_, _, kept := keptWeight(extractor, quant, tInfo, data, 0)
			return kept.quant
		}
		return backend.QUANT_FP_32
	}

	layerOutputScale := float32(1.0)
	if len(cfg.LayerOutputScales) > blockIdx && cfg.LayerOutputScales[blockIdx] > 0 {
		layerOutputScale = cfg.LayerOutputScales[blockIdx]
	}
	if layerOutputScale <= 0 || layerOutputScale > 10.0 {
		layerOutputScale = 1.0
	}

	normType := uint32(1)
	arch := strings.ToLower(cfg.Architecture)
	if strings.Contains(arch, "gemma") && !strings.Contains(arch, "gemma4") && !strings.Contains(arch, "gemma-4") && !strings.Contains(arch, "gemma_4") {
		normType = uint32(0)
	}

	isSWA := false
	if blockIdx < len(cfg.LayerIsSWA) {
		isSWA = cfg.LayerIsSWA[blockIdx]
	} else if cfg.SlidingWindow > 0 {
		isSWA = true
	}

	ropeThetaVal := cfg.RopeTheta
	if blockIdx < len(cfg.LayerRoPEThetas) && cfg.LayerRoPEThetas[blockIdx] > 0 {
		ropeThetaVal = cfg.LayerRoPEThetas[blockIdx]
	} else if ropeThetaVal <= 0 {
		ropeThetaVal = 10000.0
	}

	rotaryDimVal := headDim
	if blockIdx < len(cfg.LayerRotaryDims) && cfg.LayerRotaryDims[blockIdx] > 0 {
		rotaryDimVal = int(cfg.LayerRotaryDims[blockIdx])
	}

	refKVLayer := blockIdx
	if cfg.SharedKVLayerIndex > 0 && intconv.To[uint32](blockIdx) >= cfg.SharedKVLayerIndex {
		if isSWA {
			refKVLayer = int(cfg.SharedKVLayerIndex) - 2
		} else {
			refKVLayer = int(cfg.SharedKVLayerIndex) - 1
		}
		if refKVLayer < 0 {
			refKVLayer = 0
		}
	}

	layout := gkvcache.TransformerWeightsLayout{
		HiddenDim:             int(cfg.EmbeddingDim),
		NumHeads:              numHeads,
		NumKVHeads:            numKVHeads,
		HeadDim:               headDim,
		IntermediateDim:       intermediateDim,
		InputRMSNormOffset:    inputRMSNormOffset,
		WqOffset:              wqOffset,
		WqBiasOffset:          wqBiasOffset,
		WkOffset:              wkOffset,
		WkBiasOffset:          wkBiasOffset,
		WvOffset:              wvOffset,
		WvBiasOffset:          wvBiasOffset,
		WoOffset:              woOffset,
		PostRMSNormOffset:     postRMSNormOffset,
		PostAttnRMSNormOffset: postAttnRMSNormOffset,
		FFNRMSNormOffset:      ffnRMSNormOffset,
		PostFFWRMSNormOffset:  postFFWRMSNormOffset,
		PostLayerNormOffset:   postLayerNormOffset,
		PostNormOffset:        postLayerNormOffset,
		WgateOffset:           wgateOffset,
		WupOffset:             wupOffset,
		WdownOffset:           wdownOffset,
		InpGateOffset:         inpGateOffset,
		ProjOffset:            projOffset,
		WqNormOffset:          wqNormOffset,
		WkNormOffset:          wkNormOffset,
		TotalBytes:            current,
		IsMoE:                 routerOffset >= 0 && blockIdx < len(cfg.LayerIsMoE) && cfg.LayerIsMoE[blockIdx],
		RouterOffset:          routerOffset,
		NumExperts:            int(cfg.RoutedExperts),
		ExpertsUsed:           int(cfg.RoutedExpertsUsed),
		HasSinks:              sinksOffset >= 0,
		SinksOffset:           sinksOffset,
		NoRoPE:                blockIdx < len(cfg.LayerNoRoPE) && cfg.LayerNoRoPE[blockIdx],
		WqQuant:               getTensorQuantType([]string{"attn_q.weight", "q_proj.weight"}),
		WkQuant:               getTensorQuantType([]string{"attn_k.weight", "k_proj.weight"}),
		WvQuant:               getTensorQuantType([]string{"attn_v.weight", "v_proj.weight"}),
		WoQuant:               getTensorQuantType([]string{"attn_output.weight", "o_proj.weight"}),
		WgateQuant:            getTensorQuantType([]string{"ffn_gate.weight", "ffn_gate_shexp.weight", "gate_proj.weight"}),
		WupQuant:              getTensorQuantType([]string{"ffn_up.weight", "ffn_up_shexp.weight", "up_proj.weight"}),
		WdownQuant:            getTensorQuantType([]string{"ffn_down.weight", "ffn_down_shexp.weight", "down_proj.weight"}),
		RouterQuant:           backend.QUANT_FP_32,
		InpGateQuant:          getTensorQuantType([]string{"inp_gate.weight", "per_layer_input_gate.weight"}),
		ProjQuant:             getTensorQuantType([]string{"proj.weight", "per_layer_projection.weight"}),
		LayerOutputScale:      layerOutputScale,
		QKScale:               0.0,
		AttnSoftcap:           cfg.AttnSoftcapping,
		RMSNormEPS:            cfg.RMSNormEPS,
		RoPETheta:             ropeThetaVal,
		RotaryDim:             rotaryDimVal,
		IsSWA:                 isSWA,
		SlidingWindow:         int(cfg.SlidingWindow),
		NormType:              normType,
		RefKVLayer:            refKVLayer,
		RoPEHalfSplit:         isSafetensorsExtractor(extractor) || ggufArchUsesNeoXRope(cfg.Architecture),
		IsLinearAttn:          isLinearAttn,
		NumVHeads:             numVHeads,
		NumKHeads:             numKHeads,
		SSMStateSize:          ssmStateSize,
		SSMConvKernel:         int(cfg.SSMConvKernel),
		SSMConv1DOffset:       ssmConv1DOffset,
		SSMQKVOffset:          ssmQKVOffset,
		SSMGateOffset:         ssmGateOffset,
		SSMAlphaOffset:        ssmAlphaOffset,
		SSMBetaOffset:         ssmBetaOffset,
		SSMAOffset:            ssmAOffset,
		SSMDtBiasOffset:       ssmDtBiasOffset,
		SSMNormOffset:         ssmNormOffset,
		SSMOutOffset:          ssmOutOffset,
		SSMQKVQuant:           getTensorQuantType([]string{"attn_qkv.weight"}),
		SSMGateQuant:          getTensorQuantType([]string{"attn_gate.weight"}),
		SSMAlphaQuant:         getTensorQuantType([]string{"ssm_alpha.weight"}),
		SSMBetaQuant:          getTensorQuantType([]string{"ssm_beta.weight"}),
		SSMOutQuant:           getTensorQuantType([]string{"ssm_out.weight"}),
	}
	return layout, nil
}

func packLayerData(extractor formats.LayerWeightExtractor, blockIdx int, layout gkvcache.TransformerWeightsLayout, quant weightQuant) ([]byte, error) {
	if _, ok := layout.Extra["attn_rel_bias"]; ok { // the Inkling 2 layout (computeInklingLayerLayout)
		return packInklingLayerData(extractor, blockIdx, layout, quant)
	}
	if _, ok := layout.Extra["attn_hc_norm"]; ok { // the Qwen4 layout (computeQwen4LayerLayout)
		return packQwen4LayerData(extractor, blockIdx, extractor.GetModelConfig(), layout, quant)
	}
	if _, ok := layout.Extra["attn_norm.weight"]; ok { // the NemoChonk layout (computeNemoChonkLayout)
		return packNemoChonkLayerData(extractor, blockIdx, extractor.GetModelConfig(), layout, quant)
	}
	weights, err := extractor.ExtractLayerWeights(blockIdx)
	if err != nil {
		return nil, err
	}

	buf := make([]byte, layout.TotalBytes)

	var packErr error

	copyTensorRole := func(roles []string, targetOffset, targetSize int64, isWeight bool) {
		if targetOffset < 0 || targetOffset >= int64(len(buf)) {
			return
		}
		maxSliceLen := int64(len(buf)) - targetOffset
		if targetSize > maxSliceLen {
			targetSize = maxSliceLen
		}
		targetSlice := buf[targetOffset : targetOffset+targetSize]

		tryWriteTensor := func(tInfo formats.TensorInfo, data []byte) bool {
			if isWeight {
				info, cols, kept := keptWeight(extractor, quant, tInfo, data, targetSize)
				dst := buf[targetOffset:]
				if err := convertTensor(info, cols, kept.typ, dst[:min(kept.bytes, int64(len(dst)))]); err != nil {
					packErr = fmt.Errorf("layer %d: %w", blockIdx, err)
				}
				return true
			}
			tInfo.Data = data
			if tInfo.Type == 0 {
				copy(buf[targetOffset:], data)
				return true
			}
			return formats.DequantizeTensor(tInfo, targetSlice) == nil
		}

		for _, role := range roles {
			candidates := []string{
				fmt.Sprintf("blk.%d.%s", blockIdx, role),
				fmt.Sprintf("model.language_model.layers.%d.%s", blockIdx, role),
				fmt.Sprintf("model.language_model.layers.%d.self_attn.%s", blockIdx, role),
				fmt.Sprintf("model.language_model.layers.%d.mlp.%s", blockIdx, role),
				fmt.Sprintf("model.layers.%d.%s", blockIdx, role),
				fmt.Sprintf("model.layers.%d.self_attn.%s", blockIdx, role),
				fmt.Sprintf("model.layers.%d.mlp.%s", blockIdx, role),
				fmt.Sprintf("layers.%d.%s", blockIdx, role),
				fmt.Sprintf("layers.%d.self_attn.%s", blockIdx, role),
				fmt.Sprintf("layers.%d.mlp.%s", blockIdx, role),
			}
			for _, c := range candidates {
				var data []byte
				var hasData bool
				if d, ok := weights[c]; ok && len(d) > 0 {
					data = d
					hasData = true
				}
				if tInfo, ok := extractor.GetTensorInfo(c); ok {
					if !hasData && len(tInfo.Data) > 0 {
						data = tInfo.Data
						hasData = true
					}
					if hasData && tryWriteTensor(tInfo, data) {
						return
					}
				}
				if hasData && len(data) >= int(targetSize) {
					copy(targetSlice, data[:targetSize])
					return
				}
			}
			layerPrefix := fmt.Sprintf("layers.%d.", blockIdx)
			strictSuffix := "." + role
			for name, data := range weights {
				if strings.Contains(name, layerPrefix) && strings.HasSuffix(name, strictSuffix) {
					if tInfo, ok := extractor.GetTensorInfo(name); ok {
						if tryWriteTensor(tInfo, data) {
							return
						}
					}
					if len(data) >= int(targetSize) {
						copy(targetSlice, data[:targetSize])
						return
					}
				}
			}
		}
	}

	cfg := extractor.GetModelConfig()
	headDim := layout.HeadDim
	if headDim <= 0 {
		headDim = int(cfg.HeadDim)
	}
	numHeads := layout.NumHeads
	if numHeads <= 0 {
		numHeads = int(cfg.HeadCount)
	}
	numKVHeads := layout.NumKVHeads
	if numKVHeads <= 0 {
		numKVHeads = int(cfg.KVHeadCount)
		if numKVHeads <= 0 {
			numKVHeads = numHeads
		}
	}
	intermediateDim := layout.IntermediateDim
	if intermediateDim <= 0 {
		intermediateDim = int(cfg.IntermediateDim)
	}

	embDim4 := int64(cfg.EmbeddingDim * 4)
	qSize := int64(int(cfg.EmbeddingDim) * numHeads * headDim * 4)
	kSize := int64(int(cfg.EmbeddingDim) * numKVHeads * headDim * 4)
	vSize := int64(int(cfg.EmbeddingDim) * numKVHeads * headDim * 4)
	oSize := int64(numHeads * headDim * int(cfg.EmbeddingDim) * 4)
	ffnGateSize := int64(int(cfg.EmbeddingDim) * intermediateDim * 4)
	ffnUpSize := int64(int(cfg.EmbeddingDim) * intermediateDim * 4)
	ffnDownSize := int64(intermediateDim * int(cfg.EmbeddingDim) * 4)

	copyTensorRole([]string{"attn_norm.weight", "attention_norm.weight", "input_layernorm.weight"}, layout.InputRMSNormOffset, embDim4, false)
	copyTensorRole([]string{"attn_q.weight", "q_proj.weight"}, layout.WqOffset, qSize, true)
	copyTensorRole([]string{"attn_q.bias", "q_proj.bias"}, layout.WqBiasOffset, int64(numHeads*headDim*4), false)
	copyTensorRole([]string{"attn_k.weight", "k_proj.weight"}, layout.WkOffset, kSize, true)
	copyTensorRole([]string{"attn_k.bias", "k_proj.bias"}, layout.WkBiasOffset, int64(numKVHeads*headDim*4), false)
	copyTensorRole([]string{"attn_v.weight", "v_proj.weight"}, layout.WvOffset, vSize, true)
	copyTensorRole([]string{"attn_v.bias", "v_proj.bias"}, layout.WvBiasOffset, int64(numKVHeads*headDim*4), false)
	copyTensorRole([]string{"attn_output.weight", "o_proj.weight"}, layout.WoOffset, oSize, true)
	if layout.PostAttnRMSNormOffset >= 0 && layout.FFNRMSNormOffset >= 0 {
		copyTensorRole([]string{"post_attention_norm.weight", "post_attention_layernorm.weight", "attn_post_norm.weight"}, layout.PostAttnRMSNormOffset, embDim4, false)
		copyTensorRole([]string{"ffn_norm.weight", "pre_feedforward_layernorm.weight"}, layout.FFNRMSNormOffset, embDim4, false)
	} else {
		copyTensorRole([]string{"post_attention_norm.weight", "post_attention_layernorm.weight", "attn_post_norm.weight", "ffn_norm.weight", "pre_feedforward_layernorm.weight"}, layout.PostRMSNormOffset, embDim4, false)
	}
	copyTensorRole([]string{"post_ffw_norm.weight", "post_feedforward_layernorm.weight", "ffn_post_norm.weight"}, layout.PostFFWRMSNormOffset, embDim4, false)
	copyTensorRole([]string{"post_norm.weight", "post_per_layer_input_norm.weight"}, layout.PostLayerNormOffset, embDim4, false)
	copyTensorRole([]string{"ffn_gate.weight", "ffn_gate_shexp.weight", "gate_proj.weight"}, layout.WgateOffset, ffnGateSize, true)
	copyTensorRole([]string{"ffn_up.weight", "ffn_up_shexp.weight", "up_proj.weight"}, layout.WupOffset, ffnUpSize, true)
	copyTensorRole([]string{"ffn_down.weight", "ffn_down_shexp.weight", "down_proj.weight"}, layout.WdownOffset, ffnDownSize, true)
	copyTensorRole([]string{"inp_gate.weight", "per_layer_input_gate.weight"}, layout.InpGateOffset, int64(int(cfg.EmbeddingDim)*256*4), true)
	copyTensorRole([]string{"proj.weight", "per_layer_projection.weight"}, layout.ProjOffset, int64(256*int(cfg.EmbeddingDim)*4), true)
	if layout.RouterOffset >= 0 {
		copyTensorRole([]string{"ffn_gate_inp.weight"}, layout.RouterOffset, int64(layout.NumExperts*int(cfg.EmbeddingDim)*4), false)
	}
	if layout.HasSinks {
		copyTensorRole([]string{"attn_sinks.weight"}, layout.SinksOffset, int64(numHeads*4), false)
	}
	copyTensorRole([]string{"attn_q_norm.weight", "q_norm.weight", "attn_q_a_norm.weight", "query_norm.weight"}, layout.WqNormOffset, int64(headDim*4), false)
	copyTensorRole([]string{"attn_k_norm.weight", "k_norm.weight", "attn_k_a_norm.weight", "key_norm.weight"}, layout.WkNormOffset, int64(headDim*4), false)

	if layout.IsLinearAttn {
		embDim := int64(cfg.EmbeddingDim)
		convDim := int64(2*layout.NumKHeads*layout.SSMStateSize + layout.NumVHeads*layout.SSMStateSize)
		valueDim := int64(layout.NumVHeads * layout.SSMStateSize)
		copyTensorRole([]string{"ssm_conv1d.weight"}, layout.SSMConv1DOffset, int64(layout.SSMConvKernel)*convDim*4, false)
		copyTensorRole([]string{"attn_qkv.weight"}, layout.SSMQKVOffset, embDim*convDim*4, true)
		copyTensorRole([]string{"attn_gate.weight"}, layout.SSMGateOffset, embDim*valueDim*4, true)
		copyTensorRole([]string{"ssm_alpha.weight"}, layout.SSMAlphaOffset, embDim*int64(layout.NumVHeads)*4, true)
		copyTensorRole([]string{"ssm_beta.weight"}, layout.SSMBetaOffset, embDim*int64(layout.NumVHeads)*4, true)
		copyTensorRole([]string{"ssm_a"}, layout.SSMAOffset, int64(layout.NumVHeads)*4, false)
		copyTensorRole([]string{"ssm_dt.bias"}, layout.SSMDtBiasOffset, int64(layout.NumVHeads)*4, false)
		copyTensorRole([]string{"ssm_norm.weight"}, layout.SSMNormOffset, int64(layout.SSMStateSize)*4, false)
		copyTensorRole([]string{"ssm_out.weight"}, layout.SSMOutOffset, valueDim*embDim*4, true)
	}

	if packErr != nil {
		return nil, packErr
	}
	return buf, nil
}
