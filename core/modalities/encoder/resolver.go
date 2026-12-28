package encoder

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// TODO: add comment
func blk(blockIdx int, role string) string {
	return fmt.Sprintf("blk.%d.%s", blockIdx, role)
}

func tensorPresent(extractor formats.LayerWeightExtractor, name string) bool {
	info, ok := extractor.GetTensorInfo(name)
	return ok && (info.SizeInBytes > 0 || len(info.Data) > 0)
}

// TODO: add comment
func tensorByteSize(extractor formats.LayerWeightExtractor, name string, elemCount int64, defaultSize int64) int64 {
	info, ok := extractor.GetTensorInfo(name)
	if !ok {
		return defaultSize
	}
	if info.Type == 0 {
		if len(info.Data) > 0 {
			return int64(len(info.Data))
		}
		if info.SizeInBytes > 0 {
			return intconv.To[int64](info.SizeInBytes)
		}
	}
	return elemCount * 4
}

// TODO: add comment
func computeEncoderLayerLayout(extractor formats.LayerWeightExtractor, blockIdx int, cfg formats.ModelConfig) (gkvcache.EncoderWeightsLayout, error) {
	hiddenDim := int(cfg.EmbeddingDim)
	numHeads := int(cfg.HeadCount)
	headDim := int(cfg.HeadDim)
	if headDim <= 0 && numHeads > 0 && hiddenDim > 0 && hiddenDim%numHeads == 0 {
		headDim = hiddenDim / numHeads
	}
	intermediateDim := int(cfg.IntermediateDim)

	if hiddenDim <= 0 || numHeads <= 0 || headDim <= 0 || intermediateDim <= 0 {
		return gkvcache.EncoderWeightsLayout{}, fmt.Errorf("encoder: layer %d: incomplete shape (hiddenDim=%d numHeads=%d headDim=%d intermediateDim=%d) -- config.json did not resolve to a usable BERT-family shape", blockIdx, hiddenDim, numHeads, headDim, intermediateDim)
	}
	if !tensorPresent(extractor, blk(blockIdx, "attn_q.weight")) {
		return gkvcache.EncoderWeightsLayout{}, fmt.Errorf("encoder: layer %d: no attn_q.weight tensor found -- not a valid BERT-family block", blockIdx)
	}

	embDim4 := int64(hiddenDim) * 4
	qkvElems := int64(hiddenDim) * int64(hiddenDim)
	ffnElems := int64(hiddenDim) * int64(intermediateDim)

	layout := gkvcache.NewEncoderWeightsLayout(hiddenDim, intermediateDim, numHeads, headDim)
	var current int64

	reserve := func(name string, elemCount, formulaBytes int64) int64 {
		off := current
		current += tensorByteSize(extractor, name, elemCount, formulaBytes)
		return off
	}
	reserveIfPresent := func(name string, elemCount, formulaBytes int64) int64 {
		if !tensorPresent(extractor, name) {
			return -1
		}
		return reserve(name, elemCount, formulaBytes)
	}

	layout.WqOffset = reserve(blk(blockIdx, "attn_q.weight"), qkvElems, qkvElems*4)
	layout.WqBiasOffset = reserveIfPresent(blk(blockIdx, "attn_q.bias"), int64(hiddenDim), embDim4)
	layout.WkOffset = reserve(blk(blockIdx, "attn_k.weight"), qkvElems, qkvElems*4)
	layout.WkBiasOffset = reserveIfPresent(blk(blockIdx, "attn_k.bias"), int64(hiddenDim), embDim4)
	layout.WvOffset = reserve(blk(blockIdx, "attn_v.weight"), qkvElems, qkvElems*4)
	layout.WvBiasOffset = reserveIfPresent(blk(blockIdx, "attn_v.bias"), int64(hiddenDim), embDim4)
	layout.WoOffset = reserve(blk(blockIdx, "attn_output.weight"), qkvElems, qkvElems*4)
	layout.WoBiasOffset = reserveIfPresent(blk(blockIdx, "attn_output.bias"), int64(hiddenDim), embDim4)

	layout.AttnOutputNormWeightOffset = reserve(blk(blockIdx, "attn_output_norm.weight"), int64(hiddenDim), embDim4)
	layout.AttnOutputNormBiasOffset = reserveIfPresent(blk(blockIdx, "attn_output_norm.bias"), int64(hiddenDim), embDim4)

	layout.FFNIntermediateOffset = reserve(blk(blockIdx, "ffn_intermediate.weight"), ffnElems, ffnElems*4)
	layout.FFNIntermediateBiasOffset = reserveIfPresent(blk(blockIdx, "ffn_intermediate.bias"), int64(intermediateDim), int64(intermediateDim)*4)
	layout.FFNDownOffset = reserve(blk(blockIdx, "ffn_down.weight"), ffnElems, ffnElems*4)
	layout.FFNDownBiasOffset = reserveIfPresent(blk(blockIdx, "ffn_down.bias"), int64(hiddenDim), embDim4)

	layout.FFNOutputNormWeightOffset = reserve(blk(blockIdx, "ffn_output_norm.weight"), int64(hiddenDim), embDim4)
	layout.FFNOutputNormBiasOffset = reserveIfPresent(blk(blockIdx, "ffn_output_norm.bias"), int64(hiddenDim), embDim4)

	layout.TotalBytes = current
	layout.WqQuant = backend.QUANT_FP_32
	layout.WkQuant = backend.QUANT_FP_32
	layout.WvQuant = backend.QUANT_FP_32
	layout.WoQuant = backend.QUANT_FP_32
	layout.FFNIntermediateQuant = backend.QUANT_FP_32
	layout.FFNDownQuant = backend.QUANT_FP_32
	if cfg.LayerNormEPS > 0 {
		layout.LayerNormEPS = cfg.LayerNormEPS
	}

	return layout, nil
}

// TODO: add comment
func packEncoderLayerData(extractor formats.LayerWeightExtractor, blockIdx int, layout gkvcache.EncoderWeightsLayout) ([]byte, error) {
	buf := make([]byte, layout.TotalBytes)

	copyTensor := func(name string, offset int64) error {
		if offset < 0 {
			return nil
		}
		info, ok := extractor.GetTensorInfo(name)
		if !ok {
			return fmt.Errorf("encoder: layer %d: tensor %s not found (layout reserved space for it)", blockIdx, name)
		}
		size := int64(len(info.Data))
		if size == 0 {
			size = intconv.To[int64](info.SizeInBytes)
		}
		if offset+size > int64(len(buf)) {
			return fmt.Errorf("encoder: layer %d: tensor %s (%d bytes at offset %d) overruns the %d-byte packed buffer", blockIdx, name, size, offset, len(buf))
		}
		return formats.DequantizeTensor(info, buf[offset:offset+size])
	}

	roles := []struct {
		name   string
		offset int64
	}{
		{blk(blockIdx, "attn_q.weight"), layout.WqOffset},
		{blk(blockIdx, "attn_q.bias"), layout.WqBiasOffset},
		{blk(blockIdx, "attn_k.weight"), layout.WkOffset},
		{blk(blockIdx, "attn_k.bias"), layout.WkBiasOffset},
		{blk(blockIdx, "attn_v.weight"), layout.WvOffset},
		{blk(blockIdx, "attn_v.bias"), layout.WvBiasOffset},
		{blk(blockIdx, "attn_output.weight"), layout.WoOffset},
		{blk(blockIdx, "attn_output.bias"), layout.WoBiasOffset},
		{blk(blockIdx, "attn_output_norm.weight"), layout.AttnOutputNormWeightOffset},
		{blk(blockIdx, "attn_output_norm.bias"), layout.AttnOutputNormBiasOffset},
		{blk(blockIdx, "ffn_intermediate.weight"), layout.FFNIntermediateOffset},
		{blk(blockIdx, "ffn_intermediate.bias"), layout.FFNIntermediateBiasOffset},
		{blk(blockIdx, "ffn_down.weight"), layout.FFNDownOffset},
		{blk(blockIdx, "ffn_down.bias"), layout.FFNDownBiasOffset},
		{blk(blockIdx, "ffn_output_norm.weight"), layout.FFNOutputNormWeightOffset},
		{blk(blockIdx, "ffn_output_norm.bias"), layout.FFNOutputNormBiasOffset},
	}
	for _, r := range roles {
		if err := copyTensor(r.name, r.offset); err != nil {
			return nil, err
		}
	}

	return buf, nil
}

// TODO: add comment
func computeEmbeddingLayout(extractor formats.LayerWeightExtractor, cfg formats.ModelConfig) (gkvcache.EmbeddingWeightsLayout, error) {
	hiddenDim := int(cfg.EmbeddingDim)
	vocabSize := int(cfg.VocabularySize)
	maxPos := int(cfg.ContextLength)
	typeVocab := int(cfg.TypeVocabSize)
	if typeVocab <= 0 {
		typeVocab = 2
	}

	if hiddenDim <= 0 || vocabSize <= 0 {
		return gkvcache.EmbeddingWeightsLayout{}, fmt.Errorf("encoder: incomplete embedding shape (hiddenDim=%d vocabSize=%d)", hiddenDim, vocabSize)
	}
	if !tensorPresent(extractor, "token_embd.weight") {
		return gkvcache.EmbeddingWeightsLayout{}, fmt.Errorf("encoder: no word/token embedding tensor found")
	}

	layout := gkvcache.NewEmbeddingWeightsLayout(hiddenDim, vocabSize, maxPos, typeVocab)
	var current int64

	reserve := func(name string, elemCount int64) int64 {
		off := current
		current += tensorByteSize(extractor, name, elemCount, elemCount*4)
		return off
	}
	reserveIfPresent := func(name string, elemCount int64) int64 {
		if !tensorPresent(extractor, name) {
			return -1
		}
		return reserve(name, elemCount)
	}

	layout.WordEmbdOffset = reserve("token_embd.weight", int64(vocabSize)*int64(hiddenDim))
	layout.PositionEmbdOffset = reserveIfPresent("position_embd.weight", int64(maxPos)*int64(hiddenDim))
	layout.TokenTypeEmbdOffset = reserveIfPresent("token_type_embd.weight", int64(typeVocab)*int64(hiddenDim))
	layout.EmbdNormWeightOffset = reserve("embd_norm.weight", int64(hiddenDim))
	layout.EmbdNormBiasOffset = reserveIfPresent("embd_norm.bias", int64(hiddenDim))
	layout.PoolerDenseWeightOffset = reserveIfPresent("pooler_dense.weight", int64(hiddenDim)*int64(hiddenDim))
	layout.PoolerDenseBiasOffset = reserveIfPresent("pooler_dense.bias", int64(hiddenDim))

	if cfg.RelativeAttention {
		posBuckets := int(cfg.PositionBuckets)
		if posBuckets <= 0 {
			posBuckets = maxPos
		}
		layout.PositionBuckets = posBuckets
		layout.RelEmbeddingsOffset = reserve("rel_embd.weight", int64(2*posBuckets)*int64(hiddenDim))
		if cfg.NormRelEmbeddings {
			layout.RelEmbdNormWeightOffset = reserve("rel_embd_norm.weight", int64(hiddenDim))
			layout.RelEmbdNormBiasOffset = reserveIfPresent("rel_embd_norm.bias", int64(hiddenDim))
		}
	}

	layout.TotalBytes = current
	layout.WordEmbdQuant = backend.QUANT_FP_32
	layout.PoolerDenseQuant = backend.QUANT_FP_32
	layout.RelEmbeddingsQuant = backend.QUANT_FP_32
	if cfg.LayerNormEPS > 0 {
		layout.LayerNormEPS = cfg.LayerNormEPS
	}

	return layout, nil
}

// TODO: add comment
func packEmbeddingData(extractor formats.LayerWeightExtractor, layout gkvcache.EmbeddingWeightsLayout) ([]byte, error) {
	buf := make([]byte, layout.TotalBytes)

	copyTensor := func(name string, offset int64) error {
		if offset < 0 {
			return nil
		}
		info, ok := extractor.GetTensorInfo(name)
		if !ok {
			return fmt.Errorf("encoder: tensor %s not found (layout reserved space for it)", name)
		}
		size := int64(len(info.Data))
		if size == 0 {
			size = intconv.To[int64](info.SizeInBytes)
		}
		if offset+size > int64(len(buf)) {
			return fmt.Errorf("encoder: tensor %s (%d bytes at offset %d) overruns the %d-byte packed buffer", name, size, offset, len(buf))
		}
		return formats.DequantizeTensor(info, buf[offset:offset+size])
	}

	roles := []struct {
		name   string
		offset int64
	}{
		{"token_embd.weight", layout.WordEmbdOffset},
		{"position_embd.weight", layout.PositionEmbdOffset},
		{"token_type_embd.weight", layout.TokenTypeEmbdOffset},
		{"embd_norm.weight", layout.EmbdNormWeightOffset},
		{"embd_norm.bias", layout.EmbdNormBiasOffset},
		{"pooler_dense.weight", layout.PoolerDenseWeightOffset},
		{"pooler_dense.bias", layout.PoolerDenseBiasOffset},
		{"rel_embd.weight", layout.RelEmbeddingsOffset},
		{"rel_embd_norm.weight", layout.RelEmbdNormWeightOffset},
		{"rel_embd_norm.bias", layout.RelEmbdNormBiasOffset},
	}
	for _, r := range roles {
		if err := copyTensor(r.name, r.offset); err != nil {
			return nil, err
		}
	}

	return buf, nil
}
