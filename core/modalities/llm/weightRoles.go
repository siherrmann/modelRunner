package llm

import (
	"github.com/siherrmann/gpuer/backend"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// What the layer blobs of the architectures that keep their tensors by role (TransformerWeightsLayout.Extra) have in common: Inkling 2, Qwen4
// and NemoChonk.

// blobAlign is the byte alignment of a tensor in such a blob, friendly to cache lines and buffer offsets.
const blobAlign = 256

// alignBlob rounds an offset up to blobAlign.
func alignBlob(off int64) int64 { return (off + blobAlign - 1) / blobAlign * blobAlign }

// newRoleLayout is the layout of layer l of cfg with no weight placed yet: every fixed offset is absent.
func newRoleLayout(cfg formats.ModelConfig, l int, totalBytes int64) gkvcache.TransformerWeightsLayout {
	return gkvcache.TransformerWeightsLayout{
		HiddenDim: int(cfg.EmbeddingDim), NumHeads: int(cfg.HeadCount), NumKVHeads: int(cfg.KVHeadCount), HeadDim: int(cfg.HeadDim),
		IntermediateDim:    int(cfg.RoutedExpertFF),
		InputRMSNormOffset: -1, WqOffset: -1, WqBiasOffset: -1, WkOffset: -1, WkBiasOffset: -1, WvOffset: -1, WvBiasOffset: -1, WoOffset: -1,
		PostRMSNormOffset: -1, PostAttnRMSNormOffset: -1, FFNRMSNormOffset: -1, PostFFWRMSNormOffset: -1, PostLayerNormOffset: -1, PostNormOffset: -1,
		WgateOffset: -1, WupOffset: -1, WdownOffset: -1, InpGateOffset: -1, ProjOffset: -1, WqNormOffset: -1, WkNormOffset: -1,
		RouterOffset: -1, SinksOffset: -1, SSMConv1DOffset: -1, SSMQKVOffset: -1, SSMGateOffset: -1, SSMAlphaOffset: -1, SSMBetaOffset: -1,
		SSMAOffset: -1, SSMDtBiasOffset: -1, SSMNormOffset: -1, SSMOutOffset: -1,
		TotalBytes: totalBytes, LayerOutputScale: 1, RMSNormEPS: cfg.RMSNormEPS, RefKVLayer: l,
		NumExperts: int(cfg.RoutedExperts), ExpertsUsed: int(cfg.RoutedExpertsUsed), RouterQuant: backend.QUANT_FP_32,
		Extra: map[string]gkvcache.ExtraTensor{},
	}
}

// tensorElems is the number of values of a tensor.
func tensorElems(t formats.TensorInfo) int {
	n := 1
	for _, d := range t.Dims {
		n *= intconv.To[int](d)
	}
	return n
}

// ggmlGEMMQuant maps a GGUF type to the backend format the GEMM kernels read natively (ok is false if they do not).
func ggmlGEMMQuant(ggmlType uint32) (backend.QuantType, bool) {
	switch ggmlType {
	case 0:
		return backend.QUANT_FP_32, true
	case 1:
		return backend.QUANT_FP_16, true
	case 2:
		return backend.QUANT_Q_4_0, true
	case 3:
		return backend.QUANT_Q_4_1, true
	case 8:
		return backend.QUANT_Q_8_0, true
	case 12:
		return backend.QUANT_Q_4_K, true
	case 13:
		return backend.QUANT_Q_5_K, true
	case 14:
		return backend.QUANT_Q_6_K, true
	case 30:
		return backend.QUANT_BF_16, true
	case 142:
		return backend.QUANT_PQ_2_0, true
	}
	return 0, false
}
