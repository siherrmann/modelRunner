// Per-block weight-pointer structs, populated by the format extractors.
package model

import "github.com/siherrmann/gpuer/backend"

// SelfAttentionWeights holds pre-resolved weight handles for SelfAttention.
type SelfAttentionWeights struct {
	QueryWeight, QueryBias backend.DevicePtr
	KeyWeight, KeyBias     backend.DevicePtr
	ValueWeight, ValueBias backend.DevicePtr
	OutWeight, OutBias     backend.DevicePtr
}

// CrossAttentionWeights holds pre-resolved weight handles for CrossAttention.
type CrossAttentionWeights struct {
	QueryWeight, QueryBias backend.DevicePtr
	KeyWeight, KeyBias     backend.DevicePtr
	ValueWeight, ValueBias backend.DevicePtr
	OutWeight, OutBias     backend.DevicePtr
}

// FeedForwardWeights holds pre-resolved weight handles for FeedForward layers.
type FeedForwardWeights struct {
	GateWeight, GateBias backend.DevicePtr
	UpWeight, UpBias     backend.DevicePtr
	DownWeight, DownBias backend.DevicePtr
}

// TransformerBlockWeights holds pre-resolved weight handles for a Transformer block.
type TransformerBlockWeights struct {
	Norm1Weight, Norm1Bias backend.DevicePtr
	Attn1                  CrossAttentionWeights
	Norm2Weight, Norm2Bias backend.DevicePtr
	Attn2                  CrossAttentionWeights
	Norm3Weight, Norm3Bias backend.DevicePtr
	FFN                    FeedForwardWeights
}

// ResNet2DWeights holds pre-resolved GPU weight handles for a 2D ResNet block.
type ResNet2DWeights struct {
	InNormWeight, InNormBias     backend.DevicePtr
	InConvWeight, InConvBias     backend.DevicePtr
	EmbProjWeight, EmbProjBias   backend.DevicePtr
	OutNormWeight, OutNormBias   backend.DevicePtr
	OutConvWeight, OutConvBias   backend.DevicePtr
	SkipConvWeight, SkipConvBias backend.DevicePtr
}

// SpatialTransformerWeights holds pre-resolved GPU weight handles for Spatial Transformer blocks.
type SpatialTransformerWeights struct {
	NormWeight, NormBias       backend.DevicePtr
	ProjInWeight, ProjInBias   backend.DevicePtr
	Norm1Weight, Norm1Bias     backend.DevicePtr
	Attn1                      SelfAttentionWeights
	Norm2Weight, Norm2Bias     backend.DevicePtr
	Attn2                      CrossAttentionWeights
	Norm3Weight, Norm3Bias     backend.DevicePtr
	FFProjWeight, FFProjBias   backend.DevicePtr
	FFOutWeight, FFOutBias     backend.DevicePtr
	ProjOutWeight, ProjOutBias backend.DevicePtr
	InnerDim                   int
	// ExtraBlocks holds transformer blocks 1..depth-1 of a spatial transformer
	// deeper than one block (SDXL: depth 2 and 10); the fields above are block 0.
	ExtraBlocks []TransformerBlockWeights
}

// FastConformerWeights holds pre-resolved weight handles for a FastConformer block.
type FastConformerWeights struct {
	// Feed Forward 1
	FFN1NormGamma backend.DevicePtr
	FFN1NormBeta  backend.DevicePtr
	FFN1W1        backend.DevicePtr
	FFN1B1        backend.DevicePtr
	FFN1W2        backend.DevicePtr
	FFN1B2        backend.DevicePtr

	// Self Attention
	AttnNormGamma backend.DevicePtr
	AttnNormBeta  backend.DevicePtr
	Wq            backend.DevicePtr
	Wk            backend.DevicePtr
	Wv            backend.DevicePtr
	Wo            backend.DevicePtr
	Bq            backend.DevicePtr
	Bk            backend.DevicePtr
	Bv            backend.DevicePtr
	Bo            backend.DevicePtr
	PosBiasU      backend.DevicePtr
	PosBiasV      backend.DevicePtr
	PosWeight     backend.DevicePtr

	// Convolution Module
	ConvNormGamma backend.DevicePtr
	ConvNormBeta  backend.DevicePtr
	ConvBNGamma   backend.DevicePtr
	ConvBNBeta    backend.DevicePtr
	ConvBNMean    backend.DevicePtr
	ConvBNVar     backend.DevicePtr
	ConvPoint1W   backend.DevicePtr
	ConvPoint1B   backend.DevicePtr
	ConvDepthW    backend.DevicePtr
	ConvDepthB    backend.DevicePtr
	ConvPoint2W   backend.DevicePtr
	ConvPoint2B   backend.DevicePtr

	// Feed Forward 2
	FFN2NormGamma backend.DevicePtr
	FFN2NormBeta  backend.DevicePtr
	FFN2W1        backend.DevicePtr
	FFN2B1        backend.DevicePtr
	FFN2W2        backend.DevicePtr
	FFN2B2        backend.DevicePtr

	// Final LayerNorm
	FinalNormGamma backend.DevicePtr
	FinalNormBeta  backend.DevicePtr
}

// ==============================================================================
// ARCHITECTURAL PRESETS & INFERENCE
// ==============================================================================
