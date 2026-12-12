package diffusion

import "github.com/siherrmann/modelrunner/core/modalities/diffusion/graphs"

// The block and weight descriptions live in the graphs package, which is what
// the graph builder is written against. They are aliased here so the runners,
// the resolvers and the eager reference implementations keep referring to them
// by their original names -- an alias is the same type, so every existing
// literal and field access is unchanged.
type (
	SelfAttention           = graphs.SelfAttention
	CrossAttention          = graphs.CrossAttention
	FeedForward             = graphs.FeedForward
	TransformerBlock        = graphs.TransformerBlock
	ResNet2DBlock           = graphs.ResNet2DBlock
	SpatialTransformerBlock = graphs.SpatialTransformerBlock
	Downsample2DBlock       = graphs.Downsample2DBlock
	Upsample2DBlock         = graphs.Upsample2DBlock

	unetInputBlockConfig   = graphs.UNetInputBlockConfig
	unetOutputBlockConfig  = graphs.UNetOutputBlockConfig
	unetPreResolvedWeights = graphs.UNetWeights
	vaePreResolvedWeights  = graphs.VAEWeights
	clipPreResolvedWeights = graphs.CLIPWeights
)
