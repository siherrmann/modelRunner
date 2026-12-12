// Package graphs holds the diffusion model descriptions and the graph that is
// built from them.
//
// It is the diffusion counterpart of modalities/llm/graphs: the architecture
// lives here, and the runners in the parent package only bind buffers and
// execute. Nothing in this package dispatches a kernel -- it emits ops into a
// ProgramBuilder against a TensorPlanner, and ggraph.Graph runs the result.
//
// The block types below are weight containers, not executable blocks: the
// eager reference implementations of their forward passes stay in the parent
// package, where the VAE's host-path oracle uses them.
package graphs

import (
	"github.com/siherrmann/gpuer/backend"
	ggraph "github.com/siherrmann/gpuer/core/engine/graph"
	"github.com/siherrmann/modelrunner/model"
)

type SelfAttention struct {
	Prefix   string
	NumHeads int
	HeadDim  int
	Weights  model.SelfAttentionWeights
}

type CrossAttention struct {
	Prefix     string
	NumHeads   int
	HeadDim    int
	ContextDim int
	Weights    model.CrossAttentionWeights
}

type FeedForward struct {
	Prefix     string
	Dim        int
	InnerDim   int
	IsGeGLU    bool
	GateWeight backend.DevicePtr
	GateBias   backend.DevicePtr
	OutWeight  backend.DevicePtr
	OutBias    backend.DevicePtr
}

type TransformerBlock struct {
	Prefix     string
	Dim        int
	NumHeads   int
	HeadDim    int
	ContextDim int
	InnerDim   int
	Weights    model.TransformerBlockWeights
}

type ResNet2DBlock struct {
	Prefix      string
	InChannels  int
	OutChannels int
	EmbDim      int
	Weights     model.ResNet2DWeights
}

type SpatialTransformerBlock struct {
	Prefix     string
	Channels   int
	NumHeads   int
	HeadDim    int
	ContextDim int
	Weights    model.SpatialTransformerWeights
}

type Downsample2DBlock struct {
	Prefix   string
	Channels int
	ConvW    backend.DevicePtr
	ConvB    backend.DevicePtr
}

type Upsample2DBlock struct {
	Prefix   string
	Channels int
	ConvW    backend.DevicePtr
	ConvB    backend.DevicePtr
}
type UNetInputBlockConfig struct {
	Index          int
	InChannels     int
	OutChannels    int
	IsDownsample   bool
	HasTransformer bool
}

type UNetOutputBlockConfig struct {
	Index          int
	InChannels     int
	SkipChannels   int
	OutChannels    int
	SkipIndex      int
	IsUpsample     bool
	HasTransformer bool
	// HasResBlock is true for every entry in the hardcoded vanilla-SD1.5
	// defaultOutputBlocks table (preserving existing behavior exactly) but
	// can be false for a checkpoint-discovered block that turns out to be a
	// "bare" upsample stage with no ResNet2D/skip-concat component at all
	// (seen in segmind's distilled tiny-sd) — see discoverOutputBlocks.
	HasResBlock bool
	// UpsampleSubIndex is the literal ".N.conv" sub-module slot the upsample
	// conv lives at (0, 1, or 2). This CANNOT be derived from the block's
	// current HasResBlock/HasTransformer flags: a distilled checkpoint can
	// prune a resnet and/or transformer out of a slot while leaving the
	// upsample conv at its ORIGINAL sub-index from before pruning (segmind's
	// tiny-sd does exactly this — two "bare" upsample-only stages that look
	// structurally identical after pruning end up with the conv at .1 for
	// one and .2 for the other, because one was pruned from
	// resnet+upsample and the other from resnet+transformer+upsample).
	// Guessing this from HasTransformer silently produced an all-zero
	// upsample output (GPUConv2D with a nil/never-resolved weight) that
	// downstream layers propagated as structured-looking noise all the way
	// to the final image — found by comparing per-layer activation stats
	// against a real diffusers reference run. Set once, directly from
	// whichever suffix actually resolves, in discoverOutputBlocks.
	UpsampleSubIndex int
	// TransformerPrefix is the actual weight-name prefix to resolve this
	// block's SpatialTransformer from (its ".1" sub-module) when it differs
	// from the usual "output_blocks.<Index>.1". Some GGUF conversions mix
	// naming conventions: segmind's tiny-sd stores every other tensor under
	// the original CompVis/ldm scheme (output_blocks.N.M...) but happens to
	// store specifically the deepest up-stage's two attention blocks under
	// diffusers' OWN scheme instead (up_blocks.0.attentions.{0,1}...) — a
	// real, verified inconsistency in the checkpoint file, not a naming
	// choice our code can predict from Index alone. Empty means use the
	// default "output_blocks.<Index>.1".
	TransformerPrefix string
}

type UNetWeights struct {
	ConvInW, ConvInB backend.DevicePtr

	TimeEmbed0W, TimeEmbed0B backend.DevicePtr
	TimeEmbed2W, TimeEmbed2B backend.DevicePtr

	InputDownsampleW []backend.DevicePtr
	InputDownsampleB []backend.DevicePtr
	InputResBlocks   []ResNet2DBlock
	InputSTBlocks    []SpatialTransformerBlock

	MidResBlock0 ResNet2DBlock
	MidSTBlock1  SpatialTransformerBlock
	MidResBlock2 ResNet2DBlock

	OutputResBlocks []ResNet2DBlock
	OutputSTBlocks  []SpatialTransformerBlock
	OutputUpsampleW []backend.DevicePtr
	OutputUpsampleB []backend.DevicePtr

	OutNormW, OutNormB backend.DevicePtr
	OutConvW, OutConvB backend.DevicePtr

	// AddEmbed1W/B and AddEmbed2W/B are the SDXL add_embedding MLP
	// (linear_1: AddEmbedIn -> 1280, SiLU, linear_2: 1280 -> 1280) whose output is
	// added to the time embedding. nil for SD 1.5. AddEmbedIn is 2816 for SDXL: the
	// pooled text embedding (1280) followed by six 256-wide time-id embeddings.
	AddEmbed1W, AddEmbed1B backend.DevicePtr
	AddEmbed2W, AddEmbed2B backend.DevicePtr
	AddEmbedIn             int

	// InputBlocks/OutputBlocks are the block configs actually used to build
	// the resolved weights above — checkpoint-discovered when possible (see
	// discoverInputBlocks/discoverOutputBlocks), falling back to
	// defaultInputBlocks/defaultOutputBlocks (vanilla SD1.5 shape) when
	// nothing could be discovered. PredictNoiseDevFloat iterates these, not
	// the package-level defaults, so its forward pass always matches
	// whatever this runner actually resolved weights for.
	InputBlocks  []UNetInputBlockConfig
	OutputBlocks []UNetOutputBlockConfig
}

type VAEWeights struct {
	// PostQuantConvW/B are the 1x1 post_quant_conv; nil when the VAE has none (the
	// 16-channel FLUX VAE), in which case the decoder skips it.
	PostQuantConvW, PostQuantConvB backend.DevicePtr
	// LatentShift, when set, is the per-channel shift_factor added after the
	// 1/scaling_factor rescale: z = latents/scale + shift (FLUX VAE; nil for SD/SDXL).
	LatentShift      backend.DevicePtr
	ConvInW, ConvInB backend.DevicePtr

	MidResBlock1       ResNet2DBlock
	MidNormW, MidNormB backend.DevicePtr
	MidQW, MidQB       backend.DevicePtr
	MidKW, MidKB       backend.DevicePtr
	MidVW, MidVB       backend.DevicePtr
	MidOutW, MidOutB   backend.DevicePtr
	MidResBlock2       ResNet2DBlock

	UpResBlock0 []ResNet2DBlock
	UpResBlock1 []ResNet2DBlock
	UpResBlock2 []ResNet2DBlock
	UpConvW     []backend.DevicePtr
	UpConvB     []backend.DevicePtr

	NormOutW, NormOutB backend.DevicePtr
	ConvOutW, ConvOutB backend.DevicePtr
}

type CLIPWeights struct {
	TokEmb []float32
	PosEmb []float32

	LN1W []backend.DevicePtr
	LN1B []backend.DevicePtr
	QW   []backend.DevicePtr
	QB   []backend.DevicePtr
	KW   []backend.DevicePtr
	KB   []backend.DevicePtr
	VW   []backend.DevicePtr
	VB   []backend.DevicePtr
	OutW []backend.DevicePtr
	OutB []backend.DevicePtr

	LN2W  []backend.DevicePtr
	LN2B  []backend.DevicePtr
	MLP1W []backend.DevicePtr
	MLP1B []backend.DevicePtr
	MLP2W []backend.DevicePtr
	MLP2B []backend.DevicePtr

	FinalNormW, FinalNormB backend.DevicePtr

	// ProjW is the text projection of a CLIPTextModelWithProjection (OpenCLIP
	// bigG): a [ProjDim, hidden] matrix without bias applied to the final-norm
	// output. nil for a plain CLIPTextModel.
	ProjW backend.DevicePtr
}

// ControlHintConv is one convolution of the ControlNet hint-embedding network
// (controlnet_cond_embedding): a 3x3 conv with the given stride, optionally
// followed by SiLU.
type ControlHintConv struct {
	W, B     backend.DevicePtr
	InC      int
	OutC     int
	Stride   int
	Activate bool
}

// ControlNetWeights describes a ControlNet: a copy of the U-Net encoder and
// middle block (Enc, whose output-block fields stay empty), the hint-embedding
// network, and one 1x1 "zero convolution" per skip connection plus one for the
// middle block output.
type ControlNetWeights struct {
	// Enc carries conv_in, the time embedding, the input blocks and the middle
	// block. Output blocks and the final norm/conv are not used.
	Enc *UNetWeights
	// Hint is the hint-embedding network, applied to the control image at full
	// resolution; its output (320 channels at latent resolution) is added to the
	// conv_in output.
	Hint []ControlHintConv
	// ZeroW/ZeroB hold one 1x1 conv per skip connection (len == 1 + the number of
	// input blocks); ZeroC the matching channel counts.
	ZeroW, ZeroB []backend.DevicePtr
	ZeroC        []int
	// MidW/MidB is the 1x1 conv on the middle block output (1280 channels).
	MidW, MidB backend.DevicePtr
}

// ControlResiduals are the ControlNet outputs, already scaled by the
// conditioning scale, in the graph: Down[i] is added to the i-th U-Net skip
// connection and Mid to the middle block output.
type ControlResiduals struct {
	Down []ggraph.TensorID
	Mid  ggraph.TensorID
}
