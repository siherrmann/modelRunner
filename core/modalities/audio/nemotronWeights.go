package audio

import "github.com/siherrmann/gpuer/backend"

// This file holds the weight containers for nvidia/nemotron-3.5-asr-streaming-0.6b
// ("FastConformer-CacheAware-RNNT with Prompt"), a genuinely different
// architecture from the FastConformer-CTC model AudioModelRunner otherwise
// loads (model.FastConformerWeights / FastConformerBlock in dispatch.go):
// real Transformer-XL relative-position self-attention (linear_pos +
// pos_bias_u/v, not the CTC model's bespoke bucketed scheme), a real
// GLU-gated causal conv module, 2D-strided ("dw_striding") subsampling, a
// language-ID prompt fusion step, and an RNN-Transducer predictor+joint
// decoder instead of a linear CTC head. Every tensor name and shape below
// was cross-checked against the real published GGUF
// (nvidia/nemotron-3.5-asr-streaming-0.6b, q8_0) rather than assumed --
// see nemotronLoad.go's doc comment for how to reproduce that inspection.
//
// GGUF stores every weight matrix in the same row-major [outDim, inDim]
// layout PyTorch's nn.Linear.weight uses (ggml's ne[] dims are printed
// innermost-first, i.e. reversed from that, but the underlying bytes are
// identical) -- exactly what the transB=true matrix products
// throughout this codebase already assume for every other model's weights.

// NemotronEncoderLayer holds one Cache-Aware FastConformer block's weights:
// FFN1 (macaron, half-residual) -> RelPositionMultiHeadAttention -> GLU
// causal conv module -> FFN2 (macaron, half-residual) -> final LayerNorm.
// asr.encoder.use_bias=false in the checkpoint's own metadata: none of
// FFN1/FFN2/the attention QKVO projections/the two pointwise convs carry a
// bias tensor, only the LayerNorms do -- fields left nil are precisely
// those linear projections, not a loading bug.
type NemotronEncoderLayer struct {
	FFN1NormW, FFN1NormB backend.DevicePtr
	FFN1W1, FFN1B1       backend.DevicePtr // [dim -> 4*dim], no bias in this checkpoint
	FFN1W2, FFN1B2       backend.DevicePtr // [4*dim -> dim], no bias in this checkpoint

	AttnNormW, AttnNormB backend.DevicePtr
	Wq, Bq               backend.DevicePtr
	Wk, Bk               backend.DevicePtr
	Wv, Bv               backend.DevicePtr
	Wo, Bo               backend.DevicePtr // self_attn.linear_out
	LinearPosW           backend.DevicePtr // self_attn.linear_pos, projects the shared relative pos_enc table
	PosBiasU, PosBiasV   backend.DevicePtr // [numHeads, headDim], Transformer-XL content/position bias

	ConvNormW, ConvNormB backend.DevicePtr // norm_conv (pre-conv LayerNorm)
	ConvPoint1W          backend.DevicePtr // [dim -> 2*dim] (GLU doubles the width, split+gated below)
	ConvDepthW           backend.DevicePtr // [dim, 1, kernelSize] grouped/depthwise conv weight
	ConvBNW, ConvBNB     backend.DevicePtr // "conv.batch_norm" tensor names, but asr.encoder.conv_norm=layer_norm -- applied as LayerNorm, not BatchNorm1D (see nemotronConvModule.go)
	ConvPoint2W          backend.DevicePtr // [dim -> dim]

	FFN2NormW, FFN2NormB backend.DevicePtr
	FFN2W1, FFN2B1       backend.DevicePtr
	FFN2W2, FFN2B2       backend.DevicePtr

	FinalNormW, FinalNormB backend.DevicePtr // norm_out
}

// NemotronSubsamplingWeights is the 8x "dw_striding" front end: a regular
// stride-2 3x3 conv, then two (depthwise stride-2 3x3 + pointwise 1x1)
// stages, each followed by ReLU, then a flatten+Linear projection into the
// encoder's model dimension. See nemotronSubsampling.go for the exact
// padding/length arithmetic (cross-checked against the checkpoint's own
// pre_encode.out.weight input width).
type NemotronSubsamplingWeights struct {
	Conv0W, Conv0B backend.DevicePtr // regular conv: in=1, out=convChannels, k=3x3, stride=2, pad=1
	Conv2W, Conv2B backend.DevicePtr // depthwise conv: convChannels, k=3x3, stride=2, pad=1, groups=convChannels
	Conv3W, Conv3B backend.DevicePtr // pointwise conv: convChannels -> convChannels, k=1x1
	Conv5W, Conv5B backend.DevicePtr // depthwise conv (2nd stage)
	Conv6W, Conv6B backend.DevicePtr // pointwise conv (2nd stage)
	OutW, OutB     backend.DevicePtr // Linear: convChannels*freqOut -> encoderDim
}

// NemotronPredictorWeights is the RNNT prediction network: a token
// embedding table feeding a 2-layer (non-bidirectional) LSTM, run one
// emitted token at a time during greedy decoding.
type NemotronPredictorWeights struct {
	EmbedW backend.DevicePtr // [vocabSize, predHidden]

	IHWeight [2]backend.DevicePtr // per layer: [4*predHidden, predHidden] (layer 0's "input size" is predHidden == embed dim)
	IHBias   [2]backend.DevicePtr
	HHWeight [2]backend.DevicePtr // [4*predHidden, predHidden]
	HHBias   [2]backend.DevicePtr
}

// NemotronJointWeights is the RNNT joint network: separate linear
// projections of the (already prompt-fused) encoder frame and the
// predictor's hidden state into a shared joint_dim, summed, activated, and
// projected to vocabulary logits.
type NemotronJointWeights struct {
	EncW, EncB   backend.DevicePtr // [encoderDim -> jointDim]
	PredW, PredB backend.DevicePtr // [predHidden -> jointDim]
	OutW, OutB   backend.DevicePtr // [jointDim -> vocabSize], includes the blank id
}

// NemotronPromptWeights implements the README's "Projection layer maps the
// fused features to the RNNT decoder": concat(acoustic[encoderDim],
// languageOneHot[numPrompts]) -> Linear -> ReLU -> Linear -> encoderDim.
type NemotronPromptWeights struct {
	Kernel0W, Kernel0B backend.DevicePtr // [encoderDim+numPrompts -> intermediateSize]
	Kernel2W, Kernel2B backend.DevicePtr // [intermediateSize -> encoderDim]
}

// NemotronRNNTWeights bundles every weight group above plus the shared
// relative-position table and mel filterbank, everything AudioModelRunner
// needs for the "rnnt" head type (Spec.Audio.HeadType == "rnnt").
type NemotronRNNTWeights struct {
	Subsampling   NemotronSubsamplingWeights
	PosEncPE      backend.DevicePtr // [maxLen*2-1, encoderDim] precomputed sinusoidal table, sliced per forward call
	Layers        []NemotronEncoderLayer
	Prompt        NemotronPromptWeights
	Predictor     NemotronPredictorWeights
	Joint         NemotronJointWeights
	MelFilterbank backend.DevicePtr // preprocessor.fb, [numMelBins, nFFT/2+1]
}
