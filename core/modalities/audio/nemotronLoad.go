package audio

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/siherrmann/gpuer"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/formats/resolver"
	"github.com/siherrmann/modelrunner/model"
)

// TODO: add comment
func PeekAudioSpec(modelPath string) *model.ModelSpec {
	if modelPath == "" {
		return model.PresetNemotronSpeech()
	}
	reader, err := gguf.ParseFileWithDirectDisk(modelPath, false)
	if err != nil || reader == nil {
		return model.PresetNemotronSpeech()
	}
	defer reader.Close()
	return detectAudioSpec(reader)
}

// TODO: add comment
func PeekMelFilterbank(modelPath string, nMels, numBins int) [][]float32 {
	if modelPath == "" || nMels <= 0 || numBins <= 0 {
		return nil
	}
	reader, err := gguf.ParseFileWithDirectDisk(modelPath, false)
	if err != nil || reader == nil {
		return nil
	}
	defer reader.Close()

	flat, err := reader.GetTensorFloat32("preprocessor.fb")
	if err != nil || len(flat) != nMels*numBins {
		return nil
	}
	fb := make([][]float32, nMels)
	for m := 0; m < nMels; m++ {
		fb[m] = flat[m*numBins : (m+1)*numBins]
	}
	return fb
}

// TODO: add comment
func PeekMelWindow(modelPath string, winLength int) []float32 {
	if modelPath == "" || winLength <= 0 {
		return nil
	}
	reader, err := gguf.ParseFileWithDirectDisk(modelPath, false)
	if err != nil || reader == nil {
		return nil
	}
	defer reader.Close()

	flat, err := reader.GetTensorFloat32("preprocessor.window")
	if err != nil || len(flat) != winLength {
		return nil
	}
	return flat
}

// Preprocessor is the part of a checkpoint's NeMo preprocessor config the log-mel front end follows.
type Preprocessor struct {
	// Normalize is normalize="per_feature" (false: "NA").
	Normalize bool
	// Preemphasis is preemph.
	Preemphasis float32
	// WindowPeriodic is the Hann window's periodic flag.
	WindowPeriodic bool
}

// PeekPreprocessor reads the preprocessor config of the checkpoint at modelPath
// (asr.preprocessor.normalize, .preemph, .hann_periodic). A key the checkpoint
// does not carry keeps NeMo FilterbankFeatures' default (per_feature, 0.97, a
// symmetric window): parakeet-ctc's GGUF stores no preprocessor keys because
// its model uses exactly those defaults.
func PeekPreprocessor(modelPath string) Preprocessor {
	p := Preprocessor{Normalize: true, Preemphasis: 0.97}
	if modelPath == "" {
		return p
	}
	reader, err := gguf.ParseFileWithDirectDisk(modelPath, false)
	if err != nil || reader == nil {
		return p
	}
	defer reader.Close()
	if v, ok := reader.GetMetadataString("asr.preprocessor.normalize"); ok {
		p.Normalize = !strings.EqualFold(strings.TrimSpace(v), "NA")
	}
	if v, ok := reader.GetMetadataFloat32("asr.preprocessor.preemph"); ok {
		p.Preemphasis = v
	}
	if v, ok := reader.GetMetadataBool("asr.preprocessor.hann_periodic"); ok {
		p.WindowPeriodic = v
	}
	return p
}

// TODO: add comment
func detectAudioSpec(reader *gguf.Reader) *model.ModelSpec {
	if reader == nil {
		return model.PresetNemotronSpeech()
	}
	meta := map[string]string{}
	for _, key := range []string{"general.architecture", "architecture", "general.name", "asr.head_type"} {
		if v, ok := reader.GetMetadataString(key); ok {
			meta[key] = v
		}
	}
	spec, err := model.InferFromMetadata(meta)
	if err != nil {
		return model.PresetNemotronSpeech()
	}
	return spec
}

// TODO: add comment
func parsePromptDictionary(reader *gguf.Reader) map[string]int {
	entries, ok := reader.GetMetadataStringSlice("asr.rnnt.prompt_dictionary")
	if !ok || len(entries) == 0 {
		return nil
	}
	dict := make(map[string]int, len(entries))
	for _, e := range entries {
		parts := strings.SplitN(e, ":", 2)
		if len(parts) != 2 {
			continue
		}
		id, err := strconv.Atoi(parts[1])
		if err != nil {
			continue
		}
		dict[parts[0]] = id
	}
	return dict
}

// TODO: add comment
func (r *AudioModelRunner) loadRNNTWeights(reader *gguf.Reader) error {
	res := resolver.NewResolver(reader)
	loader := core.NewWeightManager(&core.BaseModelRunner{Gpuer: &gpuer.Gpuer{Driver: r.Driver, Engine: r.Engine}}, reader, res)

	if tokens, ok := reader.GetMetadataStringSlice("asr.tokenizer.vocab"); ok && len(tokens) > 0 {
		r.Vocab = tokens
		if r.Spec != nil && r.Spec.Audio != nil {
			r.Spec.Audio.VocabSize = len(tokens) + 1
			r.Spec.Audio.BlankID = len(tokens)
		}
	}

	r.PromptDictionary = parsePromptDictionary(reader)

	w := &NemotronRNNTWeights{}

	w.Subsampling.Conv0W, w.Subsampling.Conv0B = loader.ResolveOptionalLinear("encoder.pre_encode.conv.0")
	w.Subsampling.Conv2W, w.Subsampling.Conv2B = loader.ResolveOptionalLinear("encoder.pre_encode.conv.2")
	w.Subsampling.Conv3W, w.Subsampling.Conv3B = loader.ResolveOptionalLinear("encoder.pre_encode.conv.3")
	w.Subsampling.Conv5W, w.Subsampling.Conv5B = loader.ResolveOptionalLinear("encoder.pre_encode.conv.5")
	w.Subsampling.Conv6W, w.Subsampling.Conv6B = loader.ResolveOptionalLinear("encoder.pre_encode.conv.6")
	w.Subsampling.OutW, w.Subsampling.OutB = loader.ResolveOptionalMatMul("encoder.pre_encode.out")

	w.PosEncPE = loader.GetOptionalGPUWeight("encoder.pos_enc.pe")
	w.MelFilterbank = loader.GetOptionalGPUWeight("preprocessor.fb")

	numLayers := r.Spec.Audio.EncoderLayers
	if numLayers <= 0 {
		numLayers = 24
	}
	w.Layers = make([]NemotronEncoderLayer, numLayers)
	for i := 0; i < numLayers; i++ {
		p := fmt.Sprintf("encoder.layers.%d", i)
		var l NemotronEncoderLayer

		l.FFN1NormW, l.FFN1NormB = loader.ResolveOptionalNorm(p + ".norm_feed_forward1")
		l.FFN1W1, l.FFN1B1 = loader.ResolveOptionalMatMul(p + ".feed_forward1.linear1")
		l.FFN1W2, l.FFN1B2 = loader.ResolveOptionalMatMul(p + ".feed_forward1.linear2")

		l.AttnNormW, l.AttnNormB = loader.ResolveOptionalNorm(p + ".norm_self_att")
		l.Wq, l.Bq = loader.ResolveOptionalMatMul(p + ".self_attn.linear_q")
		l.Wk, l.Bk = loader.ResolveOptionalMatMul(p + ".self_attn.linear_k")
		l.Wv, l.Bv = loader.ResolveOptionalMatMul(p + ".self_attn.linear_v")
		l.Wo, l.Bo = loader.ResolveOptionalMatMul(p + ".self_attn.linear_out")
		l.LinearPosW = loader.GetOptionalFormattedWeight(p+".self_attn.linear_pos.weight", core.ClassMatMul)
		l.PosBiasU = loader.GetOptionalGPUWeight(p + ".self_attn.pos_bias_u")
		l.PosBiasV = loader.GetOptionalGPUWeight(p + ".self_attn.pos_bias_v")

		l.ConvNormW, l.ConvNormB = loader.ResolveOptionalNorm(p + ".norm_conv")
		l.ConvPoint1W = loader.GetOptionalFormattedWeight(p+".conv.pointwise_conv1.weight", core.ClassMatMul)
		l.ConvDepthW = loader.GetOptionalGPUWeight(p + ".conv.depthwise_conv.weight")
		l.ConvBNW, l.ConvBNB = loader.ResolveOptionalNorm(p + ".conv.batch_norm")
		l.ConvPoint2W = loader.GetOptionalFormattedWeight(p+".conv.pointwise_conv2.weight", core.ClassMatMul)

		l.FFN2NormW, l.FFN2NormB = loader.ResolveOptionalNorm(p + ".norm_feed_forward2")
		l.FFN2W1, l.FFN2B1 = loader.ResolveOptionalMatMul(p + ".feed_forward2.linear1")
		l.FFN2W2, l.FFN2B2 = loader.ResolveOptionalMatMul(p + ".feed_forward2.linear2")

		l.FinalNormW, l.FinalNormB = loader.ResolveOptionalNorm(p + ".norm_out")

		w.Layers[i] = l
	}

	w.Prompt.Kernel0W, w.Prompt.Kernel0B = loader.ResolveOptionalMatMul("prompt_kernel.0")
	w.Prompt.Kernel2W, w.Prompt.Kernel2B = loader.ResolveOptionalMatMul("prompt_kernel.2")

	w.Predictor.EmbedW = loader.GetOptionalGPUWeight("decoder.prediction.embed.weight")
	for i := 0; i < 2; i++ {
		w.Predictor.IHWeight[i] = loader.GetOptionalGPUWeight(fmt.Sprintf("decoder.prediction.dec_rnn.lstm.ih_l%d.weight", i))
		w.Predictor.IHBias[i] = loader.GetOptionalGPUWeight(fmt.Sprintf("decoder.prediction.dec_rnn.lstm.ih_l%d.bias", i))
		w.Predictor.HHWeight[i] = loader.GetOptionalGPUWeight(fmt.Sprintf("decoder.prediction.dec_rnn.lstm.hh_l%d.weight", i))
		w.Predictor.HHBias[i] = loader.GetOptionalGPUWeight(fmt.Sprintf("decoder.prediction.dec_rnn.lstm.hh_l%d.bias", i))
	}

	w.Joint.EncW, w.Joint.EncB = loader.ResolveOptionalMatMul("joint.enc")
	w.Joint.PredW, w.Joint.PredB = loader.ResolveOptionalMatMul("joint.pred")
	w.Joint.OutW, w.Joint.OutB = loader.ResolveOptionalMatMul("joint.joint_net.2")

	r.RNNT = w
	return nil
}
