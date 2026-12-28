package audio

import (
	"context"
	"errors"
	"fmt"
	"math"
	"reflect"
	"strings"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/formats/resolver"
	"github.com/siherrmann/modelrunner/model"
)

// ErrNoGPUBackend is returned by AudioModelRunner.Run when the runner has no
// GPU driver or math engine, i.e. no model could be loaded.
var ErrNoGPUBackend = errors.New("audio: no GPU driver or math engine available, no model is loaded")

// AudioModelRunner executes end-to-end Speech-to-Text (ASR) model inference on GPU VRAM.
// Supports FastConformer, Nemotron, Canary, Parakeet, and CTC models.
type AudioModelRunner struct {
	Driver           backend.GPUDriver
	Engine           backend.MathEngine
	Stream           backend.Stream
	Spec             *model.ModelSpec
	Vocab            []string
	SubsamplingW1    backend.DevicePtr
	SubsamplingB1    backend.DevicePtr
	SubsamplingW2    backend.DevicePtr
	SubsamplingDwB2  backend.DevicePtr // encoder.pre.conv.2's OWN bias -- the depthwise stage's, not conv.3's pointwise SubsamplingB2
	SubsamplingPW2   backend.DevicePtr
	SubsamplingB2    backend.DevicePtr
	SubsamplingW3    backend.DevicePtr
	SubsamplingDwB3  backend.DevicePtr // encoder.pre.conv.5's OWN bias, mirroring SubsamplingDwB2
	SubsamplingPW3   backend.DevicePtr
	SubsamplingB3    backend.DevicePtr
	SubsamplingProj  backend.DevicePtr
	SubsamplingProjB backend.DevicePtr
	Blocks           []model.FastConformerWeights
	CTCDecoderW      backend.DevicePtr
	CTCDecoderB      backend.DevicePtr

	// RNNT holds the Nemotron 3.5 ASR Streaming weight set, populated
	// instead of the fields above when Spec.Audio.HeadType == "rnnt" (see
	// loadRNNTWeights in nemotronLoad.go and Run's dispatch in
	// nemotronRunner.go). nil for a "ctc" checkpoint.
	RNNT *NemotronRNNTWeights

	// PromptDictionary maps a locale string (e.g. "en-US", "fr") to the
	// RNNT model's language-ID prompt ID, read from the checkpoint's own
	// asr.rnnt.prompt_dictionary metadata. nil for a "ctc" checkpoint.
	PromptDictionary map[string]int
}

// TODO: add comment
func NewAudioModelRunner(driver backend.GPUDriver, engine backend.MathEngine, stream backend.Stream, spec *model.ModelSpec, modelPath string) *AudioModelRunner {
	var reader *gguf.Reader
	if modelPath != "" {
		if r, err := gguf.ParseFileWithDirectDisk(modelPath, false); err == nil && r != nil {
			reader = r
		}
	}
	if spec == nil {
		spec = detectAudioSpec(reader)
	}
	runner := &AudioModelRunner{
		Driver: driver,
		Engine: engine,
		Stream: stream,
		Spec:   spec,
		Vocab:  make([]string, spec.Audio.VocabSize),
	}
	runner.initDefaultVocab()
	if reader != nil && driver != nil {
		runner.loadModelWeights(reader)
	}
	// loadModelWeights copies every tensor into device memory, so the reader
	// (and its file mapping, which locks the file on Windows) is not needed
	// any more.
	if reader != nil {
		_ = reader.Close()
	}
	return runner
}

func (r *AudioModelRunner) loadModelWeights(reader *gguf.Reader) {
	if reader == nil {
		return
	}

	baseRunner := &core.BaseModelRunner{
		Platform: gpuer.PLATFORM_AUTO,
		Gpuer:    &gpuer.Gpuer{Driver: r.Driver, Engine: r.Engine},
	}

	if r.Spec != nil && r.Spec.Audio != nil && r.Spec.Audio.HeadType == "rnnt" {
		_ = r.loadRNNTWeights(reader)
		return
	}

	if tokens, ok := reader.GetMetadataStringSlice("tokenizer.ggml.tokens"); ok && len(tokens) > 0 {
		r.Vocab = tokens
		if r.Spec != nil && r.Spec.Audio != nil {
			r.Spec.Audio.VocabSize = len(tokens)
		}
	} else if tokens, ok := reader.GetMetadataStringSlice("canary_ctc.vocab"); ok && len(tokens) > 0 {
		r.Vocab = tokens
	}

	allTensors := reader.Tensors()
	maxLayer := -1
	for name, info := range allTensors {
		if strings.HasPrefix(name, "encoder.layers.") {
			var layerIdx int
			if n, err := fmt.Sscanf(name, "encoder.layers.%d.", &layerIdx); err == nil && n == 1 {
				if layerIdx > maxLayer {
					maxLayer = layerIdx
				}
			}
		}
		if name == "ctc.weight" || name == "ctc.decoder.weight" || name == "decoder.weight" {
			if len(info.Dims) >= 2 {
				encDim := intconv.To[int](info.Dims[0])
				vSize := intconv.To[int](info.Dims[1])
				if r.Spec != nil && r.Spec.Audio != nil {
					r.Spec.Audio.EncoderDim = encDim
					r.Spec.Audio.VocabSize = vSize
					r.Spec.Audio.BlankID = vSize - 1
				}
				if len(r.Vocab) < vSize {
					for len(r.Vocab) < vSize-1 {
						r.Vocab = append(r.Vocab, fmt.Sprintf("<tok_%d>", len(r.Vocab)))
					}
					r.Vocab = append(r.Vocab, "<blank>")
				}
			}
		}
	}

	res := resolver.NewResolver(reader)
	loader := core.NewWeightManager(baseRunner, reader, res)

	r.SubsamplingW1 = loader.GetOptionalGPUWeight("encoder.pre.conv.0.weight")
	if r.SubsamplingW1 == nil {
		r.SubsamplingW1 = loader.GetOptionalGPUWeight("encoder.subsampling.conv1.weight")
	}
	r.SubsamplingB1 = loader.GetOptionalGPUWeight("encoder.pre.conv.0.bias")
	if r.SubsamplingB1 == nil {
		r.SubsamplingB1 = loader.GetOptionalGPUWeight("encoder.subsampling.conv1.bias")
	}

	r.SubsamplingW2 = loader.GetOptionalGPUWeight("encoder.pre.conv.2.weight")
	if r.SubsamplingW2 == nil {
		r.SubsamplingW2 = loader.GetOptionalGPUWeight("encoder.subsampling.conv2.weight")
	}
	r.SubsamplingDwB2 = loader.GetOptionalGPUWeight("encoder.pre.conv.2.bias")
	r.SubsamplingPW2 = loader.GetOptionalGPUWeight("encoder.pre.conv.3.weight")
	r.SubsamplingB2 = loader.GetOptionalGPUWeight("encoder.pre.conv.3.bias")
	if r.SubsamplingB2 == nil {
		r.SubsamplingB2 = loader.GetOptionalGPUWeight("encoder.subsampling.conv2.bias")
	}

	r.SubsamplingW3 = loader.GetOptionalGPUWeight("encoder.pre.conv.5.weight")
	if r.SubsamplingW3 == nil {
		r.SubsamplingW3 = loader.GetOptionalGPUWeight("encoder.subsampling.conv3.weight")
	}
	r.SubsamplingDwB3 = loader.GetOptionalGPUWeight("encoder.pre.conv.5.bias")
	r.SubsamplingPW3 = loader.GetOptionalGPUWeight("encoder.pre.conv.6.weight")
	r.SubsamplingB3 = loader.GetOptionalGPUWeight("encoder.pre.conv.6.bias")
	if r.SubsamplingB3 == nil {
		r.SubsamplingB3 = loader.GetOptionalGPUWeight("encoder.subsampling.conv3.bias")
	}

	r.SubsamplingProj = loader.GetOptionalGPUWeight("encoder.pre.out.weight")
	r.SubsamplingProjB = loader.GetOptionalGPUWeight("encoder.pre.out.bias")

	r.CTCDecoderW = loader.GetOptionalGPUWeight("ctc.weight")
	if r.CTCDecoderW == nil {
		r.CTCDecoderW = loader.GetOptionalGPUWeight("decoder.decoder_layers.0.weight")
	}
	if r.CTCDecoderW == nil {
		r.CTCDecoderW = loader.GetOptionalGPUWeight("ctc.decoder.weight")
	}
	if r.CTCDecoderW == nil {
		r.CTCDecoderW = loader.GetOptionalGPUWeight("decoder.weight")
	}

	r.CTCDecoderB = loader.GetOptionalGPUWeight("ctc.bias")
	if r.CTCDecoderB == nil {
		r.CTCDecoderB = loader.GetOptionalGPUWeight("decoder.decoder_layers.0.bias")
	}
	if r.CTCDecoderB == nil {
		r.CTCDecoderB = loader.GetOptionalGPUWeight("ctc.decoder.bias")
	}
	if r.CTCDecoderB == nil {
		r.CTCDecoderB = loader.GetOptionalGPUWeight("decoder.bias")
	}

	numLayers := maxLayer + 1
	if numLayers <= 0 {
		numLayers = 24
	}
	if r.Spec != nil && r.Spec.Audio != nil {
		r.Spec.Audio.EncoderLayers = numLayers
	}

	r.Blocks = make([]model.FastConformerWeights, numLayers)
	for i := 0; i < numLayers; i++ {
		prefix := fmt.Sprintf("encoder.layers.%d", i)
		var w model.FastConformerWeights

		w.FFN1NormGamma, w.FFN1NormBeta = loader.ResolveOptionalNorm(prefix + ".norm_ff1")
		w.FFN1W1, w.FFN1B1 = loader.ResolveOptionalLinear(prefix + ".ff1.linear1")
		w.FFN1W2, w.FFN1B2 = loader.ResolveOptionalLinear(prefix + ".ff1.linear2")

		w.AttnNormGamma, w.AttnNormBeta = loader.ResolveOptionalNorm(prefix + ".norm_self_attn")
		if w.AttnNormGamma == nil {
			w.AttnNormGamma, w.AttnNormBeta = loader.ResolveOptionalNorm(prefix + ".norm_attn")
		}
		w.Wq, w.Bq = loader.ResolveOptionalLinear(prefix + ".attn.q")
		w.Wk, w.Bk = loader.ResolveOptionalLinear(prefix + ".attn.k")
		w.Wv, w.Bv = loader.ResolveOptionalLinear(prefix + ".attn.v")
		w.Wo, w.Bo = loader.ResolveOptionalLinear(prefix + ".attn.out")
		w.PosBiasU = loader.GetOptionalGPUWeight(prefix + ".attn.pos_bias_u")
		w.PosBiasV = loader.GetOptionalGPUWeight(prefix + ".attn.pos_bias_v")
		w.PosWeight = loader.GetOptionalGPUWeight(prefix + ".attn.pos.weight")

		w.ConvNormGamma, w.ConvNormBeta = loader.ResolveOptionalNorm(prefix + ".norm_conv")
		w.ConvBNGamma = loader.GetOptionalGPUWeight(prefix + ".conv.bn.weight")
		w.ConvBNBeta = loader.GetOptionalGPUWeight(prefix + ".conv.bn.bias")
		w.ConvBNMean = loader.GetOptionalGPUWeight(prefix + ".conv.bn.running_mean")
		w.ConvBNVar = loader.GetOptionalGPUWeight(prefix + ".conv.bn.running_var")
		w.ConvPoint1W, w.ConvPoint1B = loader.ResolveOptionalConv2D(prefix + ".conv.pw1")
		w.ConvDepthW, w.ConvDepthB = loader.ResolveOptionalConv2D(prefix + ".conv.dw")
		w.ConvPoint2W, w.ConvPoint2B = loader.ResolveOptionalConv2D(prefix + ".conv.pw2")

		w.FFN2NormGamma, w.FFN2NormBeta = loader.ResolveOptionalNorm(prefix + ".norm_ff2")
		w.FFN2W1, w.FFN2B1 = loader.ResolveOptionalLinear(prefix + ".ff2.linear1")
		w.FFN2W2, w.FFN2B2 = loader.ResolveOptionalLinear(prefix + ".ff2.linear2")

		w.FinalNormGamma, w.FinalNormBeta = loader.ResolveOptionalNorm(prefix + ".norm_out")

		r.Blocks[i] = w
	}
}

func (r *AudioModelRunner) initDefaultVocab() {
	if r.Spec == nil || r.Spec.Audio == nil {
		return
	}
	vocabSize := r.Spec.Audio.VocabSize
	if len(r.Vocab) != vocabSize {
		r.Vocab = make([]string, vocabSize)
	}
	chars := " abcdefghijklmnopqrstuvwxyz'.,-!?"
	for i := 0; i < vocabSize; i++ {
		if i < len(chars) {
			r.Vocab[i] = string(chars[i])
		} else if i == r.Spec.Audio.BlankID {
			r.Vocab[i] = "<blank>"
		} else {
			r.Vocab[i] = fmt.Sprintf("<tok_%d>", i)
		}
	}
}

// TODO: add comment
func (r *AudioModelRunner) Run(ctx context.Context, melFeatures [][]float32, language ...string) (string, error) {
	if len(melFeatures) == 0 || len(melFeatures[0]) == 0 {
		return "", fmt.Errorf("empty melFeatures input")
	}

	nMels := len(melFeatures)
	numFrames := len(melFeatures[0])

	if r.Driver == nil || r.Engine == nil {
		return "", ErrNoGPUBackend
	}

	if r.Spec != nil && r.Spec.Audio != nil && r.Spec.Audio.HeadType == "rnnt" {
		lang := ""
		if len(language) > 0 {
			lang = language[0]
		}
		return r.runRNNT(ctx, melFeatures, lang)
	}

	gpuCtx := core.GPUContext{
		Driver:  r.Driver,
		Stream:  r.Stream,
		Weights: core.NewWeightManagerWithProvider(&core.BaseModelRunner{Gpuer: &gpuer.Gpuer{Driver: r.Driver, Engine: r.Engine}}, nil, nil),
	}

	flatMel := make([]float32, nMels*numFrames)
	for f := 0; f < numFrames; f++ {
		for m := 0; m < nMels; m++ {
			flatMel[f*nMels+m] = melFeatures[m][f]
		}
	}
	ids, err := r.runCTC(gpuCtx, flatMel, nMels, numFrames)
	if err != nil {
		return "", err
	}
	return CTCDecodeIDs(ids, r.Vocab, r.Spec.Audio.BlankID), nil
}

// ctcShape resolves the model dimensions the CTC program is built for.
func (r *AudioModelRunner) ctcShape() (encoderDim, channels, numBlocks, numHeads, convKernelSize, vocabSize int) {
	encoderDim = r.Spec.Audio.EncoderDim
	if encoderDim <= 0 {
		encoderDim = 512
	}
	channels = 256
	if r.SubsamplingW1 != nil {
		if n := r.SubsamplingW1.Size() / (3 * 3 * 4); n > 0 {
			channels = int(n)
		}
	}
	numBlocks = r.Spec.Audio.EncoderLayers
	if numBlocks <= 0 {
		numBlocks = len(r.Blocks)
	}
	if numBlocks == 0 {
		numBlocks = 1
	}
	numHeads = r.Spec.Audio.NumHeads
	if numHeads <= 0 {
		numHeads = 8
	}
	convKernelSize = r.Spec.Audio.ConvKernelSize
	if convKernelSize <= 0 {
		convKernelSize = 9
	}
	vocabSize = r.Spec.Audio.VocabSize
	if vocabSize <= 0 {
		vocabSize = len(r.Vocab)
	}
	return
}

// runCTC runs the FastConformer-CTC model over the mel frames (flat [numFrames, nMels]) as ONE compiled program per frame count
// (stem, scale, encoder blocks, CTC head, argmax) and returns the greedy CTC ids of every encoder frame.
func (r *AudioModelRunner) runCTC(gpuCtx core.GPUContext, flatMel []float32, nMels, numFrames int) ([]int32, error) {
	encoderDim, channels, numBlocks, numHeads, convKernelSize, vocabSize := r.ctcShape()
	subLen := ctcFrameCount(numFrames)
	c, err := compiled(gpuCtx, r, "ctc", []int{numFrames, nMels, encoderDim, channels, numBlocks, numHeads, convKernelSize, vocabSize}, func(rc *rec) (*cprog, error) {
		dMel, err := rc.alloc(int64(len(flatMel) * 4))
		if err != nil {
			return nil, err
		}
		dSub, n, err := recFastConformerSubsampling(rc, dMel,
			r.SubsamplingW1, r.SubsamplingB1,
			r.SubsamplingW2, r.SubsamplingDwB2, r.SubsamplingPW2, r.SubsamplingB2,
			r.SubsamplingW3, r.SubsamplingDwB3, r.SubsamplingPW3, r.SubsamplingB3,
			r.SubsamplingProj, r.SubsamplingProjB,
			nMels, numFrames, channels, encoderDim)
		if err != nil {
			return nil, fmt.Errorf("subsampling stem failed: %w", err)
		}
		if n != subLen {
			return nil, fmt.Errorf("subsampling produced %d frames, expected %d", n, subLen)
		}
		rc.b.Scale(dSub, dSub, subLen*encoderDim, float32(math.Sqrt(float64(encoderDim))))
		dCur := dSub
		for b := 0; b < numBlocks; b++ {
			var weights model.FastConformerWeights
			if b < len(r.Blocks) {
				weights = r.Blocks[b]
			}
			dNext, err := recFastConformerBlock(rc, dCur, weights, encoderDim, numHeads, subLen, convKernelSize, b, 1e-5)
			if err != nil {
				return nil, fmt.Errorf("encoder block %d failed: %w", b, err)
			}
			rc.free(dCur)
			dCur = dNext
		}
		dLogits, err := rc.matMul(dCur, r.CTCDecoderW, subLen, vocabSize, encoderDim, false, true)
		if err != nil {
			return nil, fmt.Errorf("CTC head failed: %w", err)
		}
		rc.b.BiasAdd(dLogits, r.CTCDecoderB, dLogits, subLen, vocabSize)
		dIDs, err := recArgMax(rc, dLogits, subLen, vocabSize)
		if err != nil {
			return nil, fmt.Errorf("CTC argmax failed: %w", err)
		}
		return rc.finish([]backend.DevicePtr{dMel}, []backend.DevicePtr{dIDs})
	})
	if err != nil {
		return nil, err
	}
	dMel, err := backend.AllocSlice(gpuCtx.Driver, flatMel)
	if err != nil {
		return nil, fmt.Errorf("failed to upload mel features: %w", err)
	}
	defer func() { _ = gpuCtx.Driver.Free(dMel) }()
	if err := c.launch(gpuCtx, dMel); err != nil {
		return nil, err
	}
	return c.readInt32(gpuCtx, 0, subLen)
}

// ctcFrameCount is the number of encoder frames the 8x CTC stem produces for numFrames mel frames.
func ctcFrameCount(numFrames int) int {
	n := numFrames
	for i := 0; i < 3; i++ {
		n = (n+2-3)/2 + 1
	}
	return n
}

// Close releases every device buffer the runner loaded: the CTC stem, encoder
// blocks and decoder head as well as the RNNT weight set. A buffer referenced
// from several fields is freed once, and all fields are cleared so a second
// Close is a no-op.
func (r *AudioModelRunner) Close() error {
	if r.Driver == nil {
		return nil
	}
	var firstErr error
	releasePrograms(r)
	if r.RNNT != nil {
		releasePrograms(r.RNNT)
		releasePrograms(&r.RNNT.Predictor)
		releasePrograms(&r.RNNT.Joint)
		releasePrograms(&r.RNNT.Subsampling)
	}
	if r.RNNT != nil {
		firstErr = releasePredictorPacked(r.Driver, &r.RNNT.Predictor)
	}
	seen := map[backend.DevicePtr]struct{}{}
	collectDevicePtrs(reflect.ValueOf(r).Elem(), seen)
	for ptr := range seen {
		p, _ := core.UnwrapWeight(ptr) // a weight in a device format of the weight-format rule is a wrapper around the driver buffer
		if err := r.Driver.Free(p); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

var devicePtrType = reflect.TypeOf((*backend.DevicePtr)(nil)).Elem()

// collectDevicePtrs walks v (structs, arrays, slices, pointers to structs),
// adds every non-nil backend.DevicePtr field to seen and sets it to nil.
// Driver, Engine and Stream are skipped; they are not weights.
func collectDevicePtrs(v reflect.Value, seen map[backend.DevicePtr]struct{}) {
	switch v.Kind() {
	case reflect.Interface:
		if v.Type() == devicePtrType && !v.IsNil() && v.CanSet() {
			seen[v.Interface().(backend.DevicePtr)] = struct{}{}
			v.Set(reflect.Zero(v.Type()))
		}
	case reflect.Struct:
		for i := 0; i < v.NumField(); i++ {
			if v.Type() == reflect.TypeOf(AudioModelRunner{}) {
				switch v.Type().Field(i).Name {
				case "Driver", "Engine", "Stream":
					continue
				}
			}
			collectDevicePtrs(v.Field(i), seen)
		}
	case reflect.Array, reflect.Slice:
		for i := 0; i < v.Len(); i++ {
			collectDevicePtrs(v.Index(i), seen)
		}
	case reflect.Pointer:
		if !v.IsNil() && v.Elem().Kind() == reflect.Struct {
			collectDevicePtrs(v.Elem(), seen)
		}
	}
}
