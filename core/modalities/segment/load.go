// Package segment ports github.com/segment-any-text/wtpsplit's SaT
// (Segment Any Text) inference path: real-world sentence/paragraph
// segmentation via a shared xlm-roberta-base encoder foundation
// (modalities/encoder, same package GLiNER/GLiREL/embed already run on)
// plus a single linear token-classification head.
//
// Architecturally, a SaT checkpoint (model_type "xlm-token", architecture
// SubwordXLMForTokenClassification) is:
//   - an ordinary xlm-roberta-base transformer stack, EXCEPT every layer's
//     self-attention is restricted to a "lookahead" window: token i attends
//     to every token j <= i (unrestricted past) but only up to
//     EffectiveLookahead tokens ahead, never full bidirectional attention
//     -- see modalities/encoder/attention.go's LookaheadAttention, which
//     this package's checkpoints activate via formats.ModelConfig.
//     HasLookaheadMask (set from config.json's own "lookahead"/
//     "lookahead_split_layers" fields, detected in
//     formats/safetensors/extractor.go).
//   - RoBERTa-family absolute position embeddings, which start at
//     pad_token_id+1 rather than 0 -- see formats.ModelConfig.
//     PositionIDOffset, detected the same way.
//   - nn.Linear(hidden_size, num_labels) on top of every token's final
//     hidden state, num_labels commonly 111. Of those, only ONE column
//     matters at inference: wtpsplit's own Constants.NEWLINE_INDEX == 0.
//     Every other column is a training-only auxiliary head (per-punctuation
//     multi-task signals) no real caller ever reads -- see
//     classifyNewlineColumn's doc comment for why this package only ever
//     dequantizes/uploads/computes that one column, never the other ~110.
//
// Decoding (see decode.go) mirrors wtpsplit/utils/__init__.py's
// token_to_char_probs + indices_to_sentences: sigmoid the newline column,
// assign each token's value to the last character it covers, threshold,
// and split there (extending each split point past trailing whitespace).
// This package assigns predictions at WORD-final positions rather than
// every individual subword-piece boundary the real Python implementation
// uses (see predict.go's splitWordsWithSpans doc comment for why that loses
// no real segmentation quality here).
//
// Every tensor operation from the encoder forward pass through the
// classifier head runs on GPU via backend.MathEngine -- see
// ForwardHiddenDevice's and classifyNewlineColumn's doc comments. The
// sigmoid+threshold+split decision downstream is inherently sequential Go
// control flow over a few hundred scalars (not a tensor operation), the one
// deliberate exception alongside the lookahead mask's own one-time,
// data-independent construction (BuildLookaheadMaskBias).
package segment

import (
	"fmt"
	"math"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/modalities/encoder"
)

// LoadedSegment is a SaT checkpoint ready to run Predict/Split. See this
// package's doc comment for the underlying architecture and decode
// mechanism.
type LoadedSegment struct {
	Model *encoder.LoadedModel

	// dClassifierW0/dClassifierB0 are classifier.weight's row 0 and
	// classifier.bias's element 0 (Constants.NEWLINE_INDEX) -- the only
	// output column ever read -- uploaded once here rather than per
	// Predict call, matching every other modality's load-once-run-many
	// convention (GLiNER/GLiREL's own weights, embed's).
	dClassifierW0 backend.DevicePtr // [hiddenDim]
	dClassifierB0 backend.DevicePtr // [1]

	hiddenDim int
	// block and stride are the window length in content tokens and the step between windows of BoundaryProbs:
	// SaT's satBlockSize and satStride, shortened for a checkpoint whose one forward pass is shorter, so every
	// window fits it with its CLS and SEP and the windows still cover every token.
	block, stride int
}

// TODO: add comment
func LoadSegment(ctx backend.DriverContext, eng backend.MathEngine, dir string) (*LoadedSegment, error) {
	model, extractor, closeFn, err := encoder.LoadFromHFDirectory(ctx, eng, dir, nil)
	if err != nil {
		return nil, err
	}
	defer func() { _ = closeFn() }()

	hiddenDim := model.HiddenDim()

	wInfo, ok := extractor.GetTensorInfo("classifier.weight")
	if !ok {
		return nil, fmt.Errorf("segment: tensor classifier.weight not found -- is %s a SaT/token-classification checkpoint?", dir)
	}
	if len(wInfo.Dims) != 2 || intconv.To[int](wInfo.Dims[1]) != hiddenDim || wInfo.Dims[0] == 0 {
		return nil, fmt.Errorf("segment: unexpected classifier.weight shape %v (want [numLabels>0, %d])", wInfo.Dims, hiddenDim)
	}
	numLabels := intconv.To[int](wInfo.Dims[0])

	getF32 := func(name string, n int) ([]float32, error) {
		info, ok := extractor.GetTensorInfo(name)
		if !ok {
			return nil, fmt.Errorf("segment: tensor %s not found", name)
		}
		buf := make([]byte, n*4)
		if err := formats.DequantizeTensor(info, buf); err != nil {
			return nil, fmt.Errorf("segment: dequantize %s: %w", name, err)
		}
		return bytesToF32(buf), nil
	}

	classifierWFull, err := getF32("classifier.weight", numLabels*hiddenDim)
	if err != nil {
		return nil, err
	}
	classifierBFull, err := getF32("classifier.bias", numLabels)
	if err != nil {
		return nil, err
	}

	drv := model.Driver()
	dW0, err := drv.Alloc(int64(hiddenDim) * 4)
	if err != nil {
		model.Close()
		return nil, fmt.Errorf("segment: alloc classifier weight: %w", err)
	}
	if err := drv.MemcpyH2D(dW0, f32SliceToBytes(classifierWFull[:hiddenDim])); err != nil {
		_ = drv.Free(dW0)
		model.Close()
		return nil, fmt.Errorf("segment: upload classifier weight: %w", err)
	}
	dB0, err := drv.Alloc(4)
	if err != nil {
		_ = drv.Free(dW0)
		model.Close()
		return nil, fmt.Errorf("segment: alloc classifier bias: %w", err)
	}
	if err := drv.MemcpyH2D(dB0, f32SliceToBytes(classifierBFull[:1])); err != nil {
		_ = drv.Free(dW0)
		_ = drv.Free(dB0)
		model.Close()
		return nil, fmt.Errorf("segment: upload classifier bias: %w", err)
	}

	block := min(satBlockSize, model.MaxSeqLen()-2)
	if block < 1 {
		_ = drv.Free(dW0)
		_ = drv.Free(dB0)
		model.Close()
		return nil, fmt.Errorf("segment: a forward pass of %d tokens has no room for text between CLS and SEP", model.MaxSeqLen())
	}
	return &LoadedSegment{
		Model:         model,
		dClassifierW0: dW0,
		dClassifierB0: dB0,
		hiddenDim:     hiddenDim,
		block:         block,
		stride:        min(satStride, block),
	}, nil
}

func (s *LoadedSegment) Close() {
	drv := s.Model.Driver()
	if s.dClassifierW0 != nil {
		_ = drv.Free(s.dClassifierW0)
	}
	if s.dClassifierB0 != nil {
		_ = drv.Free(s.dClassifierB0)
	}
	s.Model.Close()
}

func f32SliceToBytes(s []float32) []byte {
	b := make([]byte, len(s)*4)
	for i, v := range s {
		bits := math.Float32bits(v)
		b[i*4] = intconv.Wrap[byte](bits)
		b[i*4+1] = intconv.Wrap[byte](bits >> 8)
		b[i*4+2] = intconv.Wrap[byte](bits >> 16)
		b[i*4+3] = byte(bits >> 24)
	}
	return b
}

func bytesToF32(b []byte) []float32 {
	out := make([]float32, len(b)/4)
	for i := range out {
		bits := uint32(b[i*4]) | uint32(b[i*4+1])<<8 | uint32(b[i*4+2])<<16 | uint32(b[i*4+3])<<24
		out[i] = math.Float32frombits(bits)
	}
	return out
}
