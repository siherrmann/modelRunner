package extract

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/modalities/encoder"
)

// glinerExtraConfig is the small companion config this loader expects
// alongside the standard HF config.json/spm.model layout
// (encoder.LoadFromHFDirectory reads those): the handful of GLiNER-
// specific values (which token IDs are the prompt markers, GLiNER's own
// hidden size vs. the backbone's, max span width) that have no standard
// HF config.json field to live in, since GLiNER is not a stock
// transformers architecture. See this package's doc comment for where
// these numbers come from -- see gliner_config.json (class_token_index,
// max_width) and the tokenizer's added-vocab (the two marker token ids,
// which have no field of their own in gliner_config.json at all and must
// be read from the tokenizer that was actually used to train the
// checkpoint).
type glinerExtraConfig struct {
	ClassTokenIndex  int32 `json:"class_token_index"`
	SepMarkerIndex   int32 `json:"sep_marker_index"`
	GlinerHiddenSize int   `json:"gliner_hidden_size"`
	MaxWidth         int   `json:"max_width"`
}

// LoadedGliner is a GLiNER checkpoint ready to run ExtractEntities: the
// shared DeBERTa-v3 encoder (modalities/encoder) plus every GLiNER-
// specific weight (the 768->512 projection, SpanMarkerV0's three MLPs, the
// prompt MLP, and the bidirectional LSTM) -- dequantized once via
// formats.DequantizeTensor and then uploaded to the device once (see
// gpuMLP/gpuLSTMWeights), matching the shared encoder's own load-once-run-
// many convention. Every per-request computation these weights feed --
// projection, LSTM, span representations, scoring -- runs entirely
// on-device; the only floats that ever come back to the host are the
// final per-(span,label) probabilities decode.go's greedy-NMS step needs
// (see its own doc comment for why that one step stays host-side).
type LoadedGliner struct {
	bb  backbone // the token encoder: DeBERTa (modalities/encoder) or the mT5 encoder (t5backbone.go)
	cfg glinerExtraConfig

	dProjW, dProjB backend.DevicePtr // [glinerHidden, hiddenDim], [glinerHidden]

	spanRep      gpuSpanRepLayer
	promptRepMLP gpuMLP
	lstmFwd      gpuLSTMWeights
	lstmBwd      gpuLSTMWeights

	hiddenDim       int
	glinerHiddenDim int

	// Skipped counts texts the fast path could not tokenise (they yield no entities).
	Skipped    int
	BatchStats BatchStats // counters of the fast path (tokens, words, batches)

	probHook func(seq int, probs []float32, words int) // test seam: called per sequence with its [words, maxWidth, labels] probabilities

	fast    *batchGliner       // W21 fast path state (nil until first ExtractEntitiesMany)
	wordIDs map[string][]int32 // memoised word tokenisation of the fast path
}

// TODO: add comment
// LoadGliner loads a GLiNER checkpoint directory: the hub layout with an mT5 encoder (gliner-x, see LoadGlinerT5) or the local
// DeBERTa layout (config.json + spm.model + gliner_extra_config.json).
func LoadGliner(ctx backend.DriverContext, eng backend.MathEngine, dir string) (*LoadedGliner, error) {
	if isGlinerHubT5Dir(dir) {
		return LoadGlinerT5(ctx, eng, dir)
	}
	extraPath := filepath.Join(dir, "gliner_extra_config.json")
	extraData, err := os.ReadFile(extraPath) // #nosec G304 -- a file of the checkpoint the caller names
	if err != nil {
		return nil, fmt.Errorf("extract: %s: %w", extraPath, err)
	}
	var extra glinerExtraConfig
	if err := json.Unmarshal(extraData, &extra); err != nil {
		return nil, fmt.Errorf("extract: %s: %w", extraPath, err)
	}

	model, extractor, closeFn, err := encoder.LoadFromHFDirectory(ctx, eng, dir, nil)
	if err != nil {
		return nil, err
	}
	defer func() { _ = closeFn() }()

	g, err := loadGlinerHeads(ctx.Driver, extra, model.HiddenDim(), func(name string, n int) ([]float32, error) {
		info, ok := extractor.GetTensorInfo(name)
		if !ok {
			return nil, fmt.Errorf("extract: tensor %s not found", name)
		}
		buf := make([]byte, n*4)
		if err := formats.DequantizeTensor(info, buf); err != nil {
			return nil, fmt.Errorf("extract: dequantize %s: %w", name, err)
		}
		return bytesToF32(buf), nil
	}, true)
	if err != nil {
		return nil, err
	}
	g.bb = &debertaBackbone{m: model}
	return g, nil
}

// loadGlinerHeads uploads every GLiNER-specific weight (everything except the token encoder): the optional 768->glinerDim
// projection (only when the backbone width differs from the GLiNER width), SpanMarkerV0, the prompt MLP and the bidirectional
// LSTM. getF32(name, n) returns the n float32 values of a tensor. The caller sets the backbone.
func loadGlinerHeads(drv backend.GPUDriver, extra glinerExtraConfig, hiddenDim int, getF32 func(name string, n int) ([]float32, error), withProjection bool) (*LoadedGliner, error) {
	glinerDim := extra.GlinerHiddenSize
	midDim := 4 * glinerDim

	mlp := func(prefix string, inDim, mid, outDim int) (gpuMLP, error) {
		w1, err := getF32(prefix+".0.weight", mid*inDim)
		if err != nil {
			return gpuMLP{}, err
		}
		b1, err := getF32(prefix+".0.bias", mid)
		if err != nil {
			return gpuMLP{}, err
		}
		w2, err := getF32(prefix+".3.weight", outDim*mid)
		if err != nil {
			return gpuMLP{}, err
		}
		b2, err := getF32(prefix+".3.bias", outDim)
		if err != nil {
			return gpuMLP{}, err
		}
		return newGPUMLP(drv, w1, b1, w2, b2, inDim, mid, outDim)
	}

	var projW, projB backend.DevicePtr
	if withProjection {
		projWHost, err := getF32("token_rep_layer.projection.weight", glinerDim*hiddenDim)
		if err != nil {
			return nil, err
		}
		projBHost, err := getF32("token_rep_layer.projection.bias", glinerDim)
		if err != nil {
			return nil, err
		}
		if projW, err = uploadFloat32(drv, projWHost); err != nil {
			return nil, err
		}
		if projB, err = uploadFloat32(drv, projBHost); err != nil {
			return nil, err
		}
	}

	projectStart, err := mlp("span_rep_layer.span_rep_layer.project_start", glinerDim, midDim, glinerDim)
	if err != nil {
		return nil, err
	}
	projectEnd, err := mlp("span_rep_layer.span_rep_layer.project_end", glinerDim, midDim, glinerDim)
	if err != nil {
		return nil, err
	}
	outProject, err := mlp("span_rep_layer.span_rep_layer.out_project", 2*glinerDim, midDim, glinerDim)
	if err != nil {
		return nil, err
	}
	promptRepMLP, err := mlp("prompt_rep_layer", glinerDim, midDim, glinerDim)
	if err != nil {
		return nil, err
	}

	lstmHidden := glinerDim / 2
	loadLSTM := func(suffix string) (gpuLSTMWeights, error) {
		wih, err := getF32("rnn.lstm.weight_ih_l0"+suffix, 4*lstmHidden*glinerDim)
		if err != nil {
			return gpuLSTMWeights{}, err
		}
		whh, err := getF32("rnn.lstm.weight_hh_l0"+suffix, 4*lstmHidden*lstmHidden)
		if err != nil {
			return gpuLSTMWeights{}, err
		}
		bih, err := getF32("rnn.lstm.bias_ih_l0"+suffix, 4*lstmHidden)
		if err != nil {
			return gpuLSTMWeights{}, err
		}
		bhh, err := getF32("rnn.lstm.bias_hh_l0"+suffix, 4*lstmHidden)
		if err != nil {
			return gpuLSTMWeights{}, err
		}
		return newGPULSTMWeights(drv, wih, whh, bih, bhh, lstmHidden, glinerDim)
	}
	lstmFwd, err := loadLSTM("")
	if err != nil {
		return nil, err
	}
	lstmBwd, err := loadLSTM("_reverse")
	if err != nil {
		return nil, err
	}

	return &LoadedGliner{
		cfg:    extra,
		dProjW: projW, dProjB: projB,
		spanRep: gpuSpanRepLayer{
			ProjectStart: projectStart,
			ProjectEnd:   projectEnd,
			OutProject:   outProject,
			MaxWidth:     extra.MaxWidth,
		},
		promptRepMLP:    promptRepMLP,
		lstmFwd:         lstmFwd,
		lstmBwd:         lstmBwd,
		hiddenDim:       hiddenDim,
		glinerHiddenDim: glinerDim,
	}, nil
}

func (g *LoadedGliner) Close() {
	g.closeBatch()
	drv := g.bb.driver()
	if g.dProjW != nil {
		_ = drv.Free(g.dProjW)
		_ = drv.Free(g.dProjB)
	}
	g.spanRep.close(drv)
	g.promptRepMLP.close(drv)
	g.lstmFwd.close(drv)
	g.lstmBwd.close(drv)
	g.bb.close()
}

func bytesToF32(b []byte) []float32 {
	out := make([]float32, len(b)/4)
	for i := range out {
		u := uint32(b[i*4]) | uint32(b[i*4+1])<<8 | uint32(b[i*4+2])<<16 | uint32(b[i*4+3])<<24
		out[i] = math.Float32frombits(u)
	}
	return out
}
