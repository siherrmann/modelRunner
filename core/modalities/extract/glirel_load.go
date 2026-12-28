package extract

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/modalities/encoder"
)

// glirelExtraConfig is GLiREL's counterpart to glinerExtraConfig: the
// handful of values with no standard HF config.json field to live in
// (which token IDs are the prompt markers, GLiREL's own hidden size).
// Unlike GLiNER, GLiREL has no per-checkpoint max_width (entities are
// supplied by the caller, not enumerated).
type glirelExtraConfig struct {
	RelTokenIndex    int32 `json:"rel_token_index"`
	SepMarkerIndex   int32 `json:"sep_marker_index"`
	GlirelHiddenSize int   `json:"glirel_hidden_size"`
}

// LoadedGlirel is a GLiREL checkpoint (github.com/jackboyla/GLiREL) ready
// to run ExtractRelationsForSpans: the shared DeBERTa-v3 encoder
// (modalities/encoder, identical machinery to LoadedGliner -- GLiREL is
// architecturally a sibling of GLiNER, sharing the same tokenizer family,
// projection-MLP shape, and bidirectional LSTM, built by the same research
// group) plus GLiREL's own weights: the projection, a relation-type prompt
// MLP, the LSTM, an entity span-marker (SpanMarkerV1 -- structurally
// identical to GLiNER's SpanMarkerV0, but gathers only the CALLER-GIVEN
// entity spans, not all enumerated candidates), and a final pairwise-
// combination projection that turns every ordered pair of entities into
// one relation-candidate representation. Unlike GLiNER, GLiREL does not
// discover entities itself -- see ExtractRelationsForSpans's doc comment.
type LoadedGlirel struct {
	Model *encoder.LoadedModel
	cfg   glirelExtraConfig

	dProjW, dProjB backend.DevicePtr

	promptRepMLP gpuMLP
	projectStart gpuMLP
	projectEnd   gpuMLP
	spanOut      gpuMLP // SpanMarkerV1's own out_project (per-entity)
	pairOut      gpuMLP // RelMarkerv0's out_project (per-pair)

	lstmFwd, lstmBwd gpuLSTMWeights

	hiddenDim       int
	glirelHiddenDim int

	Skipped    int // texts the fast path could not tokenise
	BatchStats BatchStats

	fast    *batchGlirel       // W21 fast path state (nil until first ExtractRelationsMany)
	wordIDs map[string][]int32 // memoised word tokenisation of the fast path
}

// TODO: add comment
func LoadGlirel(ctx backend.DriverContext, eng backend.MathEngine, dir string) (*LoadedGlirel, error) {
	extraPath := filepath.Join(dir, "glirel_extra_config.json")
	extraData, err := os.ReadFile(extraPath) // #nosec G304 -- a file of the checkpoint the caller names
	if err != nil {
		return nil, fmt.Errorf("extract: %s: %w", extraPath, err)
	}
	var extra glirelExtraConfig
	if err := json.Unmarshal(extraData, &extra); err != nil {
		return nil, fmt.Errorf("extract: %s: %w", extraPath, err)
	}

	model, extractor, closeFn, err := encoder.LoadFromHFDirectory(ctx, eng, dir, nil)
	if err != nil {
		return nil, err
	}
	defer func() { _ = closeFn() }()

	hiddenDim := model.HiddenDim()
	glirelDim := extra.GlirelHiddenSize
	midDim := 4 * glirelDim

	getF32 := func(name string, n int) ([]float32, error) {
		info, ok := extractor.GetTensorInfo(name)
		if !ok {
			return nil, fmt.Errorf("extract: tensor %s not found", name)
		}
		buf := make([]byte, n*4)
		if err := formats.DequantizeTensor(info, buf); err != nil {
			return nil, fmt.Errorf("extract: dequantize %s: %w", name, err)
		}
		return bytesToF32(buf), nil
	}
	drv := ctx.Driver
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

	projWHost, err := getF32("token_rep_layer.projection.weight", glirelDim*hiddenDim)
	if err != nil {
		return nil, err
	}
	projBHost, err := getF32("token_rep_layer.projection.bias", glirelDim)
	if err != nil {
		return nil, err
	}
	projW, err := uploadFloat32(drv, projWHost)
	if err != nil {
		return nil, err
	}
	projB, err := uploadFloat32(drv, projBHost)
	if err != nil {
		return nil, err
	}

	promptRepMLP, err := mlp("prompt_rep_layer", glirelDim, midDim, glirelDim)
	if err != nil {
		return nil, err
	}
	projectStart, err := mlp("span_rep_layer.rel_rep_layer.span_marker.project_start", glirelDim, midDim, glirelDim)
	if err != nil {
		return nil, err
	}
	projectEnd, err := mlp("span_rep_layer.rel_rep_layer.span_marker.project_end", glirelDim, midDim, glirelDim)
	if err != nil {
		return nil, err
	}
	spanOut, err := mlp("span_rep_layer.rel_rep_layer.span_marker.out_project", 2*glirelDim, midDim, glirelDim)
	if err != nil {
		return nil, err
	}
	pairOut, err := mlp("span_rep_layer.rel_rep_layer.out_project", 2*glirelDim, midDim, glirelDim)
	if err != nil {
		return nil, err
	}

	lstmHidden := glirelDim / 2
	loadLSTM := func(suffix string) (gpuLSTMWeights, error) {
		wih, err := getF32("rnn.lstm.weight_ih_l0"+suffix, 4*lstmHidden*glirelDim)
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
		return newGPULSTMWeights(drv, wih, whh, bih, bhh, lstmHidden, glirelDim)
	}
	lstmFwd, err := loadLSTM("")
	if err != nil {
		return nil, err
	}
	lstmBwd, err := loadLSTM("_reverse")
	if err != nil {
		return nil, err
	}

	return &LoadedGlirel{
		Model:  model,
		cfg:    extra,
		dProjW: projW, dProjB: projB,
		promptRepMLP:    promptRepMLP,
		projectStart:    projectStart,
		projectEnd:      projectEnd,
		spanOut:         spanOut,
		pairOut:         pairOut,
		lstmFwd:         lstmFwd,
		lstmBwd:         lstmBwd,
		hiddenDim:       hiddenDim,
		glirelHiddenDim: glirelDim,
	}, nil
}

func (g *LoadedGlirel) Close() {
	g.closeBatch()
	drv := g.Model.Driver()
	_ = drv.Free(g.dProjW)
	_ = drv.Free(g.dProjB)
	g.promptRepMLP.close(drv)
	g.projectStart.close(drv)
	g.projectEnd.close(drv)
	g.spanOut.close(drv)
	g.pairOut.close(drv)
	g.lstmFwd.close(drv)
	g.lstmBwd.close(drv)
	g.Model.Close()
}
