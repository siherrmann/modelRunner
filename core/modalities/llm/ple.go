package llm

import (
	"fmt"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats"
)

// PerLayerEmbedder manages the auxiliary Per-Layer Embedding tables (PLE) introduced in
// Gemma 4 and Gemma 3N architectures. It executes 100% on GPU VRAM.
type PerLayerEmbedder struct {
	gpuer              *gpuer.Gpuer
	dPerLayerTokenEmbd backend.DevicePtr
	tokenEmbdQuantType backend.QuantType
	tokenEmbdQuantized bool
	dPerLayerModelProj backend.DevicePtr
	dPerLayerProjNorm  backend.DevicePtr
	numLayers          int
	hiddenDim          int
	pleDim             int
	eps                float32
}

// TODO: add comment
func NewPerLayerEmbedder(g *gpuer.Gpuer, extractor formats.LayerWeightExtractor, numLayers, hiddenDim, pleDim int, eps float32) (*PerLayerEmbedder, error) {
	if g == nil || g.Driver == nil {
		return nil, fmt.Errorf("gpuer driver uninitialized")
	}

	findTensor := func(candidates []string) (formats.TensorInfo, bool) {
		for _, c := range candidates {
			if info, ok := extractor.GetTensorInfo(c); ok && len(info.Data) > 0 {
				return info, true
			}
		}
		return formats.TensorInfo{}, false
	}

	tokEmbdInfo, okTok := findTensor([]string{
		"per_layer_token_embd.weight",
		"model.language_model.embed_tokens_per_layer.weight",
		"embed_tokens_per_layer.weight",
	})
	if !okTok {
		return nil, nil
	}

	if pleDim <= 0 {
		pleDim = 256
	}
	if eps <= 0 {
		eps = 1e-6
	}

	ple := &PerLayerEmbedder{
		gpuer:     g,
		numLayers: numLayers,
		hiddenDim: hiddenDim,
		pleDim:    pleDim,
		eps:       eps,
	}

	stream, errS := g.Driver.CreateStream()
	if errS != nil {
		return nil, fmt.Errorf("failed to create stream in PerLayerEmbedder: %w", errS)
	}
	defer func() { _ = g.Driver.DestroyStream(stream) }()

	drvCtx := backend.DriverContext{Driver: g.Driver, Stream: stream}

	// The table is a ClassLookup tensor of the weight-format rule (core/weightFormat.go): a quantised GGUF table (Q4_K ... Q8_0) or a
	// half-precision one stays as the file stores it, a large dense one (the BF16 table of a safetensors checkpoint, 5.25 GiB on Gemma 4
	// E4B) is quantised once at load by the GPU Q8_0 kernel. Rows are numLayers*pleDim values wide.
	if len(tokEmbdInfo.Data) > 0 {
		src, okSrc := core.QuantFromGGML(tokEmbdInfo.Type)
		if !okSrc {
			return nil, fmt.Errorf("per_layer_token_embd.weight has the unsupported tensor type %d", tokEmbdInfo.Type)
		}
		var elems int64 = 1
		for _, d := range tokEmbdInfo.Dims {
			elems *= intconv.To[int64](d)
		}
		cols := int64(numLayers) * int64(pleDim)
		if cols <= 0 || elems%cols != 0 {
			cols = 0 // unknown row structure: the rule keeps the table as the file stores it
		}
		dTable, format, errUp := core.FormatAndUpload(g, tokEmbdInfo.Data, src, elems, cols, core.ClassLookup, core.DefaultFormatPolicy)
		if errUp != nil {
			return nil, fmt.Errorf("failed to upload per_layer_token_embd.weight to GPU: %w", errUp)
		}
		ple.dPerLayerTokenEmbd = dTable
		ple.tokenEmbdQuantType = format.Type
		ple.tokenEmbdQuantized = format.Type != backend.QUANT_FP_32
	}
	if ple.dPerLayerTokenEmbd == nil {
		return nil, fmt.Errorf("failed to upload per_layer_token_embd.weight to GPU")
	}

	projInfo, okProj := findTensor([]string{
		"per_layer_model_proj.weight",
		"model.language_model.per_layer_model_projection.weight",
		"per_layer_model_projection.weight",
	})
	if okProj && len(projInfo.Data) > 0 {
		totalProjElements := hiddenDim * numLayers * pleDim
		dInRaw, errAllocIn := g.Driver.Alloc(int64(len(projInfo.Data)))
		if errAllocIn == nil {
			if errMem := g.Driver.MemcpyH2D(dInRaw, projInfo.Data); errMem == nil {
				if projInfo.Type == 0 {
					ple.dPerLayerModelProj = dInRaw
				} else {
					dOutF32, errAllocOut := g.Driver.Alloc(int64(totalProjElements * 4))
					if errAllocOut == nil {
						qEnum := backend.QUANT_BF_16
						if projInfo.Type == 1 {
							qEnum = backend.QUANT_FP_16
						}
						dq := backend.NewRec(g.Engine, drvCtx)
						dq.Call("Dequantize", dq.Ext(dInRaw), dq.Ext(dOutF32), totalProjElements, qEnum)
						if errD := dq.RunOnce(nil); errD == nil {
							ple.dPerLayerModelProj = dOutF32
						} else {
							_ = g.Driver.Free(dOutF32)
						}
					}
					_ = g.Driver.Free(dInRaw)
				}
			} else {
				_ = g.Driver.Free(dInRaw)
			}
		}
	}

	normInfo, okNorm := findTensor([]string{
		"per_layer_proj_norm.weight",
		"model.language_model.per_layer_projection_norm.weight",
		"per_layer_projection_norm.weight",
	})
	if okNorm && len(normInfo.Data) > 0 {
		dInRaw, errAllocIn := g.Driver.Alloc(int64(len(normInfo.Data)))
		if errAllocIn == nil {
			if errMem := g.Driver.MemcpyH2D(dInRaw, normInfo.Data); errMem == nil {
				if normInfo.Type == 0 {
					ple.dPerLayerProjNorm = dInRaw
				} else {
					dOutF32, errAllocOut := g.Driver.Alloc(int64(pleDim * 4))
					if errAllocOut == nil {
						qEnum := backend.QUANT_BF_16
						if normInfo.Type == 1 {
							qEnum = backend.QUANT_FP_16
						}
						dq := backend.NewRec(g.Engine, drvCtx)
						dq.Call("Dequantize", dq.Ext(dInRaw), dq.Ext(dOutF32), pleDim, qEnum)
						if errD := dq.RunOnce(nil); errD == nil {
							ple.dPerLayerProjNorm = dOutF32
						} else {
							_ = g.Driver.Free(dOutF32)
						}
					}
					_ = g.Driver.Free(dInRaw)
				}
			} else {
				_ = g.Driver.Free(dInRaw)
			}
		}
	}

	return ple, nil
}

// TODO: add comment
func (p *PerLayerEmbedder) Close() error {
	if p == nil || p.gpuer == nil || p.gpuer.Driver == nil {
		return nil
	}
	var firstErr error
	if p.dPerLayerTokenEmbd != nil {
		if err := p.gpuer.Driver.Free(p.dPerLayerTokenEmbd); err != nil {
			firstErr = err
		}
		p.dPerLayerTokenEmbd = nil
	}
	if p.dPerLayerModelProj != nil {
		if err := p.gpuer.Driver.Free(p.dPerLayerModelProj); err != nil && firstErr == nil {
			firstErr = err
		}
		p.dPerLayerModelProj = nil
	}
	if p.dPerLayerProjNorm != nil {
		if err := p.gpuer.Driver.Free(p.dPerLayerProjNorm); err != nil && firstErr == nil {
			firstErr = err
		}
		p.dPerLayerProjNorm = nil
	}
	return firstErr
}

func (p *PerLayerEmbedder) PLEDim() int {
	if p == nil {
		return 0
	}
	return p.pleDim
}

func (p *PerLayerEmbedder) NumLayers() int {
	if p == nil {
		return 0
	}
	return p.numLayers
}

func (p *PerLayerEmbedder) PerLayerTokenEmbd() backend.DevicePtr {
	if p == nil {
		return nil
	}
	return p.dPerLayerTokenEmbd
}

func (p *PerLayerEmbedder) PerLayerModelProj() backend.DevicePtr {
	if p == nil {
		return nil
	}
	return p.dPerLayerModelProj
}

func (p *PerLayerEmbedder) PerLayerProjNorm() backend.DevicePtr {
	if p == nil {
		return nil
	}
	return p.dPerLayerProjNorm
}

func (p *PerLayerEmbedder) TokenEmbdQuantType() backend.QuantType {
	if p == nil {
		return backend.QUANT_FP_32
	}
	return p.tokenEmbdQuantType
}
