package embed

import (
	"fmt"
	"strconv"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// gemma2Layer holds the device weights of one EmbeddingGemma 2 encoder layer.
type gemma2Layer struct {
	inputNorm, postAttnNorm, preFFNorm, postFFNorm backend.DevicePtr
	wq, wk, wv, wo                                 backend.DevicePtr
	qNorm, kNorm, vOnes                            backend.DevicePtr
	gate, up, down                                 backend.DevicePtr
	pleGate, pleProj, plePostNorm                  backend.DevicePtr
	layerScalar                                    float32

	headDim, nKVHeads int
	sliding           bool
	ropeTheta         float32
}

// gemma2Text is the EmbeddingGemma 2 text tower: a 24-layer bidirectional
// Gemma-4-style encoder (per-head q/k/v RMSNorm, split-half RoPE, GQA,
// sliding-window/global attention at a 5:1 ratio, gated-GELU MLP, projection-only
// per-layer embeddings), a final RMSNorm and the 512->768 embedding_projection.
// Every tensor op runs on the GPU; the host only uploads token ids, positions
// and the (structural) attention-mask bias.
type gemma2Text struct {
	drv    backend.GPUDriver
	eng    backend.MathEngine
	stream backend.Stream
	cfg    *gemma2Config

	embedTokens    backend.DevicePtr // [vocab, hidden], in the format of the weight-format rule (embedType)
	embedType      backend.QuantType
	pleProjection  backend.DevicePtr // [layers*pleDim, hidden]
	pleNorm        backend.DevicePtr // [pleDim]
	finalNorm      backend.DevicePtr // [hidden]
	embedProj      backend.DevicePtr // [embDim, hidden]
	layers         []gemma2Layer
	allocs         []backend.DevicePtr
	hidden, pleDim int
	nHeads         int
	embDim         int
}

func (t *gemma2Text) dctx() backend.DriverContext {
	return backend.DriverContext{Driver: t.drv, Stream: t.stream}
}

func newGemma2Text(ck *gemma2Checkpoint, drv backend.GPUDriver, eng backend.MathEngine, stream backend.Stream) (*gemma2Text, error) {
	tc := &ck.Cfg.Text
	if len(tc.LayerTypes) != tc.NumLayers {
		return nil, fmt.Errorf("embed: layer_types has %d entries, want num_hidden_layers=%d", len(tc.LayerTypes), tc.NumLayers)
	}
	t := &gemma2Text{
		drv: drv, eng: eng, stream: stream, cfg: &ck.Cfg,
		hidden: tc.HiddenSize, pleDim: tc.HiddenSizePerLayer, nHeads: tc.NumHeads, embDim: tc.EmbeddingDim,
	}
	var err error
	must := func(name string) backend.DevicePtr {
		if err != nil {
			return nil
		}
		f, e := ck.Reader.GetTensorFloat32(name)
		if e != nil {
			err = fmt.Errorf("embed: tensor %s: %w", name, e)
			return nil
		}
		p, e := backend.AllocSlice(drv, f)
		if e != nil {
			err = fmt.Errorf("embed: upload %s: %w", name, e)
			return nil
		}
		t.allocs = append(t.allocs, p)
		return p
	}

	t.embedTokens, t.embedType, err = uploadEmbedTable(ck, drv, eng, "language_model.embed_tokens.weight")
	if err == nil {
		t.allocs = append(t.allocs, t.embedTokens)
	}
	t.pleProjection = must("language_model.ple.per_layer_model_projection.weight")
	t.pleNorm = must("language_model.ple.per_layer_projection_norm.weight")
	t.finalNorm = must("language_model.norm.weight")
	t.embedProj = must("language_model.embedding_projection.weight")

	t.layers = make([]gemma2Layer, tc.NumLayers)
	for i := range t.layers {
		p := "language_model.layers." + strconv.Itoa(i) + "."
		l := &t.layers[i]
		l.sliding = tc.LayerTypes[i] == "sliding_attention"
		l.headDim, l.nKVHeads = tc.HeadDim, tc.NumKVHeads
		if pl, ok := tc.PerLayerConfig[fmt.Sprintf("%02d", i)]; ok {
			l.headDim, l.nKVHeads = pl.HeadDim, pl.NumKVHeads
		}
		if l.sliding {
			l.ropeTheta = tc.RopeParameters["sliding_attention"].RopeTheta
		} else {
			l.ropeTheta = tc.RopeParameters["full_attention"].RopeTheta
		}
		l.inputNorm = must(p + "input_layernorm.weight")
		l.postAttnNorm = must(p + "post_attention_layernorm.weight")
		l.preFFNorm = must(p + "pre_feedforward_layernorm.weight")
		l.postFFNorm = must(p + "post_feedforward_layernorm.weight")
		l.wq = must(p + "self_attn.q_proj.weight")
		l.wk = must(p + "self_attn.k_proj.weight")
		l.wv = must(p + "self_attn.v_proj.weight")
		l.wo = must(p + "self_attn.o_proj.weight")
		l.qNorm = must(p + "self_attn.q_norm.weight")
		l.kNorm = must(p + "self_attn.k_norm.weight")
		l.gate = must(p + "mlp.gate_proj.weight")
		l.up = must(p + "mlp.up_proj.weight")
		l.down = must(p + "mlp.down_proj.weight")
		l.pleGate = must(p + "ple_block.per_layer_input_gate.weight")
		l.pleProj = must(p + "ple_block.per_layer_projection.weight")
		l.plePostNorm = must(p + "ple_block.post_per_layer_input_norm.weight")
		if err != nil {
			t.Close()
			return nil, err
		}
		ones := make([]float32, l.headDim)
		for j := range ones {
			ones[j] = 1
		}
		if l.vOnes, err = backend.AllocSlice(drv, ones); err != nil {
			t.Close()
			return nil, err
		}
		t.allocs = append(t.allocs, l.vOnes)
		l.layerScalar = 1
		if sc, serr := ck.Reader.GetTensorFloat32(p + "layer_scalar"); serr == nil && len(sc) > 0 {
			l.layerScalar = sc[0]
		}
	}
	if err != nil {
		t.Close()
		return nil, err
	}
	return t, nil
}

func (t *gemma2Text) Close() {
	for _, p := range t.allocs {
		if p != nil {
			_ = t.drv.Free(p)
		}
	}
	t.allocs = nil
}

// dropProjections frees the f32 projection matrices of the layers (q/k/v/o, gate/up/down, the per-layer-input gate and projection) and the per-layer-input projection of the
// tower. The batched forward (gemma2Batch.setupWeights) casts them once into its fused compute-dtype copy and never reads the f32 originals again, so keeping them doubled
// the weights of the embedder (about 0.5 GB of its 1.5 GB, baseline/VramAudit-report.md). The norms, the embedding table and the 512->768 projection stay.
func (t *gemma2Text) dropProjections() {
	freed := map[uintptr]bool{}
	drop := func(p *backend.DevicePtr) {
		if *p != nil {
			freed[(*p).Uintptr()] = true
			_ = t.drv.Free(*p)
			*p = nil
		}
	}
	drop(&t.pleProjection)
	for i := range t.layers {
		l := &t.layers[i]
		for _, p := range []*backend.DevicePtr{&l.wq, &l.wk, &l.wv, &l.wo, &l.gate, &l.up, &l.down, &l.pleGate, &l.pleProj} {
			drop(p)
		}
	}
	kept := t.allocs[:0]
	for _, p := range t.allocs {
		if p != nil && !freed[p.Uintptr()] {
			kept = append(kept, p)
		}
	}
	t.allocs = kept
}

// uploadEmbedTable puts the token-embedding table in device memory as a ClassLookup tensor of the weight-format rule (core/weightFormat.go): a
// float32 table of this size (512 MB for EmbeddingGemma 2) is quantised once to Q8_0 by the GPU kernel, a half-precision table stays as the
// file stores it. The lookup (gemma2Batch.buildLook) decodes the rows in place.
func uploadEmbedTable(ck *gemma2Checkpoint, drv backend.GPUDriver, eng backend.MathEngine, name string) (backend.DevicePtr, backend.QuantType, error) {
	info, ok := ck.Reader.GetTensorInfo(name)
	if !ok || len(info.Data) == 0 {
		return nil, 0, fmt.Errorf("embed: tensor %s missing", name)
	}
	src, ok := core.QuantFromGGML(info.Type)
	if !ok {
		return nil, 0, fmt.Errorf("embed: tensor %s has the unsupported type %d", name, info.Type)
	}
	var elems int64 = 1
	for _, d := range info.Dims {
		elems *= intconv.To[int64](d)
	}
	ptr, f, err := core.FormatAndUpload(&gpuer.Gpuer{Driver: drv, Engine: eng}, info.Data, src, elems, core.ColsOfRowMajor(info.Dims), core.ClassLookup, core.DefaultFormatPolicy)
	if err != nil {
		return nil, 0, fmt.Errorf("embed: upload %s: %w", name, err)
	}
	return ptr, f.Type, nil
}
