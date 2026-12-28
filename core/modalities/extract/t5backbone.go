package extract

// The mT5 encoder backbone of the gliner-x family (knowledgator/gliner-x-base): a T5 v1.1 encoder (pre-norm RMSNorm, no attention
// scaling, learned relative-position bias shared by all layers, gated-GELU feed forward, no biases), run over the same packed
// padding-free token axis as the DeBERTa encoder. Every operation is a backend.MathEngine operation: BatchEmbeddingLookup, RMSNorm,
// GemmBiasAct, RelBiasAttentionPacked, GeGLU, ResidualAdd. The 250k Unigram tokenizer is media/text.UnigramTokenizer (sentencepiece
// spiece.model). The checkpoint is read with formats/safetensors.

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
	"github.com/siherrmann/modelrunner/core/graph/prog"
	"github.com/siherrmann/modelrunner/core/media/text"
)

// t5Config is the architecture of the T5 encoder (encoder_config of gliner_config.json).
type t5Config struct {
	DModel   int     `json:"d_model"`
	DFF      int     `json:"d_ff"`
	DKV      int     `json:"d_kv"`
	Heads    int     `json:"num_heads"`
	Layers   int     `json:"num_layers"`
	Buckets  int     `json:"relative_attention_num_buckets"`
	MaxDist  int     `json:"relative_attention_max_distance"`
	Vocab    int     `json:"vocab_size"`
	Eps      float64 `json:"layer_norm_epsilon"`
	FFProj   string  `json:"feed_forward_proj"`
	DenseAct string  `json:"dense_act_fn"`
	Type     string  `json:"model_type"`
}

// glinerHubConfig is the part of the hub's gliner_config.json this loader reads.
type glinerHubConfig struct {
	Encoder       t5Config `json:"encoder_config"`
	ClassToken    int32    `json:"class_token_index"`
	HiddenSize    int      `json:"hidden_size"`
	MaxWidth      int      `json:"max_width"`
	SpanMode      string   `json:"span_mode"`
	SubtokenPool  string   `json:"subtoken_pooling"`
	HasRNN        bool     `json:"has_rnn"`
	EmbedEntToken bool     `json:"embed_ent_token"`
	FuseLayers    bool     `json:"fuse_layers"`
	PostFusion    string   `json:"post_fusion_schema"`
	LabelsEncoder *string  `json:"labels_encoder"`
	ModelType     string   `json:"model_type"`
	MaxLen        int      `json:"max_len"`
}

// isGlinerHubT5Dir reports whether dir holds a hub-layout GLiNER checkpoint with a T5 / mT5 encoder (gliner_config.json).
func isGlinerHubT5Dir(dir string) bool {
	b, err := os.ReadFile(filepath.Join(dir, "gliner_config.json")) // #nosec G304 -- a file of the checkpoint the caller names
	if err != nil {
		return false
	}
	var c glinerHubConfig
	if json.Unmarshal(b, &c) != nil {
		return false
	}
	return c.Encoder.Type == "mt5" || c.Encoder.Type == "t5"
}

type t5Layer struct {
	ln1, wq, wk, wv, wo backend.DevicePtr
	ln2, wi0, wi1, wff  backend.DevicePtr
}

// t5Backbone is the loaded mT5 encoder and its tokenizer.
type t5Backbone struct {
	c       backend.DriverContext
	eng     backend.MathEngine
	drv     backend.GPUDriver
	tok     *text.UnigramTokenizer
	cfg     t5Config
	eosID   int32
	embType backend.QuantType // element type of the resident token table (the platform's GEMM weight type)
	embed   backend.DevicePtr
	layers  []t5Layer
	finalLN backend.DevicePtr
	relTab  backend.DevicePtr // [buckets, heads] learned relative-position bucket embedding (layer 0, shared by all layers)
	bias    backend.DevicePtr // [2*maxDist+1, heads]: the bucket rows gathered per relative distance
}

func (b *t5Backbone) ctx() backend.DriverContext            { return b.c }
func (b *t5Backbone) engine() backend.MathEngine            { return b.eng }
func (b *t5Backbone) driver() backend.GPUDriver             { return b.drv }
func (b *t5Backbone) tokenizeRaw(s string) ([]int32, error) { return b.tok.Encode(s, false, false) }
func (b *t5Backbone) clsID() int32                          { return -1 }
func (b *t5Backbone) sepID() int32                          { return b.eosID }

func (b *t5Backbone) close() {
	free := func(p backend.DevicePtr) {
		if p != nil {
			_ = b.drv.Free(p)
		}
	}
	free(b.embed)
	free(b.finalLN)
	free(b.relTab)
	free(b.bias)
	for _, l := range b.layers {
		for _, p := range []backend.DevicePtr{l.ln1, l.wq, l.wk, l.wv, l.wo, l.ln2, l.wi0, l.wi1, l.wff} {
			free(p)
		}
	}
	b.layers = nil
}

// t5RelativeBucket is T5's bidirectional relative-position bucketing of a key at offset rel = keyPos - queryPos (HF
// T5Attention._relative_position_bucket), evaluated in float32 like the reference so that the bucket boundaries agree exactly.
func t5RelativeBucket(rel, buckets, maxDist int) int32 {
	n := buckets / 2
	b := 0
	if rel > 0 {
		b += n
	} else {
		rel = -rel
	}
	maxExact := n / 2
	if rel < maxExact {
		return intconv.To[int32](b + rel)
	}
	r := float32(rel) / float32(maxExact)
	l := float32(math.Log(float64(r))) / float32(math.Log(float64(maxDist)/float64(maxExact))) * float32(n-maxExact)
	large := maxExact + int(l)
	return intconv.To[int32](b + min(large, n-1))
}

// LoadGlinerT5 loads a hub-layout GLiNER checkpoint with an mT5 encoder (knowledgator/gliner-x-base): gliner_config.json,
// added_tokens.json, spiece.model, model.safetensors.
func LoadGlinerT5(ctx backend.DriverContext, eng backend.MathEngine, dir string) (*LoadedGliner, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "gliner_config.json")) // #nosec G304 -- a file of the checkpoint the caller names
	if err != nil {
		return nil, fmt.Errorf("extract: %w", err)
	}
	var hc glinerHubConfig
	if err := json.Unmarshal(raw, &hc); err != nil {
		return nil, fmt.Errorf("extract: gliner_config.json: %w", err)
	}
	c := hc.Encoder
	switch {
	case c.Type != "mt5" && c.Type != "t5":
		return nil, fmt.Errorf("extract: encoder model_type %q is not mt5/t5", c.Type)
	case c.FFProj != "gated-gelu" || c.DenseAct != "gelu_new":
		return nil, fmt.Errorf("extract: feed forward %q / %q is not gated gelu_new (the mT5 encoder)", c.FFProj, c.DenseAct)
	case hc.SpanMode != "markerV0" || hc.SubtokenPool != "first" || !hc.HasRNN || hc.FuseLayers || hc.PostFusion != "" || hc.LabelsEncoder != nil:
		return nil, fmt.Errorf("extract: unsupported GLiNER variant (span_mode %q, subtoken_pooling %q, rnn %v, fuse_layers %v, post_fusion %q, labels_encoder %v)",
			hc.SpanMode, hc.SubtokenPool, hc.HasRNN, hc.FuseLayers, hc.PostFusion, hc.LabelsEncoder != nil)
	case c.DModel != hc.HiddenSize || c.DModel != c.Heads*c.DKV:
		return nil, fmt.Errorf("extract: d_model %d, hidden_size %d, heads %d x d_kv %d disagree (a projection layer is not supported)", c.DModel, hc.HiddenSize, c.Heads, c.DKV)
	}
	var added map[string]int32
	if ab, err := os.ReadFile(filepath.Join(dir, "added_tokens.json")); err == nil { // #nosec G304 -- a file of the checkpoint the caller names
		if err := json.Unmarshal(ab, &added); err != nil {
			return nil, fmt.Errorf("extract: added_tokens.json: %w", err)
		}
	}
	sep, ok := added["<<SEP>>"]
	if !ok {
		return nil, fmt.Errorf("extract: added_tokens.json has no <<SEP>>")
	}
	if ent, ok := added["<<ENT>>"]; ok && ent != hc.ClassToken {
		return nil, fmt.Errorf("extract: <<ENT>> id %d differs from class_token_index %d", ent, hc.ClassToken)
	}
	spm, err := os.ReadFile(filepath.Join(dir, "spiece.model")) // #nosec G304 -- a file of the checkpoint the caller names
	if err != nil {
		return nil, fmt.Errorf("extract: %w", err)
	}
	tok, err := text.LoadUnigramTokenizerFromSPM(spm)
	if err != nil {
		return nil, fmt.Errorf("extract: spiece.model: %w", err)
	}
	rd, err := safetensors.ParseFile(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		return nil, fmt.Errorf("extract: %w", err)
	}
	defer rd.Close()

	tok.DisableByteFallback() // gliner runs the Hugging Face fast tokenizer, which maps characters outside the vocabulary to <unk>
	b := &t5Backbone{c: ctx, eng: eng, drv: ctx.Driver, tok: tok, cfg: c, eosID: tok.SepID(), embType: eng.GemmWeightType()}
	fail := func(err error) (*LoadedGliner, error) {
		b.close()
		return nil, err
	}
	if b.eosID < 0 {
		b.eosID = 1
	}
	const pre = "token_rep_layer.bert_layer.model.encoder."
	upload := func(name string, n int) (backend.DevicePtr, error) {
		info, ok := rd.GetTensorInfo(name)
		if !ok {
			return nil, fmt.Errorf("extract: tensor %s not found", name)
		}
		var want uint64 = 1
		for _, d := range info.Dims {
			want *= d
		}
		if int(want) != n {
			return nil, fmt.Errorf("extract: tensor %s has %d elements, want %d", name, want, n)
		}
		v, err := rd.GetTensorFloat32(name)
		if err != nil {
			return nil, err
		}
		return uploadFloat32(b.drv, v)
	}
	H := c.DModel
	// token table: resident in the platform's GEMM weight type (fp16 on the GPUs, fp32 on the CPU)
	emb32, err := upload(pre+"embed_tokens.weight", c.Vocab*H)
	if err != nil {
		return fail(err)
	}
	if b.embType == backend.QUANT_FP_32 {
		b.embed = emb32
	} else {
		h, err := b.drv.Alloc(int64(c.Vocab*H) * 2)
		if err == nil {
			cv := prog.NewPlan(eng, ctx)
			cv.Call("ConvertF32ToF16", emb32, h, c.Vocab*H)
			err = cv.RunOnce()
		}
		_ = b.drv.Free(emb32)
		if err != nil {
			return fail(err)
		}
		b.embed = h
	}
	if b.finalLN, err = upload(pre+"final_layer_norm.weight", H); err != nil {
		return fail(err)
	}
	inner := c.Heads * c.DKV
	for l := 0; l < c.Layers; l++ {
		p := fmt.Sprintf("%sblock.%d.layer.", pre, l)
		var lw t5Layer
		for _, it := range []struct {
			dst  *backend.DevicePtr
			name string
			n    int
		}{
			{&lw.ln1, p + "0.layer_norm.weight", H},
			{&lw.wq, p + "0.SelfAttention.q.weight", inner * H},
			{&lw.wk, p + "0.SelfAttention.k.weight", inner * H},
			{&lw.wv, p + "0.SelfAttention.v.weight", inner * H},
			{&lw.wo, p + "0.SelfAttention.o.weight", H * inner},
			{&lw.ln2, p + "1.layer_norm.weight", H},
			{&lw.wi0, p + "1.DenseReluDense.wi_0.weight", c.DFF * H},
			{&lw.wi1, p + "1.DenseReluDense.wi_1.weight", c.DFF * H},
			{&lw.wff, p + "1.DenseReluDense.wo.weight", H * c.DFF},
		} {
			if *it.dst, err = upload(it.name, it.n); err != nil {
				b.layers = append(b.layers, lw)
				return fail(err)
			}
		}
		b.layers = append(b.layers, lw)
	}
	if b.relTab, err = upload(pre+"block.0.layer.0.SelfAttention.relative_attention_bias.weight", c.Buckets*c.Heads); err != nil {
		return fail(err)
	}
	// bias[d + D] = relTab[bucket(d)] for d in [-D, D]: the bucket index is bookkeeping (host ints), the gather runs on the device
	D := c.MaxDist
	idx := make([]int32, 2*D+1)
	for d := -D; d <= D; d++ {
		idx[d+D] = t5RelativeBucket(d, c.Buckets, c.MaxDist)
	}
	dIdx, err := uploadInt32(b.drv, idx)
	if err != nil {
		return fail(err)
	}
	defer func() { _ = b.drv.Free(dIdx) }()
	if b.bias, err = b.drv.Alloc(int64((2*D+1)*c.Heads) * 4); err != nil {
		return fail(err)
	}
	pl := prog.NewPlan(eng, ctx)
	pl.Call("BatchEmbeddingLookup", b.relTab, b.bias, dIdx, 2*D+1, c.Heads, backend.QUANT_FP_32, float32(1.0))
	if err := pl.RunOnce(); err != nil {
		return fail(err)
	}

	extra := glinerExtraConfig{ClassTokenIndex: hc.ClassToken, SepMarkerIndex: sep, GlinerHiddenSize: hc.HiddenSize, MaxWidth: hc.MaxWidth}
	g, err := loadGlinerHeads(ctx.Driver, extra, H, func(name string, n int) ([]float32, error) {
		v, err := rd.GetTensorFloat32(name)
		if err != nil {
			return nil, err
		}
		if len(v) != n {
			return nil, fmt.Errorf("extract: tensor %s has %d elements, want %d", name, len(v), n)
		}
		return v, nil
	}, false)
	if err != nil {
		return fail(err)
	}
	g.bb = b
	return g, nil
}

// t5Enc is the packed T5 encoder (its program is recorded by batchRT.encode).
type t5Enc struct {
	b *t5Backbone
}

func (b *t5Backbone) newEncoder(rt *batchRT) (packedEncoder, error) {
	if rt.wType != b.embType {
		return nil, fmt.Errorf("extract: token table has type %v, the GEMM weight type is %v", b.embType, rt.wType)
	}
	return &t5Enc{b: b}, nil
}

func (e *t5Enc) hidden() int { return e.b.cfg.DModel }

func (e *t5Enc) close() {}

// record: embedding, then per layer x += Attn(RMSNorm(x)); x += FF(RMSNorm(x)); finally RMSNorm. The result [T, d_model] is the
// final-norm output.
func (e *t5Enc) record(p *bp, ids backend.DevicePtr, T int, lay *backend.PackedLayout) backend.DevicePtr {
	b, c := e.b, e.b.cfg
	H := c.DModel
	x, xn, q, k, vv, ao, tmp := p.f32(T*H), p.f32(T*H), p.f32(T*H), p.f32(T*H), p.f32(T*H), p.f32(T*H), p.f32(T*H)
	gate, up := p.f32(T*c.DFF), p.f32(T*c.DFF)
	eps := float32(c.Eps)
	p.Call("BatchEmbeddingLookup", b.embed, x, ids, T, H, b.embType, float32(1.0))
	for _, lw := range b.layers {
		p.Call("RMSNorm", x, lw.ln1, xn, T, H, eps, backend.NORM_TYPE_STANDARD)
		p.gemm(xn, lw.wq, q, T, H, H)
		p.gemm(xn, lw.wk, k, T, H, H)
		p.gemm(xn, lw.wv, vv, T, H, H)
		p.Call("RelBiasAttentionPacked", q, k, vv, b.bias, ao, lay, c.Heads, c.DKV, c.MaxDist, float32(1))
		p.gemm(ao, lw.wo, tmp, T, H, H)
		p.ResidualAdd(x, tmp, T*H)
		p.Call("RMSNorm", x, lw.ln2, xn, T, H, eps, backend.NORM_TYPE_STANDARD)
		p.gemm(xn, lw.wi0, gate, T, H, c.DFF)
		p.gemm(xn, lw.wi1, up, T, H, c.DFF)
		p.Call("GeGLU", gate, up, gate, T*c.DFF)
		p.gemm(gate, lw.wff, tmp, T, c.DFF, H)
		p.ResidualAdd(x, tmp, T*H)
	}
	p.Call("RMSNorm", x, b.finalLN, xn, T, H, eps, backend.NORM_TYPE_STANDARD)
	return xn
}
