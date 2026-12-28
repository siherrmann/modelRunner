package diffusion

import (
	"context"
	"fmt"
	"math"
	"os"
	"sync"

	"github.com/siherrmann/gpuer/backend"
	gcompile "github.com/siherrmann/gpuer/core/engine/compile"
	ggraph "github.com/siherrmann/gpuer/core/engine/graph"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/graph/prog"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/diffusion/graphs"
)

const (
	// T5_MAX_DISTANCE is relative_attention_max_distance of every T5 checkpoint
	// (it is not stored in GGUF files).
	T5_MAX_DISTANCE = 128
	// T5_PAD_ID and T5_EOS_ID are the pad and end-of-sequence ids of the T5 vocabulary.
	T5_PAD_ID = 0
	T5_EOS_ID = 1
)

// T5Config is the architecture of a T5 encoder checkpoint.
type T5Config struct {
	Spec graphs.T5Spec
	// Buckets is the number of relative position buckets (32).
	Buckets int
	// Vocab is the number of rows of the token embedding table.
	Vocab int
	// SeqLen is the number of tokens the encoder runs on: prompts are padded
	// (with the pad id) or truncated to it, as FLUX does (max_sequence_length).
	SeqLen int
}

// t5ConfigFromGGUF reads the encoder shape from the t5encoder.* metadata of a
// GGUF checkpoint (llama.cpp's T5 encoder layout).
func t5ConfigFromGGUF(r *gguf.Reader, seqLen int) (T5Config, error) {
	if r == nil {
		return T5Config{}, fmt.Errorf("t5: no checkpoint")
	}
	if arch, _ := r.GetMetadataString("general.architecture"); arch != "t5encoder" {
		return T5Config{}, fmt.Errorf("t5: checkpoint architecture is %q, want t5encoder", arch)
	}
	u := func(key string) (int, error) {
		v, ok := r.GetMetadataUint32(key)
		if !ok || v == 0 {
			return 0, fmt.Errorf("t5: checkpoint lacks the metadata key %s", key)
		}
		return int(v), nil
	}
	var c T5Config
	var err error
	if c.Spec.Layers, err = u("t5encoder.block_count"); err != nil {
		return c, err
	}
	if c.Spec.Dim, err = u("t5encoder.embedding_length"); err != nil {
		return c, err
	}
	if c.Spec.Heads, err = u("t5encoder.attention.head_count"); err != nil {
		return c, err
	}
	if c.Spec.HeadDim, err = u("t5encoder.attention.key_length"); err != nil {
		return c, err
	}
	if c.Spec.FF, err = u("t5encoder.feed_forward_length"); err != nil {
		return c, err
	}
	if c.Buckets, err = u("t5encoder.attention.relative_buckets_count"); err != nil {
		return c, err
	}
	c.Spec.Eps = 1e-6
	if e, ok := r.GetMetadataFloat32("t5encoder.attention.layer_norm_rms_epsilon"); ok && e > 0 {
		c.Spec.Eps = e
	}
	if seqLen <= 0 {
		seqLen = 256
	}
	c.SeqLen = seqLen
	if t, ok := r.Tensors()["token_embd.weight"]; ok && len(t.Dims) == 2 {
		c.Vocab = intconv.To[int](t.Dims[1])
	}
	if c.Vocab <= 0 {
		return c, fmt.Errorf("t5: checkpoint lacks token_embd.weight")
	}
	return c, c.Spec.Validate()
}

// T5RelativeBucket returns the relative position bucket of a key at relative
// offset rel = keyPos - queryPos for a bidirectional encoder, as T5 buckets
// distances: half of the buckets for each direction, the first half of those
// exact, the rest logarithmically spaced up to maxDistance.
func T5RelativeBucket(rel, buckets, maxDistance int) int {
	n := buckets / 2
	bucket := 0
	if rel > 0 {
		bucket += n
	} else {
		rel = -rel
	}
	maxExact := n / 2
	if rel < maxExact {
		return bucket + rel
	}
	large := maxExact + int(math.Log(float64(rel)/float64(maxExact))/math.Log(float64(maxDistance)/float64(maxExact))*float64(n-maxExact))
	return bucket + min(large, n-1)
}

// T5BiasTable gathers the relative position bias [heads, seq, seq] from the
// learned bucket embedding table [buckets, heads]: entry (h, q, k) is
// table[bucket(k - q)][h]. It is index bookkeeping over the weights, built once.
func T5BiasTable(table []float32, buckets, heads, seq, maxDistance int) ([]float32, error) {
	if len(table) != buckets*heads {
		return nil, fmt.Errorf("t5: relative bias table has %d values, want %d buckets x %d heads", len(table), buckets, heads)
	}
	out := make([]float32, heads*seq*seq)
	for q := 0; q < seq; q++ {
		for k := 0; k < seq; k++ {
			b := T5RelativeBucket(k-q, buckets, maxDistance)
			for h := 0; h < heads; h++ {
				out[(h*seq+q)*seq+k] = table[b*heads+h]
			}
		}
	}
	return out, nil
}

// ggmlEmbedQuant maps a ggml tensor type to the quantisation of the device
// embedding lookup.
func ggmlEmbedQuant(t uint32) (backend.QuantType, error) {
	switch t {
	case 0:
		return backend.QUANT_FP_32, nil
	case 1:
		return backend.QUANT_FP_16, nil
	case 2:
		return backend.QUANT_Q_4_0, nil
	case 8:
		return backend.QUANT_Q_8_0, nil
	case 12:
		return backend.QUANT_Q_4_K, nil
	case 13:
		return backend.QUANT_Q_5_K, nil
	case 14:
		return backend.QUANT_Q_6_K, nil
	case 30:
		return backend.QUANT_BF_16, nil
	}
	return 0, fmt.Errorf("t5: token embedding stored as %s has no device lookup", ggmlTypeName(t))
}

// T5TextEncoder runs a T5 v1.1 encoder (FLUX/SD3 text conditioning: XXL, width
// 4096) from a GGUF checkpoint. The transformer is one compiled graph; the token
// embedding is gathered on the device from the quantised table.
type T5TextEncoder struct {
	Base   *core.BaseModelRunner
	Reader *gguf.Reader
	Config T5Config
	Driver backend.GPUDriver
	Engine backend.MathEngine
	Stream backend.Stream

	tokPath string
	tok     *text.UnigramTokenizer

	mu     sync.Mutex
	graph  *compiledT5
	dTable backend.DevicePtr

	// embProg gathers the token embeddings of one prompt (one program, replayed per prompt); embSeq is its sequence length.
	embProg       *prog.Compiled
	embIn, embOut backend.DevicePtr
}

type compiledT5 struct {
	g       *ggraph.Graph
	h       *graphs.T5Handles
	weights *ggufWeights
}

// NewT5TextEncoder returns an encoder for the T5 encoder checkpoint r. seqLen is
// the padded sequence length (0 selects 256, the FLUX.1-schnell setting).
func NewT5TextEncoder(base *core.BaseModelRunner, r *gguf.Reader, seqLen int) (*T5TextEncoder, error) {
	cfg, err := t5ConfigFromGGUF(r, seqLen)
	if err != nil {
		return nil, err
	}
	t := &T5TextEncoder{Base: base, Reader: r, Config: cfg}
	if base != nil && base.Gpuer != nil {
		t.Driver = base.Gpuer.Driver
		t.Engine = base.Gpuer.Engine
	}
	return t, nil
}

// SetTokenizerFile sets the SentencePiece model (spiece.model) used to tokenise prompts.
func (t *T5TextEncoder) SetTokenizerFile(path string) {
	t.tokPath = path
	t.tok = nil
}

func (t *T5TextEncoder) tokenizer() (*text.UnigramTokenizer, error) {
	if t.tok != nil {
		return t.tok, nil
	}
	if t.tokPath == "" {
		return nil, fmt.Errorf("t5: no tokenizer model set (spiece.model)")
	}
	data, err := os.ReadFile(t.tokPath)
	if err != nil {
		return nil, fmt.Errorf("t5 tokenizer: %w", err)
	}
	tok, err := text.LoadUnigramTokenizerFromSPM(data)
	if err != nil {
		return nil, fmt.Errorf("t5 tokenizer %s: %w", t.tokPath, err)
	}
	if tok.VocabSize() > t.Config.Vocab {
		return nil, fmt.Errorf("t5 tokenizer %s has %d pieces but the checkpoint embeds only %d", t.tokPath, tok.VocabSize(), t.Config.Vocab)
	}
	t.tok = tok
	return tok, nil
}

// Tokenize returns the SeqLen ids of a prompt: the pieces, the end-of-sequence
// id and then pad ids; a prompt longer than the sequence is truncated and still
// ends with the end-of-sequence id.
func (t *T5TextEncoder) Tokenize(prompt string) ([]int32, error) {
	tok, err := t.tokenizer()
	if err != nil {
		return nil, err
	}
	ids, err := tok.Encode(prompt, false, false)
	if err != nil {
		return nil, err
	}
	if len(ids) > t.Config.SeqLen-1 {
		ids = ids[:t.Config.SeqLen-1]
	}
	out := make([]int32, t.Config.SeqLen)
	copy(out, ids)
	out[len(ids)] = T5_EOS_ID
	for i := len(ids) + 1; i < len(out); i++ {
		out[i] = T5_PAD_ID
	}
	return out, nil
}

// weights resolves the encoder weights.
func (t *T5TextEncoder) resolve() (*graphs.T5Weights, *ggufWeights, error) {
	s := t.Config.Spec
	w := newGGUFWeights(t.Base, t.Reader)
	tw := &graphs.T5Weights{FinalNorm: w.f32("enc.output_norm.weight", s.Dim)}
	for i := 0; i < s.Layers; i++ {
		p := fmt.Sprintf("enc.blk.%d.", i)
		tw.Layers = append(tw.Layers, graphs.T5Layer{
			AttnNorm: w.f32(p+"attn_norm.weight", s.Dim),
			Q:        w.linear(p+"attn_q", s.Dim, s.Inner(), false),
			K:        w.linear(p+"attn_k", s.Dim, s.Inner(), false),
			V:        w.linear(p+"attn_v", s.Dim, s.Inner(), false),
			O:        w.linear(p+"attn_o", s.Inner(), s.Dim, false),
			FFNorm:   w.f32(p+"ffn_norm.weight", s.Dim),
			Gate:     w.linear(p+"ffn_gate", s.Dim, s.FF, false),
			Up:       w.linear(p+"ffn_up", s.Dim, s.FF, false),
			Dn:       w.linear(p+"ffn_down", s.FF, s.Dim, false),
		})
	}
	if err := w.err("t5 checkpoint"); err != nil {
		return nil, nil, err
	}
	return tw, w, nil
}

// build compiles the encoder graph and uploads the relative position bias.
func (t *T5TextEncoder) build() (*compiledT5, error) {
	if t.Driver == nil || t.Engine == nil {
		return nil, fmt.Errorf("t5: encoder needs a GPU driver and math engine")
	}
	mp, ok := t.Engine.(moduleProvider)
	if !ok {
		return nil, fmt.Errorf("t5: math engine does not expose Module()")
	}
	tw, gw, err := t.resolve()
	if err != nil {
		return nil, err
	}
	s := t.Config.Spec
	rel, err := t.Reader.GetTensorFloat32("enc.blk.0.attn_rel_b.weight")
	if err != nil {
		return nil, fmt.Errorf("t5: relative position bias: %w", err)
	}
	bias, err := T5BiasTable(rel, t.Config.Buckets, s.Heads, t.Config.SeqLen, T5_MAX_DISTANCE)
	if err != nil {
		return nil, err
	}

	exec := &ggraph.PlannedExecutor{Driver: t.Driver, Module: mp.Module()}
	g := ggraph.NewGraph(exec, t.Stream)
	var h *graphs.T5Handles
	prog, err := graphs.BuildProgram(g, func(bg *graphs.Builder) error {
		var berr error
		h, berr = bg.BuildT5Encoder(tw, s, t.Config.SeqLen)
		return berr
	})
	if err != nil {
		return nil, err
	}
	if err := g.Materialize(t.Driver, gcompile.PlannedBuffers{}); err != nil {
		return nil, err
	}
	if err := g.Stage(t.Driver, h.Bias, bias); err != nil {
		g.ReleasePools(t.Driver)
		return nil, fmt.Errorf("t5: stage relative position bias: %w", err)
	}
	g.StartPlanned().AddProgram("t5", prog)
	return &compiledT5{g: g, h: h, weights: gw}, nil
}

// uploadTable copies the raw quantised token embedding table to the device.
func (t *T5TextEncoder) uploadTable() error {
	if t.dTable != nil {
		return nil
	}
	info, ok := t.Reader.Tensors()["token_embd.weight"]
	if !ok {
		return fmt.Errorf("t5: checkpoint lacks token_embd.weight")
	}
	if int64(len(info.Data)) < intconv.To[int64](info.SizeInBytes) {
		return fmt.Errorf("t5: token_embd.weight is truncated (%d of %d bytes)", len(info.Data), info.SizeInBytes)
	}
	p, err := t.Driver.Alloc(intconv.To[int64](info.SizeInBytes))
	if err != nil {
		return fmt.Errorf("t5: alloc token embedding table (%d bytes): %w", info.SizeInBytes, err)
	}
	if err := t.Driver.MemcpyH2D(p, info.Data[:info.SizeInBytes]); err != nil {
		_ = t.Driver.Free(p)
		return fmt.Errorf("t5: upload token embedding table: %w", err)
	}
	t.dTable = p
	return nil
}

// EncodePrompt encodes the prompt and returns the device buffer holding the
// [SeqLen, Dim] encoder output. The caller frees it with the driver.
func (t *T5TextEncoder) EncodePrompt(ctx context.Context, prompt string) (backend.DevicePtr, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	ids, err := t.Tokenize(prompt)
	if err != nil {
		return nil, err
	}
	return t.EncodeTokens(ids)
}

// EncodeTokens runs the encoder on SeqLen token ids.
func (t *T5TextEncoder) EncodeTokens(ids []int32) (backend.DevicePtr, error) {
	cfg := t.Config
	if len(ids) != cfg.SeqLen {
		return nil, fmt.Errorf("t5: %d token ids, the encoder runs on %d", len(ids), cfg.SeqLen)
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.Driver == nil || t.Engine == nil {
		return nil, fmt.Errorf("t5: encoder needs a GPU driver and math engine")
	}
	if t.graph == nil {
		built, err := t.build()
		if err != nil {
			return nil, err
		}
		t.graph = built
	}
	if err := t.uploadTable(); err != nil {
		return nil, err
	}
	qt, err := ggmlEmbedQuant(t.Reader.Tensors()["token_embd.weight"].Type)
	if err != nil {
		return nil, err
	}

	dim := cfg.Spec.Dim
	for _, id := range ids {
		if id < 0 || int(id) >= cfg.Vocab {
			return nil, fmt.Errorf("t5: token id %d outside the %d-entry vocabulary", id, cfg.Vocab)
		}
	}
	if t.embProg == nil {
		p := prog.NewPlan(t.Engine, backend.DriverContext{Driver: t.Driver, Stream: t.Stream})
		in, out := p.Input(int64(cfg.SeqLen)*4), p.Input(int64(cfg.SeqLen*dim)*4)
		p.Call("BatchEmbeddingLookup", t.dTable, out, in, cfg.SeqLen, dim, qt, float32(1))
		built, err := p.Build()
		if err != nil {
			return nil, fmt.Errorf("t5: embedding program: %w", err)
		}
		t.embProg, t.embIn, t.embOut = built, in, out
	}
	if err := t.Driver.MemcpyH2D(t.embProg.Ptr(t.embIn), prog.Int32Bytes(ids)); err != nil {
		return nil, fmt.Errorf("t5: upload token ids: %w", err)
	}
	if err := t.embProg.Run(); err != nil {
		return nil, fmt.Errorf("t5: embedding lookup: %w", err)
	}
	dEmb := t.embProg.Ptr(t.embOut)
	if err := t.Driver.SynchronizeDevice(); err != nil {
		return nil, err
	}
	g, h := t.graph.g, t.graph.h
	if err := g.StageDevice(t.Driver, h.Embeddings, dEmb, cfg.SeqLen*dim); err != nil {
		return nil, fmt.Errorf("t5: stage embeddings: %w", err)
	}
	if err := g.Rewind().ExecutePlanned(); err != nil {
		return nil, err
	}
	out, err := t.Driver.Alloc(int64(cfg.SeqLen * dim * 4))
	if err != nil {
		return nil, fmt.Errorf("t5: alloc output: %w", err)
	}
	if err := t.Driver.MemcpyD2D(out, 0, g.View(h.Out, cfg.SeqLen*dim), 0, int64(cfg.SeqLen*dim*4)); err != nil {
		_ = t.Driver.Free(out)
		return nil, fmt.Errorf("t5: read output: %w", err)
	}
	return out, nil
}

// Unload frees the device memory of the encoder (compiled weights and the
// embedding table); the next prompt rebuilds it from the checkpoint.
func (t *T5TextEncoder) Unload() {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.graph != nil && t.Driver != nil {
		t.graph.g.ReleasePools(t.Driver)
	}
	t.embProg.Release()
	t.embProg, t.embIn, t.embOut = nil, nil, nil
	t.graph = nil
	if t.dTable != nil && t.Driver != nil {
		_ = t.Driver.Free(t.dTable)
	}
	t.dTable = nil
}

// Close releases the encoder.
func (t *T5TextEncoder) Close() error {
	t.Unload()
	return nil
}
