package diffusion

import (
	"context"
	"fmt"
	"sync"

	"github.com/siherrmann/gpuer/backend"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/formats/resolver"
	"github.com/siherrmann/modelrunner/core/graph/prog"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/model"
)

// CLIPConfig is the shape of a CLIP text transformer. The zero value is the
// SD 1.5 text encoder (OpenAI CLIP ViT-L/14, 12 layers, width 768).
type CLIPConfig struct {
	Hidden, Heads, Layers, MLP, SeqLen int
	// ExactGELU selects the erf GELU (OpenCLIP bigG, hidden_act "gelu") instead of
	// the quick GELU of OpenAI CLIP.
	ExactGELU bool
	// ProjDim > 0 adds the text projection (weight ProjName, no bias) and a pooled
	// output: the projected final-norm hidden state at the end-of-text position.
	ProjDim  int
	ProjName string
	// Penultimate makes the encoder return the hidden state before the last layer,
	// without the final norm (diffusers hidden_states[-2], what SDXL conditions on).
	Penultimate bool
}

// withDefaults fills the SD 1.5 values into the unset fields.
func (cfg CLIPConfig) withDefaults() CLIPConfig {
	if cfg.Hidden == 0 {
		cfg.Hidden = 768
	}
	if cfg.Heads == 0 {
		cfg.Heads = 12
	}
	if cfg.Layers == 0 {
		cfg.Layers = 12
	}
	if cfg.MLP == 0 {
		cfg.MLP = 3072
	}
	if cfg.SeqLen == 0 {
		cfg.SeqLen = 77
	}
	if cfg.ProjDim > 0 && cfg.ProjName == "" {
		cfg.ProjName = "text_projection.weight"
	}
	return cfg
}

// clipDefaultPrefix is where the SD 1.5 checkpoints keep the CLIP text model.
const clipDefaultPrefix = "cond_stage_model.transformer.text_model"

// CLIPTextEncoder computes prompt text conditioning embeddings (77 x hidden) from text model weights.
type CLIPTextEncoder struct {
	// graphCache holds the compiled ICB encoder; see runCLIPGraph.
	graphCache clipGraphCache

	Base       *core.BaseModelRunner
	GGUFReader *gguf.Reader
	Resolver   *resolver.Resolver
	Spec       *model.ModelSpec
	Weights    *core.WeightManager
	BufferPool *gkvcache.BufferPool
	Driver     backend.GPUDriver
	Engine     backend.MathEngine
	Stream     backend.Stream
	VocabPath  string
	MergesPath string
	// ModelPath is the checkpoint the encoder was loaded from; the tokenizer
	// vocabulary is searched next to it (see text.ResolveCLIPVocabulary).
	ModelPath string
	// Config is the transformer shape; the zero value is SD 1.5.
	Config CLIPConfig
	// Prefix is the weight-name prefix of the text model; empty selects the SD 1.5
	// checkpoint layout, "text_model" the diffusers layout.
	Prefix   string
	padToken *int
	tok      *text.CLIPTokenizer
	resolved *clipPreResolvedWeights

	// embProg is the compiled embedding stage (token lookup + position add); built on first use, released with the weights.
	embMu         sync.Mutex
	embProg       *prog.Compiled
	embIn, embOut backend.DevicePtr
}

// TODO: add comment
func (c *CLIPTextEncoder) SetVocabularyFiles(vocabPath, mergesPath string) {
	c.VocabPath = vocabPath
	c.MergesPath = mergesPath
	c.tok = nil
}

// SetPadToken sets the id the tokenizer fills the sequence with after the end
// token (OpenCLIP bigG pads with 0, OpenAI CLIP with the end token).
func (c *CLIPTextEncoder) SetPadToken(id int) {
	c.padToken = &id
	c.tok = nil
}

// cfg returns the transformer shape with the SD 1.5 defaults filled in.
func (c *CLIPTextEncoder) cfg() CLIPConfig { return c.Config.withDefaults() }

// weightName returns the full checkpoint name of a tensor of the text model.
func (c *CLIPTextEncoder) weightName(suffix string) string {
	p := c.Prefix
	if p == "" {
		p = clipDefaultPrefix
	}
	return p + "." + suffix
}

// Tokenizer returns the tokenizer of the encoder, loading the vocabulary on first
// use. A vocabulary that cannot be found is an error naming the searched locations.
func (c *CLIPTextEncoder) Tokenizer() (*text.CLIPTokenizer, error) {
	if c.tok != nil {
		return c.tok, nil
	}
	tok, err := text.LoadCLIPTokenizer(text.CLIPVocabSearch{Vocab: c.VocabPath, Merges: c.MergesPath, ModelPath: c.ModelPath})
	if err != nil {
		return nil, fmt.Errorf("CLIP tokenizer: %w", err)
	}
	if c.padToken != nil {
		tok.SetPadToken(*c.padToken)
	}
	c.tok = tok
	return tok, nil
}

// TODO: add comment
func NewCLIPTextEncoderWithProvider(base *core.BaseModelRunner, provider core.TensorFloat32Provider) *CLIPTextEncoder {
	var res *resolver.Resolver
	if provider != nil {
		res = resolver.NewResolver(provider)
	}
	c := &CLIPTextEncoder{
		Base:     base,
		Resolver: res,
		Spec:     model.PresetSD15(),
		Weights:  core.NewWeightManagerWithProvider(base, provider, res),
	}
	if r, ok := provider.(*gguf.Reader); ok {
		c.GGUFReader = r
	}

	if base != nil && base.Gpuer != nil {
		c.Driver = base.Gpuer.Driver
		c.Engine = base.Gpuer.Engine
		if c.Driver != nil {
			c.BufferPool = gkvcache.NewBufferPool(c.Driver)
		}
	}

	return c
}

// TODO: add comment
func NewCLIPTextEncoder(base *core.BaseModelRunner, reader *gguf.Reader) *CLIPTextEncoder {
	return NewCLIPTextEncoderWithProvider(base, reader)
}

func (c *CLIPTextEncoder) gpuCtx() core.GPUContext {
	return core.GPUContext{
		Driver:     c.Driver,
		Stream:     c.Stream,
		BufferPool: c.BufferPool,
		Weights:    c.Weights,
	}
}

func (c *CLIPTextEncoder) FreeBufForTest(ptr backend.DevicePtr) {
	c.gpuCtx().FreeBuf(ptr)
}

func (c *CLIPTextEncoder) initPreResolved() *clipPreResolvedWeights {
	if c.resolved != nil {
		return c.resolved
	}
	cfg := c.cfg()
	r := &clipPreResolvedWeights{}
	r.TokEmb, _ = c.Weights.GetTensor(c.weightName("embeddings.token_embedding.weight"))
	r.PosEmb, _ = c.Weights.GetTensor(c.weightName("embeddings.position_embedding.weight"))

	numLayers := cfg.Layers
	r.LN1W = make([]backend.DevicePtr, numLayers)
	r.LN1B = make([]backend.DevicePtr, numLayers)
	r.QW = make([]backend.DevicePtr, numLayers)
	r.QB = make([]backend.DevicePtr, numLayers)
	r.KW = make([]backend.DevicePtr, numLayers)
	r.KB = make([]backend.DevicePtr, numLayers)
	r.VW = make([]backend.DevicePtr, numLayers)
	r.VB = make([]backend.DevicePtr, numLayers)
	r.OutW = make([]backend.DevicePtr, numLayers)
	r.OutB = make([]backend.DevicePtr, numLayers)

	r.LN2W = make([]backend.DevicePtr, numLayers)
	r.LN2B = make([]backend.DevicePtr, numLayers)
	r.MLP1W = make([]backend.DevicePtr, numLayers)
	r.MLP1B = make([]backend.DevicePtr, numLayers)
	r.MLP2W = make([]backend.DevicePtr, numLayers)
	r.MLP2B = make([]backend.DevicePtr, numLayers)

	for layer := 0; layer < numLayers; layer++ {
		prefix := c.weightName(fmt.Sprintf("encoder.layers.%d", layer))
		r.LN1W[layer], r.LN1B[layer] = c.Weights.ResolveNorm(prefix + ".layer_norm1")
		r.QW[layer], r.QB[layer] = c.Weights.ResolveConv2D(prefix + ".self_attn.q_proj")
		r.KW[layer], r.KB[layer] = c.Weights.ResolveConv2D(prefix + ".self_attn.k_proj")
		r.VW[layer], r.VB[layer] = c.Weights.ResolveConv2D(prefix + ".self_attn.v_proj")
		r.OutW[layer], r.OutB[layer] = c.Weights.ResolveConv2D(prefix + ".self_attn.out_proj")

		r.LN2W[layer], r.LN2B[layer] = c.Weights.ResolveNorm(prefix + ".layer_norm2")
		r.MLP1W[layer], r.MLP1B[layer] = c.Weights.ResolveConv2D(prefix + ".mlp.fc1")
		r.MLP2W[layer], r.MLP2B[layer] = c.Weights.ResolveConv2D(prefix + ".mlp.fc2")
	}

	r.FinalNormW, r.FinalNormB = c.Weights.ResolveNorm(c.weightName("final_layer_norm"))
	if cfg.ProjDim > 0 {
		r.ProjW = c.Weights.GetGPUWeight(cfg.ProjName)
	}

	c.resolved = r
	return c.resolved
}

// TODO: add comment
func (c *CLIPTextEncoder) EncodePromptDev(ctx context.Context, prompt string) (backend.DevicePtr, error) {
	tok, err := c.Tokenizer()
	if err != nil {
		return nil, err
	}
	tokens := tok.Tokenize(prompt)
	return c.EncodeTokensDev(tokens, prompt)
}

// embedTokens looks the tokens up in the token embedding table and adds the
// position embeddings, on the device (one compiled program: lookup of all
// positions, position add). The caller frees the returned buffer.
func (c *CLIPTextEncoder) embedTokens(tokens []int) (backend.DevicePtr, error) {
	if c.Driver == nil || c.Engine == nil || c.Weights == nil {
		return nil, fmt.Errorf("CLIP GPU text encoder requires GPUDriver and MathEngine")
	}

	c.initPreResolved()

	cfg := c.cfg()
	embDim := cfg.Hidden
	seqLen := cfg.SeqLen
	totalElements := seqLen * embDim
	endID := 49407

	dTokEmb := c.Weights.GetEagerGPUWeight(c.weightName("embeddings.token_embedding.weight"))
	dPosEmb := c.Weights.GetEagerGPUWeight(c.weightName("embeddings.position_embedding.weight"))

	nnCtx := c.gpuCtx()

	dEmbeddings, errAlloc := nnCtx.AllocBuf(int64(totalElements * 4))
	if errAlloc != nil || dEmbeddings == nil {
		return nil, fmt.Errorf("CLIP alloc embeddings failed: %v", errAlloc)
	}
	if dTokEmb == nil {
		if err := c.Driver.MemcpyH2D(dEmbeddings, make([]byte, totalElements*4)); err != nil {
			nnCtx.FreeBuf(dEmbeddings)
			return nil, fmt.Errorf("CLIP zero-init embeddings failed: %w", err)
		}
		return dEmbeddings, nil
	}

	ids := make([]int32, seqLen)
	for i := range ids {
		tokID := endID
		if i < len(tokens) {
			tokID = tokens[i]
		}
		if tokID < 0 || tokID >= 49408 {
			tokID = endID
		}
		ids[i] = int32(tokID)
	}

	c.embMu.Lock()
	defer c.embMu.Unlock()
	if c.embProg == nil {
		p := prog.NewPlan(c.Engine, nnCtx.DriverContext())
		in, out := p.Input(int64(seqLen)*4), p.Input(int64(totalElements)*4)
		p.Call("BatchEmbeddingLookup", dTokEmb, out, in, seqLen, embDim, backend.QUANT_FP_32, float32(1.0))
		if dPosEmb != nil {
			p.Add(out, dPosEmb.Offset(0, int64(totalElements)*4), out, totalElements)
		}
		built, err := p.Build()
		if err != nil {
			nnCtx.FreeBuf(dEmbeddings)
			return nil, fmt.Errorf("CLIP embedding program: %w", err)
		}
		c.embProg, c.embIn, c.embOut = built, in, out
	}
	if err := c.Driver.MemcpyH2D(c.embProg.Ptr(c.embIn), i32Bytes(ids)); err != nil {
		nnCtx.FreeBuf(dEmbeddings)
		return nil, fmt.Errorf("CLIP upload token ids failed: %w", err)
	}
	if err := c.embProg.Run(); err != nil {
		nnCtx.FreeBuf(dEmbeddings)
		return nil, fmt.Errorf("CLIP token+position embedding failed: %w", err)
	}
	if err := c.Driver.MemcpyD2D(dEmbeddings, 0, c.embProg.Ptr(c.embOut), 0, int64(totalElements)*4); err != nil {
		nnCtx.FreeBuf(dEmbeddings)
		return nil, err
	}
	return dEmbeddings, nil
}

// TODO: add comment
func (c *CLIPTextEncoder) EncodeTokensDev(tokens []int, prompt string) (backend.DevicePtr, error) {
	if c.cfg().Penultimate {
		return nil, fmt.Errorf("CLIP: this encoder runs in the penultimate-layer mode, use EncodeSDXLTokens")
	}
	dEmbeddings, err := c.embedTokens(tokens)
	if err != nil {
		return nil, err
	}
	defer c.gpuCtx().FreeBuf(dEmbeddings)

	return c.runCLIPGraph(dEmbeddings)
}

// EncodeSDXLTokens runs the text encoder in the SDXL conditioning mode and returns
// the hidden state of the layer before the last one (SeqLen x Hidden, no final
// norm) and, for an encoder with a text projection, the pooled output: the
// projected final-norm state at position eos (ProjDim floats; nil without a
// projection). The caller frees both buffers.
func (c *CLIPTextEncoder) EncodeSDXLTokens(tokens []int, eos int) (hidden, pooled backend.DevicePtr, err error) {
	cfg := c.cfg()
	if !cfg.Penultimate {
		return nil, nil, fmt.Errorf("CLIP: EncodeSDXLTokens needs Config.Penultimate")
	}
	if eos < 0 || eos >= cfg.SeqLen {
		return nil, nil, fmt.Errorf("CLIP: end-of-text position %d outside the %d-token sequence", eos, cfg.SeqLen)
	}
	dEmbeddings, err := c.embedTokens(tokens)
	if err != nil {
		return nil, nil, err
	}
	defer c.gpuCtx().FreeBuf(dEmbeddings)
	_, hidden, pooled, err = c.runCLIPGraphOutputs(dEmbeddings, eos)
	return hidden, pooled, err
}

// TODO: add comment
func (c *CLIPTextEncoder) EncodePrompt(prompt string) ([]float32, error) {
	dEmb, err := c.EncodePromptDev(context.Background(), prompt)
	if err != nil || dEmb == nil {
		return nil, err
	}
	defer c.gpuCtx().FreeBuf(dEmb)
	if c.Stream != nil {
		_ = c.Driver.CommitDeferred(c.Stream)
	}
	outBytes := make([]byte, 77*768*4)
	if errMem := c.Driver.MemcpyD2H(outBytes, dEmb); errMem != nil {
		return nil, errMem
	}
	return core.BytesToFloat32(outBytes), nil
}

// TODO: add comment
func (c *CLIPTextEncoder) EncodePromptPair(prompt, negativePrompt string) (backend.DevicePtr, backend.DevicePtr, error) {
	dCond, err1 := c.EncodePromptDev(context.Background(), prompt)
	if err1 != nil {
		return nil, nil, err1
	}
	dUncond, err2 := c.EncodePromptDev(context.Background(), negativePrompt)
	if err2 != nil {
		c.gpuCtx().FreeBuf(dCond)
		return nil, nil, err2
	}
	return dCond, dUncond, nil
}

// Unload frees the weights and the compiled program of the encoder; the next
// prompt reloads them from the checkpoint.
func (c *CLIPTextEncoder) Unload() {
	c.ReleaseCompiled()
	if c.Weights != nil {
		c.Weights.Free()
	}
	c.resolved = nil
}

// TODO: add comment
func (c *CLIPTextEncoder) Close() error {
	c.ReleaseCompiled()
	if c.Weights != nil {
		c.Weights.Free()
	}
	return nil
}

func i32Bytes(s []int32) []byte { return prog.Int32Bytes(s) }
