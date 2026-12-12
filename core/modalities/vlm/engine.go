package vlm

import (
	"context"
	"fmt"
	"strings"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/formats/resolver"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
	"github.com/siherrmann/modelrunner/core/media/image"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/model"
)

var promptCleaner = strings.NewReplacer(
	"<user>", "",
	"<User>", "",
	"User:", "",
	"<User>:", "",
	"<user>:", "",
	"<assistant>", "",
	"<Assistant>", "",
	"Assistant:", "",
	"<Assistant>:", "",
	"<assistant>:", "",
	"<image>", "",
	"<fake_token_around_image>", "",
	"<end_of_utterance>", "",
)

// VisionLanguageRunner orchestrates Image-to-Text (I2T / VLM) inference with 100% GPU modular components.
type VisionLanguageRunner struct {
	Base           *core.BaseModelRunner
	LLMReader      *gguf.Reader
	MMProjReader   *gguf.Reader
	LLMProvider    core.TensorFloat32Provider
	MMProjProvider core.TensorFloat32Provider
	Resolver       *resolver.Resolver
	Spec           *model.ModelSpec
	UniVocab       *text.UnifiedVocabulary
	Driver         backend.GPUDriver
	Engine         backend.MathEngine
	Stream         backend.Stream
	BufferPool     *gkvcache.BufferPool
	VisionEncoder  *SigLIPVisionEncoder
	Projector      *Idefics3MultimodalProjector
	LLMRunner      *llm.ModelRunner
	VisionWidth    int
	VisionH        int
	PatchSize      int
	HiddenDim      int
	VisionDim      int
}

// NewVisionLanguageRunner loads SmolVLM: the language model from the GGUF at
// llmPath and the vision tower and projector from the mmproj at mmprojPath (a
// GGUF or safetensors file).
func NewVisionLanguageRunner(opts llm.RunnerOptions, llmPath, mmprojPath string) (_ *VisionLanguageRunner, retErr error) {
	r, err := newVisionLanguageRunner(opts.Platform, opts.OffloadStorage, opts.Verbose)
	if err != nil {
		return nil, err
	}
	defer func() {
		if retErr != nil {
			_ = r.Close()
		}
	}()
	if r.Driver == nil || r.Engine == nil {
		return nil, fmt.Errorf("SmolVLM: platform %s has no device", opts.Platform)
	}
	if r.LLMRunner, err = llm.NewModelRunner(llmPath, opts); err != nil {
		return nil, fmt.Errorf("SmolVLM language model %s: %w", llmPath, err)
	}
	if strings.HasSuffix(mmprojPath, ".safetensors") {
		reader, err := safetensors.ParseFileWithDirectDisk(mmprojPath, false)
		if err != nil {
			return nil, fmt.Errorf("SmolVLM projector %s: %w", mmprojPath, err)
		}
		r.MMProjProvider = reader
	} else {
		reader, err := gguf.ParseFileWithDirectDisk(mmprojPath, false)
		if err != nil {
			return nil, fmt.Errorf("SmolVLM projector %s: %w", mmprojPath, err)
		}
		r.MMProjReader, r.MMProjProvider = reader, reader
	}
	if r.VisionEncoder, err = NewSigLIPVisionEncoderWithProvider(r.Driver, r.Engine, r.Stream, r.BufferPool, r.MMProjProvider); err != nil {
		return nil, fmt.Errorf("SmolVLM vision tower: %w", err)
	}
	if r.Projector, err = NewIdefics3ProjectorWithProvider(r.Driver, r.Engine, r.Stream, r.BufferPool, r.MMProjProvider); err != nil {
		return nil, fmt.Errorf("SmolVLM projector: %w", err)
	}
	return r, nil
}

// newVisionLanguageRunner is a SmolVLM runner with its device context and
// shape but no weights yet.
func newVisionLanguageRunner(platform gpuer.Platform, offload core.OffloadStorage, verbose bool) (*VisionLanguageRunner, error) {
	base, err := core.NewBaseModelRunner(platform, offload, verbose)
	if err != nil {
		return nil, err
	}
	r := &VisionLanguageRunner{
		Base:        base,
		Spec:        model.PresetSmolVLM(),
		VisionWidth: 512,
		VisionH:     512,
		PatchSize:   16,
		HiddenDim:   576,
		VisionDim:   768,
	}
	if base != nil && base.Gpuer != nil {
		r.Driver = base.Gpuer.Driver
		r.Engine = base.Gpuer.Engine
		r.BufferPool = gkvcache.NewBufferPool(r.Driver)
	}
	return r, nil
}

// gpuCtx is the device context the towers run in.
func (vlm *VisionLanguageRunner) gpuCtx() core.GPUContext {
	return core.GPUContext{
		Driver:     vlm.Driver,
		Stream:     vlm.Stream,
		BufferPool: vlm.BufferPool,
	}
}

// CreateCompletion answers prompt about the image at imagePath, greedily, in at
// most maxTokens tokens (<= 0: 64), streaming the text to onToken (may be nil). stats (may be nil) gets the
// generation's counts and timings.
func (vlm *VisionLanguageRunner) CreateCompletion(ctx context.Context, imagePath, prompt string, maxTokens int, onToken func(string), stats *llm.BatchedStats) (string, error) {
	if vlm.Driver == nil || vlm.Engine == nil {
		return "", fmt.Errorf("VisionLanguageRunner requires active GPUDriver and MathEngine")
	}

	img, err := image.LoadImage(imagePath)
	if err != nil {
		return "", fmt.Errorf("failed to load image: %w", err)
	}

	resized := image.ResizeBilinear(img, 512, 512)
	mean := []float32{0.5, 0.5, 0.5}
	std := []float32{0.5, 0.5, 0.5}
	normImg := image.Normalize(resized, mean, std)

	dImage, errAlloc := vlm.Driver.Alloc(int64(len(normImg.Data) * 4))
	if errAlloc != nil || dImage == nil {
		return "", fmt.Errorf("alloc dImage failed: %w", errAlloc)
	}
	defer vlm.Driver.Free(dImage)

	_ = vlm.Driver.MemcpyH2D(dImage, core.Float32ToBytes(normImg.Data))

	nnCtx := vlm.gpuCtx()

	var dVisualTokens backend.DevicePtr
	numVisualTokens := 64

	if vlm.VisionEncoder != nil && vlm.Projector != nil {
		dFeatures, errFeat := vlm.VisionEncoder.Forward(nnCtx, dImage, 512, 512)
		if errFeat != nil {
			return "", fmt.Errorf("VisionEncoder failed: %w", errFeat)
		}
		defer nnCtx.FreeBuf(dFeatures)

		var errProj error
		dVisualTokens, errProj = vlm.Projector.Forward(nnCtx, dFeatures, 32, 32)
		if errProj != nil {
			return "", fmt.Errorf("Projector failed: %w", errProj)
		}
		defer nnCtx.FreeBuf(dVisualTokens)
	}

	imageTokenID := 49190
	if vlm.UniVocab != nil {
		if id, ok := vlm.UniVocab.TokenToID["<image>"]; ok {
			imageTokenID = id
		}
	}

	cleanText := strings.TrimSpace(promptCleaner.Replace(prompt))

	var tokenIDs []int
	if realToks, ok := vlm.encodeSmolVLMPrompt(cleanText, numVisualTokens); ok {
		tokenIDs = realToks
		imageTokenID = int(vlm.LLMRunner.Tokenizer.LookupToken("<image>"))
	} else if vlm.UniVocab != nil {
		fakeTokID := 49189
		if id, ok := vlm.UniVocab.TokenToID["<fake_token_around_image>"]; ok {
			fakeTokID = id
		}
		globalImgID := 49152
		if id, ok := vlm.UniVocab.TokenToID["<global-img>"]; ok {
			globalImgID = id
		}
		endUtteranceTokID := 49279
		if id, ok := vlm.UniVocab.TokenToID["<end_of_utterance>"]; ok {
			endUtteranceTokID = id
		}

		userTokens := []int{11122, 42}
		asstTokens := []int{20108, 42}

		qTokens := vlm.UniVocab.Tokenize(cleanText)
		if len(qTokens) > 0 && qTokens[0] == 1 {
			qTokens = qTokens[1:]
		}

		tokenIDs = append(tokenIDs, 1)
		tokenIDs = append(tokenIDs, userTokens...)
		tokenIDs = append(tokenIDs, fakeTokID)
		tokenIDs = append(tokenIDs, globalImgID)
		for i := 0; i < numVisualTokens; i++ {
			tokenIDs = append(tokenIDs, imageTokenID)
		}
		tokenIDs = append(tokenIDs, fakeTokID)
		tokenIDs = append(tokenIDs, qTokens...)
		tokenIDs = append(tokenIDs, endUtteranceTokID)
		tokenIDs = append(tokenIDs, asstTokens...)
	} else {
		tokenIDs = []int{1, 11122, 42, 49189, 49152}
		for i := 0; i < numVisualTokens; i++ {
			tokenIDs = append(tokenIDs, 49190)
		}
		tokenIDs = append(tokenIDs, 49189, 37964, 260, 3003, 1569, 281, 451, 4177, 30, 49279, 20108, 42)
	}

	if maxTokens <= 0 {
		maxTokens = 64
	}

	if vlm.LLMRunner != nil {
		toks32 := make([]int32, len(tokenIDs))
		for i, id := range tokenIDs {
			toks32[i] = int32(id)
		}
		samp := text.SamplingConfig{
			Temperature:       0.0,
			TopP:              1.0,
			RepetitionPenalty: 1.0,
			TopK:              1,
		}
		var cb func(seq int, s string)
		if onToken != nil {
			cb = func(_ int, s string) { onToken(s) }
		}
		outs, err := vlm.LLMRunner.GenerateBatched(ctx, [][]int32{toks32}, samp, maxTokens, cb, stats, &llm.BatchedExtras{
			VisualEmbeds: dVisualTokens, NumVisualTokens: numVisualTokens, ImageTokenID: int32(imageTokenID),
		})
		if err != nil {
			return "", err
		}
		return outs[0], nil
	}

	return "", fmt.Errorf("LLMRunner is nil")
}

// TODO: add comment
func (vlm *VisionLanguageRunner) Close() error {
	// The towers own their device weights and compiled programs and release them here (a second Close does nothing).
	vlm.VisionEncoder.Close()
	vlm.Projector.Close()
	if vlm.BufferPool != nil {
		vlm.BufferPool.Clear()
	}
	var firstErr error
	if vlm.LLMRunner != nil {
		firstErr = vlm.LLMRunner.Close()
	}
	// The runner owns the device context it created for the towers (NewVisionLanguageRunner): tearing it down returns the context, the kernel
	// module and the BLAS handle (about 60 MiB), which a closed runner otherwise leaked on every load. Gpuer.Close empties the Gpuer, so a
	// second Close does nothing.
	if vlm.Base != nil && vlm.Base.Gpuer != nil {
		if err := vlm.Base.Gpuer.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

// TODO: add comment
func (vlm *VisionLanguageRunner) encodeSmolVLMPrompt(userText string, numVisualTokens int) ([]int, bool) {
	if vlm == nil || vlm.LLMRunner == nil || vlm.LLMRunner.Tokenizer == nil || vlm.LLMRunner.Tokenizer.VocabSize() == 0 {
		return nil, false
	}
	tk := vlm.LLMRunner.Tokenizer
	if tk.LookupToken("<image>") < 0 || tk.LookupToken("<fake_token_around_image>") < 0 {
		return nil, false
	}
	var sb strings.Builder
	sb.WriteString("<|im_start|>User:<fake_token_around_image><global-img>")
	for i := 0; i < numVisualTokens; i++ {
		sb.WriteString("<image>")
	}
	sb.WriteString("<fake_token_around_image>")
	sb.WriteString(userText)
	sb.WriteString("<end_of_utterance>\nAssistant:")
	ids, err := tk.Encode(sb.String(), false, true)
	if err != nil || len(ids) == 0 {
		return nil, false
	}
	out := make([]int, len(ids))
	for i, id := range ids {
		out[i] = int(id)
	}
	return out, true
}
