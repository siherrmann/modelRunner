package vlm

import (
	"context"
	"fmt"
	"io"
	"path/filepath"
	"strings"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/mmproj"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
	mediaaudio "github.com/siherrmann/modelrunner/core/media/audio"
	mediaimage "github.com/siherrmann/modelrunner/core/media/image"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

const (
	DEFAULT_GEMMA_4_PROMPT       = "Describe this image in detail." // TODO: add info
	DEFAULT_GEMMA_4_AUDIO_PROMPT = "Transcribe this audio."

	gemma4ImageToken = "<|image|>"
	gemma4AudioToken = "<|audio|>"
)

// DefaultGemma4Prompt mirrors SmolVLM's/olmOCR-2's own "give the caller a
// reasonable default" convention (see engine.go / olmocr2.go): a generic
// image-description instruction, used when CreateCompletion's own
// instruction argument is empty.

// Gemma4Runner orchestrates real Gemma-4 image and/or audio -> text generation:
// Gemma4MultimodalAdapter's real vision tower (gemma4.go /
// gemma4VisionEncoder.go) for the image half, its audio tower
// (gemma4AudioEncoder.go, loaded on first audio use) for the audio half, and
// the shared batched LLM
// decode path (llm.ModelRunner.GenerateBatched) for the text half, wired
// together exactly the way OlmOCR2Runner already wires Qwen2.5-VL's vision
// tower to the same decode path: through BatchedExtras' generic
// VisualEmbeds/MediaTokenIDs splice (one concatenated embedding stream, in
// prompt order, for image, audio or both), not anything Gemma-4-specific in
// GenerateBatched itself (Gemma-4's own routing there is auto-detected
// from mr.pleEmbedder, see batched.go's gemma4E, and needs no help from this
// file).
//
// LLMRunner and Adapter deliberately run on two independent GPU contexts
// (their own gpuer.Gpuer/driver/engine/stream each), not a shared one --
// llm.NewModelRunner always creates its own gpuer.Gpuer internally
// (see engineLoad.go's NewModelRunner: gpuer.New with WithQoS is
// called unconditionally, with no way to inject an existing driver), so
// "share a context with the LLM runner" was never actually an option here.
// This is not a new risk this file introduces: OlmOCR2Runner (olmocr2.go)
// already does exactly this -- a separate core.BaseModelRunner for its
// vision tower and a separate llm.ModelRunner for text -- and passes the
// vision tower's device buffer straight into GenerateBatched's
// BatchedExtras.VisualEmbeds across that context boundary, unchanged, in
// validated production use. A DevicePtr is a handle to memory on the
// physical GPU device itself (an MTLBuffer on Metal, a raw allocation on
// CPU/CUDA/ROCm), not a resource scoped to the software Driver/Gpuer
// instance that allocated it, so a buffer allocated through one Driver and
// read through another Driver bound to the SAME physical device is exactly
// as valid as the same-Driver case -- this is what makes OlmOCR2Runner's
// existing pattern correct, and this file follows it rather than attempting
// (incorrectly) to thread one shared Driver/Engine/Stream through both
// halves.
type Gemma4Runner struct {
	// VisionBase owns the vision tower's own GPU context (driver/engine),
	// independent of LLMRunner's internal one -- see the type doc comment.
	VisionBase *core.BaseModelRunner
	Stream     backend.Stream
	Adapter    *Gemma4MultimodalAdapter
	LLMRunner  *llm.ModelRunner

	// visionSource is whatever the vision tower's weights were read from
	// (the safetensors checkpoint, or an mmproj GGUF), held only so Close
	// can release its mapping.
	visionSource io.Closer

	// checkpointPath and mmprojPath are where the towers' weights come from;
	// the audio tower is opened from them on first use (ensureAudio) and its
	// source is held in audioSource until Close.
	checkpointPath, mmprojPath string
	audioSource                io.Closer
}

// NewGemma4Runner loads Gemma 4 from its full-precision safetensors folder:
// the text decoder with the load options opts and the vision tower from the
// same checkpoint.
func NewGemma4Runner(opts llm.RunnerOptions, checkpointPath string) (*Gemma4Runner, error) {
	return NewGemma4RunnerWithMMProj(opts, checkpointPath, "")
}

// NewGemma4RunnerWithMMProj loads Gemma 4: the text decoder at llmPath with the
// load options opts, and the vision tower from the mmproj at mmprojPath, or
// from the checkpoint itself when mmprojPath is empty. A full-precision
// checkpoint is quantized to q4_k on load unless opts.WeightQuant says
// otherwise: it decodes 2.2x faster than bf16.
func NewGemma4RunnerWithMMProj(opts llm.RunnerOptions, llmPath, mmprojPath string) (*Gemma4Runner, error) {
	checkpointPath := llmPath
	if mmprojPath == "" && opts.WeightQuant == "" {
		opts.WeightQuant = "q4_k"
	}
	llmRunner, err := llm.NewModelRunner(checkpointPath, opts)
	if err != nil {
		return nil, fmt.Errorf("NewGemma4Runner: loading LLM %q: %w", checkpointPath, err)
	}
	if llmRunner.Tokenizer == nil {
		llmRunner.Close()
		return nil, fmt.Errorf("NewGemma4Runner: %q has no tokenizer", checkpointPath)
	}

	visionBase, err := core.NewBaseModelRunner(opts.Platform, opts.OffloadStorage, opts.Verbose)
	if err != nil {
		llmRunner.Close()
		return nil, fmt.Errorf("NewGemma4Runner: initializing vision GPU context: %w", err)
	}
	if visionBase.Gpuer == nil || visionBase.Gpuer.Driver == nil || visionBase.Gpuer.Engine == nil {
		llmRunner.Close()
		return nil, fmt.Errorf("NewGemma4Runner: vision GPU context has no active driver/engine")
	}

	stream, err := visionBase.Gpuer.Driver.CreateStream()
	if err != nil {
		llmRunner.Close()
		_ = visionBase.Gpuer.Close()
		return nil, fmt.Errorf("NewGemma4Runner: creating vision stream: %w", err)
	}

	provider, source, spec, err := gemma4VisionSource(checkpointPath, mmprojPath)
	if err != nil {
		llmRunner.Close()
		visionBase.Gpuer.Driver.DestroyStream(stream)
		_ = visionBase.Gpuer.Close()
		return nil, fmt.Errorf("NewGemma4Runner: %w", err)
	}

	visionPath := checkpointPath
	if mmprojPath != "" {
		visionPath = mmprojPath
	}
	if llmRunner.Extractor != nil {
		if llmDim := int(llmRunner.Extractor.GetModelConfig().EmbeddingDim); llmDim > 0 && spec.LLMHiddenDim != llmDim {
			_ = source.Close()
			llmRunner.Close()
			visionBase.Gpuer.Driver.DestroyStream(stream)
			_ = visionBase.Gpuer.Close()
			return nil, fmt.Errorf("NewGemma4Runner: the vision tower (%q) projects into %d dimensions but the text model at %q has hidden width %d -- these are checkpoints for different model sizes",
				visionPath, spec.LLMHiddenDim, llmPath, llmDim)
		}
	}

	adapter, err := NewGemma4MultimodalAdapterWithSpec(visionBase.Gpuer.Driver, visionBase.Gpuer.Engine, stream, provider, spec)
	if err != nil {
		_ = source.Close()
		llmRunner.Close()
		visionBase.Gpuer.Driver.DestroyStream(stream)
		_ = visionBase.Gpuer.Close()
		return nil, fmt.Errorf("NewGemma4Runner: %w", err)
	}

	return &Gemma4Runner{
		VisionBase:   visionBase,
		Stream:       stream,
		Adapter:      adapter,
		LLMRunner:    llmRunner,
		visionSource: source,

		checkpointPath: checkpointPath,
		mmprojPath:     mmprojPath,
	}, nil
}

// TODO: add comment
func gemma4VisionSource(checkpointPath, mmprojPath string) (core.TensorFloat32Provider, io.Closer, *VisionEncoderSpec, error) {
	if mmprojPath == "" {
		r, err := safetensors.ParseFileWithDirectDisk(checkpointPath, false)
		if err != nil {
			return nil, nil, nil, fmt.Errorf("loading vision checkpoint %q: %w", checkpointPath, err)
		}
		spec, err := Gemma4VisionSpecFromConfigJSON(filepath.Join(filepath.Dir(checkpointPath), "config.json"))
		if err != nil {
			_ = r.Close()
			return nil, nil, nil, err
		}
		return r, r, spec, nil
	}

	f, err := mmproj.Open(mmprojPath)
	if err != nil {
		return nil, nil, nil, err
	}
	spec, err := Gemma4VisionSpecFromMMProj(f)
	if err != nil {
		_ = f.Close()
		return nil, nil, nil, err
	}
	provider, err := f.Provider(Gemma4VisionMMProjMappingFor(spec.HiddenDim, spec.PatchSize))
	if err != nil {
		_ = f.Close()
		return nil, nil, nil, err
	}
	return provider, f, spec, nil
}

// gemma4PromptBlock is one media block of a Gemma 4 user turn: the open
// marker, n repetitions of the placeholder token, then the close marker.
type gemma4PromptBlock struct {
	open, token, close string
	n                  int
}

// gemma4ImageBlock is the image block of n soft tokens.
func gemma4ImageBlock(n int) gemma4PromptBlock {
	return gemma4PromptBlock{open: "<|image>", token: "<|image|>", close: "<image|>", n: n}
}

// gemma4AudioBlock is the audio block of n soft tokens.
func gemma4AudioBlock(n int) gemma4PromptBlock {
	return gemma4PromptBlock{open: "<|audio>", token: "<|audio|>", close: "<audio|>", n: n}
}

// buildGemma4Prompt renders a single user turn: the media blocks in order,
// then the instruction, then the opening of the model turn.
func buildGemma4Prompt(instruction string, blocks ...gemma4PromptBlock) string {
	var sb strings.Builder
	sb.WriteString("<|turn>user\n")
	for _, b := range blocks {
		sb.WriteString(b.open)
		for i := 0; i < b.n; i++ {
			sb.WriteString(b.token)
		}
		sb.WriteString(b.close)
	}
	sb.WriteString(strings.TrimSpace(instruction))
	sb.WriteString("<turn|>\n<|turn>model\n")
	return sb.String()
}

// gemma4Media is one encoded media item ready to splice: its projected
// embeddings ([n, embDim] on the vision context device, owned by whoever
// holds the value) and the placeholder token they replace.
type gemma4Media struct {
	embeds backend.DevicePtr
	n      int
	token  string
}

// encodeImage runs the vision tower on the image at imagePath and returns its
// projected soft tokens.
func (r *Gemma4Runner) encodeImage(imagePath string) (*gemma4Media, error) {
	drv := r.VisionBase.Gpuer.Driver

	img, err := mediaimage.LoadImage(imagePath)
	if err != nil {
		return nil, fmt.Errorf("loading image: %w", err)
	}
	visionCtx := backend.DriverContext{Driver: drv, Stream: r.Stream}
	raw, err := r.Adapter.EncodeVision(visionCtx, *img)
	if err != nil {
		return nil, fmt.Errorf("vision encoding: %w", err)
	}
	if raw.NumTokens <= 0 {
		drv.Free(raw.TokensPtr)
		return nil, fmt.Errorf("vision encoder produced zero tokens")
	}
	dp, err := r.Adapter.ProjectToLLM(visionCtx, raw.TokensPtr, raw.NumTokens, "vision")
	if err != nil {
		return nil, fmt.Errorf("projecting to LLM space: %w", err)
	}
	return &gemma4Media{embeds: dp, n: raw.NumTokens, token: gemma4ImageToken}, nil
}

// encodeAudio runs the audio tower on the WAV or MP3 file at audioPath and returns its
// projected soft tokens. The tower is loaded on first use.
func (r *Gemma4Runner) encodeAudio(audioPath string) (*gemma4Media, error) {
	if err := r.ensureAudio(); err != nil {
		return nil, err
	}
	pcm, sampleRate, err := mediaaudio.ReadAudioFile(audioPath)
	if err != nil {
		return nil, fmt.Errorf("loading audio: %w", err)
	}
	visionCtx := backend.DriverContext{Driver: r.VisionBase.Gpuer.Driver, Stream: r.Stream}
	raw, err := r.Adapter.EncodeAudio(visionCtx, pcm, sampleRate)
	if err != nil {
		return nil, fmt.Errorf("audio encoding: %w", err)
	}
	dp, err := r.Adapter.ProjectToLLM(visionCtx, raw.TokensPtr, raw.NumTokens, "audio")
	if err != nil {
		return nil, fmt.Errorf("projecting to LLM space: %w", err)
	}
	return &gemma4Media{embeds: dp, n: raw.NumTokens, token: gemma4AudioToken}, nil
}

// ensureAudio loads the audio tower on first use, from the same source the
// vision tower came from (the mmproj when one was given, else the
// safetensors checkpoint next to the LLM path).
func (r *Gemma4Runner) ensureAudio() error {
	if r.Adapter.SupportsAudio() {
		return nil
	}
	provider, source, spec, err := gemma4AudioSource(r.checkpointPath, r.mmprojPath)
	if err != nil {
		return err
	}
	if llmDim := r.textHiddenDim(); llmDim > 0 && spec.LLMHiddenDim != llmDim {
		_ = source.Close()
		return fmt.Errorf("the audio tower projects into %d dimensions but the text model has hidden width %d -- these are checkpoints for different model sizes", spec.LLMHiddenDim, llmDim)
	}
	if err := r.Adapter.AttachAudio(r.VisionBase.Gpuer.Driver, r.VisionBase.Gpuer.Engine, r.Stream, provider, spec); err != nil {
		_ = source.Close()
		return err
	}
	r.audioSource = source
	return nil
}

// gemma4AudioSource opens the audio tower weights: the mmproj GGUF when
// mmprojPath is set (it must carry an audio encoder), otherwise the
// safetensors checkpoint (whose config.json must carry an audio_config).
func gemma4AudioSource(checkpointPath, mmprojPath string) (core.TensorFloat32Provider, io.Closer, *Gemma4AudioSpec, error) {
	if mmprojPath == "" {
		spec, err := Gemma4AudioSpecFromConfigJSON(filepath.Join(filepath.Dir(checkpointPath), "config.json"))
		if err != nil {
			return nil, nil, nil, err
		}
		r, err := safetensors.ParseFileWithDirectDisk(checkpointPath, false)
		if err != nil {
			return nil, nil, nil, fmt.Errorf("loading audio checkpoint %q: %w", checkpointPath, err)
		}
		return r, r, spec, nil
	}

	f, err := mmproj.Open(mmprojPath)
	if err != nil {
		return nil, nil, nil, err
	}
	spec, err := Gemma4AudioSpecFromMMProj(f)
	if err != nil {
		_ = f.Close()
		return nil, nil, nil, err
	}
	provider, err := f.Provider(Gemma4AudioMMProjMapping)
	if err != nil {
		_ = f.Close()
		return nil, nil, nil, err
	}
	return provider, f, spec, nil
}

// CreateCompletion answers instruction about an image, an audio clip, or both
// (either path may be empty, not both). The projected embeddings are spliced
// into the prompt through the one BatchedExtras media mechanism, concatenated
// in the order the placeholder blocks appear in the prompt (image, then audio). stats (may be nil) gets the
// generation's counts and timings.
func (r *Gemma4Runner) CreateCompletion(ctx context.Context, imagePath, audioPath, instruction string, maxTokens int, onToken func(string), stats *llm.BatchedStats) (string, error) {
	if imagePath == "" && audioPath == "" {
		return "", fmt.Errorf("Gemma4Runner.CreateCompletion: need an image, an audio clip, or both")
	}
	if r == nil || r.VisionBase == nil || r.VisionBase.Gpuer == nil || r.Adapter == nil || r.LLMRunner == nil {
		return "", fmt.Errorf("Gemma4Runner.CreateCompletion: runner not fully initialized")
	}
	if r.LLMRunner.Tokenizer == nil {
		return "", fmt.Errorf("Gemma4Runner.CreateCompletion: LLM runner has no tokenizer")
	}
	if instruction == "" {
		instruction = DEFAULT_GEMMA_4_PROMPT
		if imagePath == "" {
			instruction = DEFAULT_GEMMA_4_AUDIO_PROMPT
		}
	}
	drv := r.VisionBase.Gpuer.Driver

	embDim, err := r.projectedEmbedDim()
	if err != nil {
		return "", fmt.Errorf("Gemma4Runner.CreateCompletion: %w", err)
	}

	var media []*gemma4Media
	defer func() {
		for _, m := range media {
			drv.Free(m.embeds)
		}
	}()
	if imagePath != "" {
		m, err := r.encodeImage(imagePath)
		if err != nil {
			return "", fmt.Errorf("Gemma4Runner.CreateCompletion: %w", err)
		}
		media = append(media, m)
	}
	if audioPath != "" {
		m, err := r.encodeAudio(audioPath)
		if err != nil {
			return "", fmt.Errorf("Gemma4Runner.CreateCompletion: %w", err)
		}
		media = append(media, m)
	}

	// One spliced stream: the media rows concatenated in prompt order.
	stream, total := media[0].embeds, media[0].n
	if len(media) > 1 {
		total = 0
		for _, m := range media {
			total += m.n
		}
		joined, err := drv.Alloc(int64(total * embDim * 4))
		if err != nil {
			return "", fmt.Errorf("Gemma4Runner.CreateCompletion: allocating the joined media embeddings: %w", err)
		}
		off := int64(0)
		for _, m := range media {
			size := int64(m.n * embDim * 4)
			if err := drv.MemcpyD2D(joined, off, m.embeds, 0, size); err != nil {
				drv.Free(joined)
				return "", fmt.Errorf("Gemma4Runner.CreateCompletion: joining media embeddings: %w", err)
			}
			off += size
		}
		defer drv.Free(joined)
		stream = joined
	}

	var blocks []gemma4PromptBlock
	extras := &llm.BatchedExtras{VisualEmbeds: stream, NumVisualTokens: total, ImageTokenID: -1}
	for _, m := range media {
		id := r.LLMRunner.Tokenizer.LookupToken(m.token)
		if id < 0 {
			return "", fmt.Errorf("Gemma4Runner.CreateCompletion: tokenizer has no %q token in its vocabulary", m.token)
		}
		extras.MediaTokenIDs = append(extras.MediaTokenIDs, int32(id))
		if m.token == gemma4ImageToken {
			blocks = append(blocks, gemma4ImageBlock(m.n))
		} else {
			blocks = append(blocks, gemma4AudioBlock(m.n))
		}
	}
	if padTokenID := r.LLMRunner.Tokenizer.LookupToken("<pad>"); padTokenID >= 0 {
		pad := int32(padTokenID)
		extras.PLETokenIdentityPadID = &pad
	}

	prompt := buildGemma4Prompt(instruction, blocks...)
	promptToks, err := r.LLMRunner.Tokenizer.Encode(prompt, true, true)
	if err != nil {
		return "", fmt.Errorf("Gemma4Runner.CreateCompletion: tokenizing prompt: %w", err)
	}

	if maxTokens <= 0 {
		maxTokens = 512
	}
	samp := text.SamplingConfig{Temperature: 0, TopP: 1.0, RepetitionPenalty: 1.0, TopK: 1}
	var cb func(seq int, s string)
	if onToken != nil {
		cb = func(_ int, s string) { onToken(s) }
	}

	outs, err := r.LLMRunner.GenerateBatched(ctx, [][]int32{promptToks}, samp, maxTokens, cb, stats, extras)
	if err != nil {
		return "", fmt.Errorf("Gemma4Runner.CreateCompletion: generation: %w", err)
	}
	if len(outs) == 0 {
		return "", fmt.Errorf("Gemma4Runner.CreateCompletion: no output produced")
	}

	out := strings.TrimSuffix(strings.TrimSpace(outs[0]), "<turn|>")
	return strings.TrimSpace(out), nil
}

// TODO: add comment
func (r *Gemma4Runner) Close() error {
	if r == nil {
		return nil
	}
	var firstErr error
	if r.LLMRunner != nil {
		if err := r.LLMRunner.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	if r.Adapter != nil {
		r.Adapter.Close()
	}
	if r.audioSource != nil {
		if err := r.audioSource.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	if r.visionSource != nil {
		if err := r.visionSource.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	if r.VisionBase != nil && r.VisionBase.Gpuer != nil {
		if r.VisionBase.Gpuer.Driver != nil && r.Stream != nil {
			r.VisionBase.Gpuer.Driver.DestroyStream(r.Stream)
		}
		if err := r.VisionBase.Gpuer.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

// projectedEmbedDim returns the width of one projected image-token embedding.
// It is the hidden size of the loaded text model (the LLM runner config), not
// a constant, and must equal the width the vision tower projects into; a
// mismatch means the vision and text weights belong to different Gemma 4 sizes.
// When the LLM runner exposes no model config, the vision tower width is used.
func (r *Gemma4Runner) projectedEmbedDim() (int, error) {
	visionDim := 0
	if r.Adapter != nil && r.Adapter.Encoder != nil {
		visionDim = r.Adapter.Encoder.LLMHiddenDim
	}
	llmDim := 0
	if r.LLMRunner != nil && r.LLMRunner.Extractor != nil {
		llmDim = int(r.LLMRunner.Extractor.GetModelConfig().EmbeddingDim)
	}
	switch {
	case llmDim > 0 && visionDim > 0 && llmDim != visionDim:
		return 0, fmt.Errorf("vision tower projects into %d dimensions but the text model hidden size is %d", visionDim, llmDim)
	case llmDim > 0:
		return llmDim, nil
	case visionDim > 0:
		return visionDim, nil
	}
	return 0, fmt.Errorf("cannot determine the embedding dimension: neither the text model config nor the vision tower reports a hidden size")
}

// textHiddenDim is the hidden width of the loaded text model, or 0 when the LLM
// runner exposes no model config.
func (r *Gemma4Runner) textHiddenDim() int {
	if r.LLMRunner != nil && r.LLMRunner.Extractor != nil {
		return int(r.LLMRunner.Extractor.GetModelConfig().EmbeddingDim)
	}
	return 0
}
