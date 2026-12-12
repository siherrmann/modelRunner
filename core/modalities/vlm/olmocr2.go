package vlm

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
	mediaimage "github.com/siherrmann/modelrunner/core/media/image"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

const (
	DEFAULT_OLM_OCR_2_LONG_SIDE = 1288 // TODO: add info
	DEFAULT_OLM_OCR_2_PROMPT    = "Attached is one page of a document that you must process. " +
		"Just return the plain text representation of this document as if you were reading it naturally. Convert equations to LateX and tables to HTML.\n" +
		"If there are any figures or charts, label them with the following markdown syntax ![Alt text describing the contents of the figure](page_startx_starty_width_height.png)\n" +
		"Return your output as markdown, with a front matter section on top specifying values for the primary_language, is_rotation_valid, rotation_correction, is_table, and is_diagram parameters." // TODO: add info
)

// olmOCR-2-7B-1025 (a Qwen2.5-VL-7B-Instruct fine-tune) end-to-end
// orchestration: image preprocessing -> vision tower -> window/M-RoPE-aware
// prompt assembly -> batched decode. Every other piece already exists as its
// own file (qwen2vlPreprocess.go, qwen25vlVision*.go, mrope.go,
// qwen25vlPrompt.go); this file is the only one that combines them into an
// actual request, mirroring VisionLanguageRunner's role for SmolVLM but
// architecture-specific rather than sharing that struct -- the two models'
// preprocessing (fixed 512x512 vs. dynamic resolution), position scheme
// (plain vs. M-RoPE) and prompt template are different enough that forcing
// one struct to cover both would mean every field optional for one arch or
// the other.

// DefaultOlmOCR2LongSide caps the input image's longest side, aspect-preserving,
// before Qwen2.5-VL's own dynamic-resolution smart_resize runs -- 1288px is
// olmOCR-2's own documented recommendation for a rendered document page (the
// allenai/olmocr toolkit renders PDF pages at this size before handing them
// to the model). This is a practical token/quality tradeoff the OLMOCR
// project chose, NOT a model correctness requirement: PreprocessQwen2VL's own
// MaxPixels already bounds absolute compute with no pre-resize at all. 0
// disables it.

// DefaultOlmOCR2Prompt is olmOCR-2's own documented inference prompt --
// allenai/olmocr's build_no_anchoring_v4_yaml_prompt(), verbatim, which is
// what the model was actually trained and evaluated against (see the model
// card's example usage: a single user-role message pairing this text with
// the page image, no system message). Passing a different userText to
// CreateCompletion is supported but departs from the trained format, and
// will generally produce worse-structured output.

// OlmOCR2Config bundles every knob CreateCompletion needs beyond the model
// weights themselves. DefaultOlmOCR2Config returns olmOCR-2's own settings;
// override individual fields for a differently-configured Qwen2.5-VL
// checkpoint.
type OlmOCR2Config struct {
	Preprocess    mediaimage.Qwen2VLPreprocessConfig
	SpecialTokens Qwen25VLSpecialTokens
	MRoPE         MRoPEConfig
	MaxLongSide   int
}

// TODO: add comment
func DefaultOlmOCR2Config() OlmOCR2Config {
	return OlmOCR2Config{
		Preprocess:    mediaimage.DefaultQwen2VLPreprocessConfig(),
		SpecialTokens: DefaultQwen25VLSpecialTokens(),
		MRoPE:         DefaultQwen25VLMRoPEConfig(),
		MaxLongSide:   DEFAULT_OLM_OCR_2_LONG_SIDE,
	}
}

// OlmOCR2Runner orchestrates olmOCR-2 / Qwen2.5-VL inference: a GPU vision
// tower (Qwen25VLVisionEncoder) plus the shared batched LLM decode path
// (llm.ModelRunner.GenerateBatched), connected through BatchedExtras'
// visual-embedding splice and M-RoPE fields -- both pre-existing, generic
// mechanisms the batched runner already provides for any VLM, not anything
// added specifically for this architecture.
//
// Like Qwen25VLVisionEncoder itself, and for the identical reason (see that
// type's doc comment), the vision half here runs as direct imperative
// backend.MathEngine dispatch rather than through gpuer's VM. The LLM
// half runs entirely through GenerateBatched -- the unified batched decode
// path AGENTS.md requires -- with zero CPU floating-point computation
// anywhere in this file; every CPU-side step (window/position index
// bookkeeping, prompt token assembly, M-RoPE position-triple computation) is
// integer index/permutation work over data that has not reached a GPU buffer
// yet, the same category qwen25vlVisionWindow.go/qwen25vlVisionRope.go's own
// doc comments already establish is not the "CPU math" gpuer/AGENTS.md §3
// targets.
type OlmOCR2Runner struct {
	Base          *core.BaseModelRunner
	LLMRunner     *llm.ModelRunner
	VisionConfig  *Qwen25VLVisionConfig
	VisionWeights *Qwen25VLVisionWeights
	VisionEncoder *Qwen25VLVisionEncoder
	Driver        backend.GPUDriver
	Engine        backend.MathEngine
	Stream        backend.Stream
	Config        OlmOCR2Config

	// MRoPESections is rope.dimension_sections' first two entries (e.g. [16,24]
	// for olmOCR-2/Qwen2.5-VL-7B's [16,24,24] split), resolved ONCE at
	// construction time rather than re-read from the model on every
	// CreateCompletion call -- the two constructors populate it from whichever
	// source their weight format actually carries this in (a GGUF's own
	// metadata, or an HF checkpoint's config.json rope_scaling.mrope_section),
	// so CreateCompletion itself doesn't need to know or care which one loaded.
	MRoPESections [2]int
}

// NewOlmOCR2Runner loads olmOCR-2: the Qwen2.5-VL text decoder from the GGUF at
// llmPath with the load options opts and the vision tower from the mmproj at
// mmprojPath, with the default config.
func NewOlmOCR2Runner(opts llm.RunnerOptions, llmPath, mmprojPath string) (*OlmOCR2Runner, error) {
	return NewOlmOCR2RunnerWithConfig(opts, llmPath, mmprojPath, DefaultOlmOCR2Config())
}

// NewOlmOCR2RunnerWithConfig is NewOlmOCR2Runner with the config cfg.
func NewOlmOCR2RunnerWithConfig(opts llm.RunnerOptions, llmPath, mmprojPath string, cfg OlmOCR2Config) (runner *OlmOCR2Runner, err error) {
	// cleanups release everything acquired so far when a later step fails, so an
	// error return never leaves the GGUF file, GPU context or vision weights open.
	var cleanups []func()
	defer func() {
		if err == nil {
			return
		}
		for i := len(cleanups) - 1; i >= 0; i-- {
			cleanups[i]()
		}
	}()

	base, err := core.NewBaseModelRunner(opts.Platform, opts.OffloadStorage, opts.Verbose)
	if err != nil {
		return nil, fmt.Errorf("NewOlmOCR2Runner: %w", err)
	}
	cleanups = append(cleanups, func() {
		if base != nil {
			_ = base.Close()
		}
	})
	if base == nil || base.Gpuer == nil || base.Gpuer.Driver == nil || base.Gpuer.Engine == nil {
		return nil, fmt.Errorf("NewOlmOCR2Runner: base model runner has no active GPU driver/engine")
	}

	mmFile, visionCfg, visionProvider, err := OpenQwen25VLMMProj(mmprojPath)
	if err != nil {
		return nil, fmt.Errorf("NewOlmOCR2Runner: loading mmproj %q: %w", mmprojPath, err)
	}
	defer mmFile.Close()

	visionWeights, err := LoadQwen25VLVisionWeights(base.Gpuer.Driver, base.Gpuer.Engine, visionCfg, visionProvider)
	if err != nil {
		return nil, fmt.Errorf("NewOlmOCR2Runner: %w", err)
	}
	cleanups = append(cleanups, func() { freeQwen25VLVisionWeights(base.Gpuer.Driver, visionWeights) })
	visionEncoder, err := NewQwen25VLVisionEncoder(base.Gpuer.Driver, base.Gpuer.Engine, nil, visionCfg, visionWeights)
	if err != nil {
		return nil, fmt.Errorf("NewOlmOCR2Runner: %w", err)
	}

	llmRunner, err := llm.NewModelRunner(llmPath, opts)
	if err != nil {
		return nil, fmt.Errorf("NewOlmOCR2Runner: loading LLM %q: %w", llmPath, err)
	}
	cleanups = append(cleanups, func() { _ = llmRunner.Close() })
	if llmRunner.Reader == nil {
		return nil, fmt.Errorf("NewOlmOCR2Runner: %q did not load as a GGUF file -- M-RoPE's rope.dimension_sections metadata is read from the GGUF reader", llmPath)
	}
	if llmRunner.Tokenizer == nil {
		return nil, fmt.Errorf("NewOlmOCR2Runner: %q has no tokenizer", llmPath)
	}

	archName, _ := llmRunner.Reader.GetMetadataString("general.architecture")
	sections, ok := llmRunner.Reader.GetMetadataUint32Slice(archName + ".rope.dimension_sections")
	if !ok || len(sections) < 2 {
		return nil, fmt.Errorf("NewOlmOCR2Runner: model is missing %q metadata (M-RoPE frequency-section split)", archName+".rope.dimension_sections")
	}

	return &OlmOCR2Runner{
		Base: base, LLMRunner: llmRunner,
		VisionConfig: visionCfg, VisionWeights: visionWeights, VisionEncoder: visionEncoder,
		Driver: base.Gpuer.Driver, Engine: base.Gpuer.Engine,
		Config:        cfg,
		MRoPESections: [2]int{int(sections[0]), int(sections[1])},
	}, nil
}

// NewOlmOCR2RunnerFromSafetensors loads olmOCR-2 from its safetensors folder
// with the load options opts and the default config.
func NewOlmOCR2RunnerFromSafetensors(opts llm.RunnerOptions, checkpointDir string) (*OlmOCR2Runner, error) {
	return NewOlmOCR2RunnerFromSafetensorsWithConfig(opts, checkpointDir, DefaultOlmOCR2Config())
}

// NewOlmOCR2RunnerFromSafetensorsWithConfig is NewOlmOCR2RunnerFromSafetensors
// with the config cfg.
func NewOlmOCR2RunnerFromSafetensorsWithConfig(opts llm.RunnerOptions, checkpointDir string, cfg OlmOCR2Config) (*OlmOCR2Runner, error) {
	base, err := core.NewBaseModelRunner(opts.Platform, opts.OffloadStorage, opts.Verbose)
	if err != nil {
		return nil, fmt.Errorf("NewOlmOCR2RunnerFromSafetensors: %w", err)
	}
	if base == nil || base.Gpuer == nil || base.Gpuer.Driver == nil || base.Gpuer.Engine == nil {
		return nil, fmt.Errorf("NewOlmOCR2RunnerFromSafetensors: base model runner has no active GPU driver/engine")
	}

	provider, err := safetensors.ParseDir(checkpointDir)
	if err != nil {
		return nil, fmt.Errorf("NewOlmOCR2RunnerFromSafetensors: loading checkpoint dir %q: %w", checkpointDir, err)
	}

	visionCfg, err := LoadQwen25VLVisionConfigFromHF(checkpointDir)
	if err != nil {
		return nil, fmt.Errorf("NewOlmOCR2RunnerFromSafetensors: %w", err)
	}
	visionWeights, err := LoadQwen25VLVisionWeights(base.Gpuer.Driver, base.Gpuer.Engine, visionCfg, provider)
	if err != nil {
		return nil, fmt.Errorf("NewOlmOCR2RunnerFromSafetensors: %w", err)
	}
	visionEncoder, err := NewQwen25VLVisionEncoder(base.Gpuer.Driver, base.Gpuer.Engine, nil, visionCfg, visionWeights)
	if err != nil {
		return nil, fmt.Errorf("NewOlmOCR2RunnerFromSafetensors: %w", err)
	}

	llmRunner, err := llm.NewModelRunner(checkpointDir, opts)
	if err != nil {
		return nil, fmt.Errorf("NewOlmOCR2RunnerFromSafetensors: loading LLM from %q: %w", checkpointDir, err)
	}
	if llmRunner.Tokenizer == nil {
		return nil, fmt.Errorf("NewOlmOCR2RunnerFromSafetensors: %q has no tokenizer", checkpointDir)
	}

	sections, err := readMRoPESectionsFromHFConfig(checkpointDir)
	if err != nil {
		return nil, fmt.Errorf("NewOlmOCR2RunnerFromSafetensors: %w", err)
	}

	return &OlmOCR2Runner{
		Base: base, LLMRunner: llmRunner,
		VisionConfig: visionCfg, VisionWeights: visionWeights, VisionEncoder: visionEncoder,
		Driver: base.Gpuer.Driver, Engine: base.Gpuer.Engine,
		Config:        cfg,
		MRoPESections: sections,
	}, nil
}

// hfRopeScalingConfigJSON reads just enough of an HF config.json to recover
// M-RoPE's frequency-section split -- the safetensors counterpart to a GGUF's
// "<arch>.rope.dimension_sections" metadata key (see
// NewOlmOCR2Runner/CreateCompletion). Qwen2.5-VL's config.json carries this
// as rope_scaling.mrope_section at the TOP level (and, redundantly, again
// inside text_config -- both identical in every checkpoint seen so far); the
// top-level one is read since it's present unconditionally.
type hfRopeScalingConfigJSON struct {
	RopeScaling *struct {
		MRoPESection []int `json:"mrope_section"`
	} `json:"rope_scaling"`
}

// TODO: add comment
func readMRoPESectionsFromHFConfig(checkpointDir string) ([2]int, error) {
	data, err := os.ReadFile(filepath.Join(checkpointDir, "config.json"))
	if err != nil {
		return [2]int{}, fmt.Errorf("reading config.json: %w", err)
	}
	var hf hfRopeScalingConfigJSON
	if err := json.Unmarshal(data, &hf); err != nil {
		return [2]int{}, fmt.Errorf("parsing config.json: %w", err)
	}
	if hf.RopeScaling == nil || len(hf.RopeScaling.MRoPESection) < 2 {
		return [2]int{}, fmt.Errorf("config.json is missing rope_scaling.mrope_section (M-RoPE frequency-section split)")
	}
	return [2]int{hf.RopeScaling.MRoPESection[0], hf.RopeScaling.MRoPESection[1]}, nil
}

// TODO: add comment
func resizeToOlmOCR2LongSide(img *mediaimage.ImageTensor, maxLongSide int) *mediaimage.ImageTensor {
	if img == nil || maxLongSide <= 0 {
		return img
	}
	long := img.Height
	if img.Width > long {
		long = img.Width
	}
	if long <= maxLongSide {
		return img
	}
	scale := float64(maxLongSide) / float64(long)
	newH := int(math.Round(float64(img.Height) * scale))
	newW := int(math.Round(float64(img.Width) * scale))
	if newH < 1 {
		newH = 1
	}
	if newW < 1 {
		newW = 1
	}
	return mediaimage.ResizeBicubicPIL8(img, newH, newW)
}

// OlmOCR2Request is one page to read: the image, the prompts that frame it, and
// how many tokens its transcription may take.
type OlmOCR2Request struct {
	ImagePath  string
	SystemText string
	// UserText is the instruction; empty takes DEFAULT_OLM_OCR_2_PROMPT.
	UserText string
	// MaxTokens is this page generation budget; <= 0 takes 700.
	MaxTokens int
}

// CreateCompletion reads several pages in one batch: every page runs its own
// vision encoder, then all of them decode together, each row with its own image,
// positions and token budget. Results and onToken indices follow reqs. stats (may be nil) gets the generation's
// counts and timings.
func (r *OlmOCR2Runner) CreateCompletion(ctx context.Context, reqs []OlmOCR2Request, onToken func(seq int, s string), stats *llm.BatchedStats) ([]string, error) {
	if r == nil || r.Driver == nil || r.Engine == nil || r.VisionEncoder == nil || r.LLMRunner == nil {
		return nil, fmt.Errorf("OlmOCR2Runner.CreateCompletion: runner not fully initialized")
	}
	if len(reqs) == 0 {
		return nil, fmt.Errorf("OlmOCR2Runner.CreateCompletion: no pages")
	}

	prompts := make([][]int32, len(reqs))
	vis := make([]llm.RowVisual, len(reqs))
	budgets := make([]int, len(reqs))
	for i, rq := range reqs {
		prompt, rv, free, err := r.prepareImage(rq)
		if err != nil {
			return nil, fmt.Errorf("page %d: %w", i, err)
		}
		defer free()
		prompts[i], vis[i] = prompt, rv
		budgets[i] = rq.MaxTokens
		if budgets[i] <= 0 {
			budgets[i] = 700
		}
	}

	// Longest prompt first: the engine prefills only the rows that still have
	// prompt left, as a run of rows, so this order makes every page stop costing
	// compute the moment its own prompt is done.
	order := make([]int, len(reqs))
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool { return len(prompts[order[a]]) > len(prompts[order[b]]) })
	ordPrompts, ordVis, ordBudgets := make([][]int32, len(reqs)), make([]llm.RowVisual, len(reqs)), make([]int, len(reqs))
	for i, from := range order {
		ordPrompts[i], ordVis[i], ordBudgets[i] = prompts[from], vis[from], budgets[from]
	}
	var cb func(int, string)
	if onToken != nil {
		cb = func(seq int, s string) { onToken(order[seq], s) }
	}

	samp := text.SamplingConfig{Temperature: 0, TopP: 1.0, RepetitionPenalty: 1.0, TopK: 1}
	outs, err := r.LLMRunner.GenerateBatched(ctx, ordPrompts, samp, slices.Max(budgets), cb, stats, &llm.BatchedExtras{
		ImageTokenID: r.Config.SpecialTokens.ImagePad, RowVisual: ordVis, RowMaxTokens: ordBudgets,
		MRoPESections: r.MRoPESections,
	})
	if err != nil {
		return nil, err
	}
	results := make([]string, len(reqs))
	for i, from := range order {
		results[from] = outs[i]
	}
	return results, nil
}

// prepareImage runs one page through preprocessing and the vision encoder and
// builds its prompt and M-RoPE positions. free releases the device buffer the
// image embeddings live in.
func (r *OlmOCR2Runner) prepareImage(rq OlmOCR2Request) (prompt []int32, rv llm.RowVisual, free func(), err error) {
	systemText, userText := rq.SystemText, rq.UserText
	if userText == "" {
		userText = DEFAULT_OLM_OCR_2_PROMPT
	}

	img, err := mediaimage.LoadImage(rq.ImagePath)
	if err != nil {
		return nil, rv, nil, fmt.Errorf("loading image: %w", err)
	}
	img = resizeToOlmOCR2LongSide(img, r.Config.MaxLongSide)

	patched, err := mediaimage.PreprocessQwen2VL(img, r.Config.Preprocess)
	if err != nil {
		return nil, rv, nil, fmt.Errorf("preprocessing image: %w", err)
	}

	windowIdx, err := ComputeVisionWindowIndex(patched.GridT, patched.GridH, patched.GridW, patched.MergeSize, r.VisionConfig.WindowSize, r.VisionConfig.PatchSize)
	if err != nil {
		return nil, rv, nil, fmt.Errorf("window index: %w", err)
	}
	patchPos, err := ComputeVisionPatchPositions(patched.GridT, patched.GridH, patched.GridW, patched.MergeSize)
	if err != nil {
		return nil, rv, nil, fmt.Errorf("patch positions: %w", err)
	}
	mergeUnit := patched.MergeSize * patched.MergeSize

	reorderedPatches, err := ReorderPatchRowsByWindow(patched.Patches, patched.PatchDim, windowIdx.Index, mergeUnit)
	if err != nil {
		return nil, rv, nil, fmt.Errorf("reordering patches: %w", err)
	}
	reorderedH, err := ReorderByWindowGroups(patchPos.HPos, windowIdx.Index, mergeUnit)
	if err != nil {
		return nil, rv, nil, fmt.Errorf("reordering H positions: %w", err)
	}
	reorderedW, err := ReorderByWindowGroups(patchPos.WPos, windowIdx.Index, mergeUnit)
	if err != nil {
		return nil, rv, nil, fmt.Errorf("reordering W positions: %w", err)
	}

	numPatches := patched.NumPatches()
	dVisualTokens, err := r.VisionEncoder.Forward(VisionForwardInput{
		Patches:         reorderedPatches,
		HPos:            reorderedH,
		WPos:            reorderedW,
		NumPatches:      numPatches,
		CuSeqlens:       []int32{0, int32(numPatches)},
		CuWindowSeqlens: windowIdx.CuWindowSeqlens,
		ReverseIndex:    windowIdx.ReverseIndex,
		MergeUnit:       mergeUnit,
	})
	if err != nil {
		return nil, rv, nil, fmt.Errorf("vision encoder: %w", err)
	}
	free = func() { r.Driver.Free(dVisualTokens) }

	tok := r.Config.SpecialTokens
	encode := func(s string) ([]int32, error) {
		return r.LLMRunner.Tokenizer.Encode(s, false, true)
	}
	promptToks, grids, err := BuildQwen25VLPrompt(systemText, userText, patched, tok, encode)
	if err != nil {
		free()
		return nil, rv, nil, fmt.Errorf("building prompt: %w", err)
	}

	mropeCfg := r.Config.MRoPE
	mropeCfg.ImageTokenID = tok.ImagePad
	mropePos, err := ComputeMRoPEPositions(promptToks, grids, mropeCfg)
	if err != nil {
		free()
		return nil, rv, nil, fmt.Errorf("M-RoPE positions: %w", err)
	}

	return promptToks, llm.RowVisual{
		Embeds: dVisualTokens, NumTokens: patched.NumTokens(),
		MRoPETPos: mropePos.T, MRoPEHPos: mropePos.H, MRoPEWPos: mropePos.W,
		MRoPEPositionDelta: mropePos.PositionDelta,
	}, free, nil
}

// TODO: add comment
func (r *OlmOCR2Runner) Close() error {
	if r == nil {
		return nil
	}
	// The vision tower is owned by the runner: its programs and device weights are released here (a second Close does nothing).
	r.VisionEncoder.Close()
	if r.Driver != nil {
		r.VisionWeights.Close(r.Driver)
	}
	var firstErr error
	if r.LLMRunner != nil {
		firstErr = r.LLMRunner.Close()
	}
	// The runner owns the device context it created for the tower (NewOlmOCR2Runner*); Gpuer.Close empties the Gpuer, so a second Close does nothing.
	if r.Base != nil && r.Base.Gpuer != nil {
		if err := r.Base.Gpuer.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}
