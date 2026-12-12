package modelrunner

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"slices"
	"strconv"

	"github.com/siherrmann/gpuer/core/learn/adapter"

	"github.com/siherrmann/modelrunner/core/formats/mmproj"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/modalities/vlm"
	"github.com/siherrmann/modelrunner/core/templates"
	"github.com/siherrmann/modelrunner/model"
)

// The projector types of an mmproj (clip.vision.projector_type) that pick a
// vision-language pipeline; any other is SmolVLM's.
const (
	projectorGemma4V  = "gemma4v"
	projectorQwen25VL = "qwen2.5vl_merger"
)

// completer is a loaded KIND_COMPLETION model: it runs the items of a set,
// fills each item's Text and the set's Stats and streams through emit (may be
// nil). One implementation per pipeline: the language models of
// modalities/llm and the three vision-language pipelines of modalities/vlm.
type completer interface {
	CreateCompletion(ctx context.Context, c *model.CompletionSet, emit func(model.Token)) error
}

// loadCompletion loads the language model m names; with m.Projector set, the
// vision-language pipeline the projector type of the mmproj picks.
func (mr *ModelRunner) loadCompletion(ctx context.Context, m *model.Model) (engine, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if m.Projector != "" {
		return mr.loadVisionCompletion(m)
	}
	o := mr.llmOptions(m)
	var f *adapter.File
	if m.Adapter != "" {
		var err error
		if f, err = readAdapter(m.Adapter, m.AdapterScale); err != nil {
			return nil, err
		}
		// Without an explicit branch the adapter's own shape is compiled in.
		if o.LoRARank == 0 {
			o.LoRARank = f.Rank()
			if o.LoRAMinLayer, err = llm.MinLayerOf(f); err != nil {
				return nil, fmt.Errorf("adapter %s: %w", m.Adapter, err)
			}
			if o.LoRATargets, err = llm.RolesOf(f); err != nil {
				return nil, fmt.Errorf("adapter %s: %w", m.Adapter, err)
			}
		}
	}
	r, err := llm.NewModelRunner(m.Path, o)
	if err != nil {
		return nil, err
	}
	if f != nil {
		if err := r.SetAdapter(f, filepath.Base(m.Adapter)); err != nil {
			return nil, errors.Join(err, r.Close())
		}
	}
	m.Architecture = r.Architecture()
	return &llmCompleter{r: r, turn: newTurn()}, nil
}

// llmOptions are the load options of the language model m on the device and
// storage of the runner.
func (mr *ModelRunner) llmOptions(m *model.Model) llm.RunnerOptions {
	return llm.RunnerOptions{
		Platform:            mr.o.Platform,
		GPULimitMB:          mr.o.GPULimitMB,
		Verbose:             mr.o.Verbose,
		OffloadStorage:      mr.o.Offload,
		QoS:                 mr.o.QoS,
		KVOffloadDisk:       mr.o.KVOffloadDisk,
		ChunkStoreDir:       mr.o.ChunkStoreDir,
		ChunkStoreMaxBytes:  mr.o.ChunkStoreMaxBytes,
		ChunkStoreHostBytes: mr.o.ChunkStoreHostBytes,
		ChunkStoreDirect:    mr.o.ChunkStoreDirect,
		PinnedRatio:         m.PinnedRatio,
		WeightQuant:         m.WeightQuant,
		KVQuant:             m.KVQuant,
		ContextLength:       m.ContextLength,
		KVBudgetBytes:       m.KVBudgetBytes,
		KVCacheSeqs:         m.MaxBatch,
		LoRARank:            m.LoRARank,
		LoRATargets:         m.LoRATargets,
		LoRAMinLayer:        m.LoRAMinLayer,
		BlockDiffusion:      llm.BlockDiffusionOptions{BlockSize: m.BlockSize, StepsPerBlock: m.BlockSteps},
	}
}

// loadVisionCompletion loads the vision-language pipeline of the mmproj at
// m.Projector: Gemma 4 (gemma4v) and olmOCR-2 / Qwen2.5-VL
// (qwen2.5vl_merger) by its projector type, SmolVLM for any other.
func (mr *ModelRunner) loadVisionCompletion(m *model.Model) (engine, error) {
	f, err := mmproj.Open(m.Projector)
	if err != nil {
		return nil, fmt.Errorf("projector %s: %w", m.Projector, err)
	}
	projector := ""
	if cfg := f.Config(mmproj.VISION); cfg != nil {
		projector = cfg.ProjectorType
	}
	if err := f.Close(); err != nil {
		return nil, fmt.Errorf("projector %s: %w", m.Projector, err)
	}
	opts := mr.llmOptions(m)
	switch projector {
	case projectorGemma4V:
		r, err := vlm.NewGemma4RunnerWithMMProj(opts, m.Path, m.Projector)
		if err != nil {
			return nil, err
		}
		m.Architecture = r.LLMRunner.Architecture()
		return &gemma4Completer{r: r, turn: newTurn()}, nil
	case projectorQwen25VL:
		r, err := vlm.NewOlmOCR2Runner(opts, m.Path, m.Projector)
		if err != nil {
			return nil, err
		}
		m.Architecture = r.LLMRunner.Architecture()
		return &olmOCR2Completer{r: r, turn: newTurn()}, nil
	}
	r, err := vlm.NewVisionLanguageRunner(opts, m.Path, m.Projector)
	if err != nil {
		return nil, err
	}
	m.Architecture = r.LLMRunner.Architecture()
	return &smolVLMCompleter{r: r, turn: newTurn()}, nil
}

// CreateCompletion runs the items of c as one batch on the model c.Model and
// returns c with every item's Text and the Stats filled. emit (may be nil)
// gets every piece of text an item grows by as it is written. With c.User set
// the completion reads and extends the endless memory of that user.
func (mr *ModelRunner) CreateCompletion(ctx context.Context, c *model.CompletionSet, emit func(model.Token)) (*model.CompletionSet, error) {
	if err := model.Validate(c, model.TAG_CREATE); err != nil {
		return nil, err
	}
	if err := checkCompletionSet(c); err != nil {
		return nil, err
	}
	if c.User != "" {
		return mr.createMemoryCompletion(ctx, c, emit)
	}
	e, done, err := engineOf[completer](mr, c.Model)
	if err != nil {
		return nil, err
	}
	defer done()
	out := *c
	out.Items = slices.Clone(c.Items)
	if err := e.CreateCompletion(ctx, &out, emit); err != nil {
		return nil, fmt.Errorf("create completion on model %q: %w", c.Model, err)
	}
	return &out, nil
}

// checkCompletionSet checks what the validator tags cannot: the decode
// strategies and the roles of the history turns.
func checkCompletionSet(c *model.CompletionSet) error {
	for _, s := range c.Speculative {
		if !slices.Contains(model.Speculatives, s) {
			return fmt.Errorf("%w: speculative %q: want one of %v", model.ErrInvalid, s, model.Speculatives)
		}
	}
	for i, it := range c.Items {
		for _, m := range it.History {
			if m.Role != model.ROLE_USER && m.Role != model.ROLE_ASSISTANT {
				return fmt.Errorf("%w: item %d: history role %q: want %s or %s", model.ErrInvalid, i, m.Role, model.ROLE_USER, model.ROLE_ASSISTANT)
			}
		}
	}
	return nil
}

// turn lets one call at a time run on an engine, whose device buffers serve
// one batch at a time; a call waiting for its turn still ends with its
// context.
type turn chan struct{}

// newTurn is a free turn.
func newTurn() turn { return make(turn, 1) }

// take waits for the turn, or for the end of ctx.
func (t turn) take(ctx context.Context) error {
	select {
	case t <- struct{}{}:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// give hands the turn back.
func (t turn) give() { <-t }

// llmCompleter is a language model of modalities/llm.
type llmCompleter struct {
	r    *llm.ModelRunner
	turn turn
}

// CreateCompletion runs the items as one batch of rows.
func (e *llmCompleter) CreateCompletion(ctx context.Context, c *model.CompletionSet, emit func(model.Token)) error {
	rows := make([]llm.Row, len(c.Items))
	for i, it := range c.Items {
		if len(it.Images) > 0 || it.Audio != "" {
			return fmt.Errorf("%w: item %d: images and audio need a vision-language model (Model.Projector)", model.ErrInvalid, i)
		}
		rows[i] = llm.Row{Prompt: it.Prompt, Messages: chatMessages(c.System, it.History), MaxTokens: it.MaxTokens}
		if it.Sampling != nil {
			cfg := samplingConfig(it.Sampling)
			rows[i].Config = &cfg
		}
	}
	if err := e.turn.take(ctx); err != nil {
		return err
	}
	defer e.turn.give()
	var onToken func(int, string)
	if emit != nil {
		onToken = func(i int, s string) { emit(model.Token{Item: i, Text: s}) }
	}
	var st llm.BatchedStats
	texts, _, err := e.r.CreateCompletion(ctx, rows, llm.CompletionOptions{
		Config: samplingConfig(c.Sampling), MaxTokens: c.MaxTokens,
		Speculative: c.Speculative, DraftTokens: c.DraftTokens, JacobiWindow: c.JacobiWindow,
	}, onToken, &st)
	if err != nil {
		return err
	}
	for i := range c.Items {
		c.Items[i].Text = texts[i]
	}
	c.Stats = completionStats(st, st.DecodeTokens)
	return nil
}

// completionStats is the API form of the generation stats st, with out output tokens.
func completionStats(st llm.BatchedStats, out int) model.CompletionStats {
	return model.CompletionStats{
		PromptTokens: st.PrefillTokens + st.CachedTokens, CachedTokens: st.CachedTokens, OutputTokens: out,
		Prefill: st.PrefillDur, Decode: st.DecodeDur,
	}
}

// CountToken counts the tokens of text as the chat template formats it.
func (e *llmCompleter) CountToken(text string) (int, error) { return e.r.CountToken(text) }

// SetAdapter installs the adapter file at path with the strength scale (0 =
// 1), or removes the installed one for an empty path. The model must have been
// loaded with an adapter branch of the adapter's rank.
func (e *llmCompleter) SetAdapter(path string, scale float32) error {
	if path == "" {
		return e.r.ClearAdapter()
	}
	f, err := readAdapter(path, scale)
	if err != nil {
		return err
	}
	return e.r.SetAdapter(f, filepath.Base(path))
}

// LLM waits for the turn of the model and returns its runner with the
// function that hands the turn back: the memory drives the runner itself.
func (e *llmCompleter) LLM(ctx context.Context) (*llm.ModelRunner, func(), error) {
	if err := e.turn.take(ctx); err != nil {
		return nil, nil, err
	}
	return e.r, e.turn.give, nil
}

// Close unloads the model.
func (e *llmCompleter) Close() error { return e.r.Close() }

// readAdapter reads the adapter file at path with its strength multiplied by
// scale (0 = 1): the runner applies alpha/rank, so the strength goes into
// alpha.
func readAdapter(path string, scale float32) (*adapter.File, error) {
	f, err := adapter.Read(path)
	if err != nil {
		return nil, fmt.Errorf("adapter %s: %w", path, err)
	}
	if scale != 0 && scale != 1 {
		f.Meta["alpha"] = strconv.FormatFloat(float64(f.Scale())*float64(f.Rank())*float64(scale), 'g', -1, 64)
	}
	return f, nil
}

// chatMessages are the turns before the prompt: the system prompt and the
// history ("" and none: no turns).
func chatMessages(system string, history []model.Message) []templates.ChatMessage {
	var out []templates.ChatMessage
	if system != "" {
		out = append(out, templates.ChatMessage{Role: "system", Content: system})
	}
	for _, m := range history {
		out = append(out, templates.ChatMessage{Role: m.Role, Content: m.Content})
	}
	return out
}

// samplingConfig is the sampler setting of s; nil decodes greedily.
func samplingConfig(s *model.Sampling) text.SamplingConfig {
	if s == nil {
		return text.SamplingConfig{RepetitionPenalty: 1}
	}
	return text.SamplingConfig{
		Temperature: s.Temperature, TopK: s.TopK, TopP: s.TopP, MinP: s.MinP,
		RepetitionPenalty: s.RepetitionPenalty, FrequencyPenalty: s.FrequencyPenalty, PresencePenalty: s.PresencePenalty,
		Seed: s.Seed,
	}
}

// visionItem is item i of c for a vision-language pipeline: its image (""
// for none) and its budget. Those pipelines decode one prompt greedily, so an
// item with a conversation or sampling is refused.
func visionItem(c *model.CompletionSet, i int) (image string, maxTokens int, err error) {
	it := c.Items[i]
	switch {
	case len(it.Images) > 1:
		return "", 0, fmt.Errorf("%w: item %d: a vision-language model reads one image per prompt, got %d", model.ErrInvalid, i, len(it.Images))
	case len(it.History) > 0:
		return "", 0, fmt.Errorf("%w: item %d: a vision-language model takes no history", model.ErrInvalid, i)
	case sampled(c.Sampling) || sampled(it.Sampling):
		return "", 0, fmt.Errorf("%w: item %d: a vision-language model decodes greedily", model.ErrInvalid, i)
	}
	if len(it.Images) == 1 {
		image = it.Images[0]
	}
	maxTokens = it.MaxTokens
	if maxTokens <= 0 {
		maxTokens = c.MaxTokens
	}
	return image, maxTokens, nil
}

// sampled reports whether s samples instead of decoding greedily.
func sampled(s *model.Sampling) bool { return s != nil && s.Temperature != 0 }

// runEach runs the items of c one after the other through run, which answers
// item i, streams its text to the onToken it gets and fills the stats it gets;
// it fills the texts, sums the stats and counts the streamed pieces as the
// output tokens.
func runEach(c *model.CompletionSet, emit func(model.Token), run func(i int, onToken func(string), st *llm.BatchedStats) (string, error)) error {
	out := 0
	var sum llm.BatchedStats
	for i := range c.Items {
		onToken := func(s string) {
			out++
			if emit != nil {
				emit(model.Token{Item: i, Text: s})
			}
		}
		var st llm.BatchedStats
		text, err := run(i, onToken, &st)
		if err != nil {
			return fmt.Errorf("item %d: %w", i, err)
		}
		c.Items[i].Text = text
		sum.PrefillTokens += st.PrefillTokens
		sum.CachedTokens += st.CachedTokens
		sum.PrefillDur += st.PrefillDur
		sum.DecodeDur += st.DecodeDur
	}
	c.Stats = completionStats(sum, out)
	return nil
}

// gemma4Completer is Gemma 4 with its vision and audio towers (gemma4v).
type gemma4Completer struct {
	r    *vlm.Gemma4Runner
	turn turn
}

// CreateCompletion answers the items one after the other, each about its
// image, its audio clip or both.
func (e *gemma4Completer) CreateCompletion(ctx context.Context, c *model.CompletionSet, emit func(model.Token)) error {
	if c.System != "" {
		return fmt.Errorf("%w: Gemma 4 vision takes no system prompt", model.ErrInvalid)
	}
	if err := e.turn.take(ctx); err != nil {
		return err
	}
	defer e.turn.give()
	e.r.LLMRunner.UseSpeculative(c.Speculative, c.DraftTokens, c.JacobiWindow)
	return runEach(c, emit, func(i int, onToken func(string), st *llm.BatchedStats) (string, error) {
		image, maxTokens, err := visionItem(c, i)
		if err != nil {
			return "", err
		}
		return e.r.CreateCompletion(ctx, image, c.Items[i].Audio, c.Items[i].Prompt, maxTokens, onToken, st)
	})
}

// Close unloads the model and its towers.
func (e *gemma4Completer) Close() error { return e.r.Close() }

// olmOCR2Completer is olmOCR-2 / Qwen2.5-VL (qwen2.5vl_merger): it reads
// pages, every item one image.
type olmOCR2Completer struct {
	r    *vlm.OlmOCR2Runner
	turn turn
}

// CreateCompletion reads the images of the items as one batch.
func (e *olmOCR2Completer) CreateCompletion(ctx context.Context, c *model.CompletionSet, emit func(model.Token)) error {
	reqs := make([]vlm.OlmOCR2Request, len(c.Items))
	for i, it := range c.Items {
		image, maxTokens, err := visionItem(c, i)
		if err != nil {
			return err
		}
		if image == "" || it.Audio != "" {
			return fmt.Errorf("%w: item %d: olmOCR-2 reads one image and no audio", model.ErrInvalid, i)
		}
		reqs[i] = vlm.OlmOCR2Request{ImagePath: image, SystemText: c.System, UserText: it.Prompt, MaxTokens: maxTokens}
	}
	if err := e.turn.take(ctx); err != nil {
		return err
	}
	defer e.turn.give()
	out := 0
	var st llm.BatchedStats
	e.r.LLMRunner.UseSpeculative(c.Speculative, c.DraftTokens, c.JacobiWindow)
	texts, err := e.r.CreateCompletion(ctx, reqs, func(i int, s string) {
		out++
		if emit != nil {
			emit(model.Token{Item: i, Text: s})
		}
	}, &st)
	if err != nil {
		return err
	}
	for i := range c.Items {
		c.Items[i].Text = texts[i]
	}
	c.Stats = completionStats(st, out)
	return nil
}

// Close unloads the model and its vision tower.
func (e *olmOCR2Completer) Close() error { return e.r.Close() }

// smolVLMCompleter is SmolVLM, the pipeline of every other projector type.
type smolVLMCompleter struct {
	r    *vlm.VisionLanguageRunner
	turn turn
}

// CreateCompletion answers the items one after the other, each about its
// image.
func (e *smolVLMCompleter) CreateCompletion(ctx context.Context, c *model.CompletionSet, emit func(model.Token)) error {
	if c.System != "" {
		return fmt.Errorf("%w: SmolVLM takes no system prompt", model.ErrInvalid)
	}
	if err := e.turn.take(ctx); err != nil {
		return err
	}
	defer e.turn.give()
	e.r.LLMRunner.UseSpeculative(c.Speculative, c.DraftTokens, c.JacobiWindow)
	return runEach(c, emit, func(i int, onToken func(string), st *llm.BatchedStats) (string, error) {
		image, maxTokens, err := visionItem(c, i)
		if err != nil {
			return "", err
		}
		if image == "" || c.Items[i].Audio != "" {
			return "", fmt.Errorf("%w: SmolVLM reads one image and no audio", model.ErrInvalid)
		}
		return e.r.CreateCompletion(ctx, image, c.Items[i].Prompt, maxTokens, onToken, st)
	})
}

// Close unloads the model and its towers.
func (e *smolVLMCompleter) Close() error { return e.r.Close() }
