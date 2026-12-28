package modelrunner

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"slices"
	"strconv"

	"github.com/siherrmann/gpuer/core/learn/adapter"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/media/audio"
	"github.com/siherrmann/modelrunner/core/media/image"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/modalities/vlm"
	"github.com/siherrmann/modelrunner/core/templates"
	"github.com/siherrmann/modelrunner/model"
)

// completer is a loaded KIND_COMPLETION model: it runs the items of a set,
// fills each item's Text and the set's Stats and streams through emit (may be
// nil).
type completer interface {
	CreateCompletion(ctx context.Context, c *model.CompletionSet, emit func(model.Token)) error
}

// loadCompletion loads the language model m names with what it sees and hears
// with: the towers of m.Projector, or without one those in the checkpoint or
// next to it.
func (mr *ModelRunner) loadCompletion(ctx context.Context, m *model.Model) (engine, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	o, err := mr.llmOptions(m)
	if err != nil {
		return nil, err
	}
	var f *adapter.File
	if m.Adapter != "" {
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
	e := &llmCompleter{r: r, turn: newTurn(), opening: opening(r)}
	if m.Projector != "" {
		if err := vlm.GiveSensesFrom(r, m.Projector); err != nil {
			return nil, errors.Join(fmt.Errorf("projector %s: %w", m.Projector, err), r.Close())
		}
	} else {
		e.senseless = vlm.GiveSenses(r, m.Path)
	}
	m.Architecture = r.Architecture()
	return e, nil
}

// llmOptions are the load options of the language model m on the device and
// storage of the runner.
func (mr *ModelRunner) llmOptions(m *model.Model) (llm.RunnerOptions, error) {
	kvOffload := mr.o.KVOffload
	if m.KVOffload != "" {
		var err error
		if kvOffload, err = core.ParseKVOffload(m.KVOffload); err != nil {
			return llm.RunnerOptions{}, fmt.Errorf("%w: %w", model.ErrInvalid, err)
		}
	}
	draftHead := m.DraftHead
	switch draftHead {
	case "":
		draftHead = "auto"
	case model.DRAFT_HEAD_NONE:
		draftHead = ""
	}
	return llm.RunnerOptions{
		Platform:            mr.o.Platform,
		GPULimitMB:          mr.o.GPULimitMB,
		Verbose:             mr.o.Verbose,
		OffloadStorage:      mr.o.Offload,
		QoS:                 mr.o.QoS,
		KVOffload:           kvOffload,
		ChunkStoreDir:       mr.o.ChunkStoreDir,
		ChunkStoreMaxBytes:  mr.o.ChunkStoreMaxBytes,
		ChunkStoreHostBytes: mr.o.ChunkStoreHostBytes,
		ChunkStoreDirect:    mr.o.ChunkStoreDirect,
		PinnedRatio:         m.PinnedRatio,
		WeightQuant:         m.WeightQuant,
		KVQuant:             m.KVQuant,
		DraftHeadPath:       draftHead,
		ContextLength:       m.ContextLength,
		KVBudgetBytes:       m.KVBudgetBytes,
		KVCacheSeqs:         m.MaxBatch,
		LoRARank:            m.LoRARank,
		LoRATargets:         m.LoRATargets,
		LoRAMinLayer:        m.LoRAMinLayer,
		BlockDiffusion:      llm.BlockDiffusionOptions{BlockSize: m.BlockSize, StepsPerBlock: m.BlockSteps},
	}, nil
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
//
// Parameters:
//   - opening: what the chat template already wrote of every answer (see
//     opening).
//   - senseless: why towers that lie next to the model could not be read, nil if
//     there was no such problem.
type llmCompleter struct {
	r         *llm.ModelRunner
	turn      turn
	opening   string
	senseless error
}

// opening is the reasoning tag the chat template of r opens every answer with,
// "" for a template that leaves it to the model. The model writes only what
// comes after it.
func opening(r *llm.ModelRunner) string {
	tmpl := templates.DetectTemplate(r.Architecture(), r.Tokenizer)
	if templates.OpensReasoning(tmpl.Format("")) {
		return templates.THINK_OPEN
	}
	return ""
}

// row is item i of c as a row of the runner, with its image and audio files
// read.
func (e *llmCompleter) row(c *model.CompletionSet, i int) (llm.Row, error) {
	it := c.Items[i]
	row := llm.Row{Prompt: it.Prompt, MaxTokens: it.MaxTokens}
	var err error
	if row.Images, row.Audio, err = e.media(it.Images, it.Audio); err != nil {
		return row, fmt.Errorf("item %d: %w", i, err)
	}
	if c.System != "" {
		row.Messages = append(row.Messages, templates.ChatMessage{Role: "system", Content: c.System})
	}
	for _, m := range it.History {
		images, clips, err := e.media(m.Images, m.Audio)
		if err != nil {
			return row, fmt.Errorf("item %d: history: %w", i, err)
		}
		row.Messages = append(row.Messages, templates.ChatMessage{Role: m.Role, Content: m.Content, Images: images, Audio: clips})
	}
	if it.Sampling != nil {
		cfg := samplingConfig(it.Sampling)
		row.Config = &cfg
	}
	return row, nil
}

// media reads the image files and the audio clip ("" for none) of one turn; it
// is an error when the model cannot see or hear them.
func (e *llmCompleter) media(images []string, clip string) ([]*image.File, []*audio.Clip, error) {
	if len(images) > 0 && e.r.Sight == nil {
		return nil, nil, errors.Join(fmt.Errorf("%w: the model has no vision tower (Model.Projector)", model.ErrInvalid), e.senseless)
	}
	if clip != "" && e.r.Hearing == nil {
		return nil, nil, errors.Join(fmt.Errorf("%w: the model has no audio tower (Model.Projector)", model.ErrInvalid), e.senseless)
	}
	var files []*image.File
	for _, path := range images {
		f, err := image.OpenFile(path)
		if err != nil {
			return nil, nil, fmt.Errorf("%w: %w", model.ErrInvalid, err)
		}
		files = append(files, f)
	}
	if clip == "" {
		return files, nil, nil
	}
	a, err := audio.OpenClip(clip)
	if err != nil {
		return nil, nil, fmt.Errorf("%w: %w", model.ErrInvalid, err)
	}
	return files, []*audio.Clip{a}, nil
}

// CreateCompletion runs the items as one batch of rows.
func (e *llmCompleter) CreateCompletion(ctx context.Context, c *model.CompletionSet, emit func(model.Token)) error {
	rows := make([]llm.Row, len(c.Items))
	for i := range c.Items {
		var err error
		if rows[i], err = e.row(c, i); err != nil {
			return err
		}
	}
	if err := e.turn.take(ctx); err != nil {
		return err
	}
	defer e.turn.give()
	var onToken func(int, string)
	if emit != nil {
		if e.opening != "" {
			for i := range rows {
				emit(model.Token{Item: i, Text: e.opening})
			}
		}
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
		c.Items[i].Text = e.opening + texts[i]
	}
	c.Stats = completionStats(st)
	return nil
}

// completionStats is the API form of the generation stats st.
func completionStats(st llm.BatchedStats) model.CompletionStats {
	return model.CompletionStats{
		PromptTokens: st.PrefillTokens + st.CachedTokens, CachedTokens: st.CachedTokens, OutputTokens: st.DecodeTokens,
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
