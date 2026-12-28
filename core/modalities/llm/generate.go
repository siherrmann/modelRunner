package llm

import (
	"context"
	"fmt"
	"slices"

	mediaaudio "github.com/siherrmann/modelrunner/core/media/audio"
	mediaimage "github.com/siherrmann/modelrunner/core/media/image"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/templates"
)

// Row is one request of a batch: its prompt, and whatever it needs that the
// others in its batch need not share.
type Row struct {
	Prompt string
	// Messages are the turns before Prompt (a system turn, earlier user and
	// model turns); with them the chat template formats the whole conversation
	// with Prompt as its last user turn. Empty formats Prompt alone.
	Messages []templates.ChatMessage
	// Raw says that Prompt is formatted already, with a templates.IMAGE_MARK or AUDIO_MARK for each of Images and Audio:
	// for an application that writes the start of the answer itself. Messages must be empty.
	Raw bool
	// Images and Audio are what Prompt is about, for a model that sees or hears (ModelRunner.Sight, Hearing); they come
	// in front of its text. A turn of Messages can have its own.
	Images []*mediaimage.File
	Audio  []*mediaaudio.Clip
	// MaxTokens is this row's own generation budget; <= 0 takes the call's.
	MaxTokens int
	// Config is this row's own sampling configuration; nil takes the call's.
	Config *text.SamplingConfig
	// Commands restricts what the row may write to command lines of these
	// commands (see Command); empty means unconstrained.
	Commands []Command
}

// CompletionOptions are the call-wide settings of CreateCompletion.
//
// Parameters:
//   - Config, MaxTokens: the sampling and the budget of every row that brings
//     none (MaxTokens <= 0: 128).
//   - Trigger: holds each row's grammar dormant until its text ends with it;
//     one per call because the grammar compiles one, so rows that need
//     different triggers belong in different calls.
//   - Speculative: the decode strategies ("off", "auto", "brain", "jacobi");
//     every row speculates for itself and a row whose guesses stop paying off
//     goes back to plain decoding, so the output is what plain decoding gives.
//     Empty is "auto": the draft head that came with the model (mtp.go), plain
//     decoding for a model without one; exact under sampling.
//     "brain" drafts from the endless memory (speculate_brain.go) and needs a
//     brain attached with AttachBrain; without one the call decodes plainly.
//     "jacobi" is lookahead self-speculation, for greedy rows only.
//   - DraftTokens, JacobiWindow: the window widths of brain and jacobi
//     (< 2: 8 and 4).
type CompletionOptions struct {
	Config       text.SamplingConfig
	MaxTokens    int
	Trigger      string
	Speculative  []string
	DraftTokens  int
	JacobiWindow int
}

// specResolution is the parsed form of CompletionOptions.Speculative.
type specResolution struct {
	jacobi bool
	brain  bool // draft from the endless memory (speculate_brain.go)
	head   bool // draft from the model's own draft head, if it has one (mtp.go)
}

// resolveSpeculative parses a strategy list. "auto" and an empty list draft with the model's own draft head.
func resolveSpeculative(list []string) specResolution {
	var off, jacobi, brain bool
	for _, s := range list {
		switch s {
		case "off", "none", "standard", "autonomous":
			off = true
		case "brain", "memory":
			brain = true
		case "jacobi", "lookahead":
			jacobi = true
		}
	}
	if off {
		return specResolution{}
	}
	return specResolution{jacobi: jacobi, brain: brain, head: !jacobi && !brain}
}

// UseSpeculative switches the strategies of list (off, auto, brain, jacobi) on for the next generations:
// draftTokens and jacobiWindow size the guesses, a width below 2 takes the default (8 brain tokens, a jacobi window
// of 4). A strategy left out of list is switched off, so one call's choice does not outlive the next call's.
func (mr *ModelRunner) UseSpeculative(list []string, draftTokens, jacobiWindow int) {
	sr := resolveSpeculative(list)
	mr.EnableJacobi, mr.SpeculativeBrain, mr.DraftHead = sr.jacobi, sr.brain, sr.head
	if sr.brain {
		mr.DraftTokens = draftTokens
		if mr.DraftTokens < 2 {
			mr.DraftTokens = 8
		}
	}
	if sr.jacobi {
		mr.JacobiWindow = jacobiWindow
		if mr.JacobiWindow < 2 {
			mr.JacobiWindow = 4
		}
	}
}

// CountToken counts the tokens of text as the chat template of the model
// formats it as a prompt.
func (mr *ModelRunner) CountToken(text string) (int, error) {
	return mr.CountRow(Row{Prompt: text})
}

// CountRow counts the tokens CreateCompletion reads for r, its media included.
func (mr *ModelRunner) CountRow(r Row) (int, error) {
	if mr == nil || mr.Tokenizer == nil || mr.Extractor == nil {
		return 0, fmt.Errorf("count tokens: no model loaded")
	}
	row, err := mr.encodeRow(r)
	if err != nil {
		return 0, fmt.Errorf("count tokens: %w", err)
	}
	return len(row.tokens), nil
}

// encodeRow formats the prompt of r with the chat template of the model and
// tokenises it, with room for its media.
func (mr *ModelRunner) encodeRow(r Row) (placedRow, error) {
	if r.Raw {
		if len(r.Messages) > 0 {
			return placedRow{}, fmt.Errorf("a raw prompt has no messages before it")
		}
		return mr.placeMedia(r.Prompt, templates.Media{Images: r.Images, Audio: r.Audio})
	}
	tmpl := templates.DetectTemplate(mr.Extractor.GetModelConfig().Architecture, mr.Tokenizer)
	if len(r.Messages)+len(r.Images)+len(r.Audio) == 0 {
		return mr.placeMedia(tmpl.Format(r.Prompt), templates.Media{})
	}
	prompt := r.Prompt
	switch {
	case prompt != "":
	case len(r.Images) > 0 && mr.Sight != nil:
		prompt = mr.Sight.Prompt()
	case len(r.Audio) > 0 && mr.Hearing != nil:
		prompt = mr.Hearing.Prompt()
	}
	msgs := append(slices.Clone(r.Messages), templates.ChatMessage{Role: "user", Content: prompt, Images: r.Images, Audio: r.Audio})
	msgs, media := templates.MarkMedia(msgs)
	return mr.placeMedia(templates.FormatChat(tmpl, msgs), media)
}

// CreateCompletion runs a batch whose rows differ in length, budget, sampling
// configuration and grammar: a single prompt is a batch of one. onToken (may be
// nil) gets every piece of text a row grows by, stats (may be nil) what the
// call cost; the grammar statistics come back with the texts.
//
// The rows are run longest prompt first (see lengthOrder) and every per-row
// answer, callback index and stats entry is reported in the caller's own order.
func (mr *ModelRunner) CreateCompletion(ctx context.Context, rows []Row, o CompletionOptions, onToken func(seq int, text string), stats *BatchedStats) ([]string, ConstrainStats, error) {
	if mr == nil || mr.Tokenizer == nil || mr.Extractor == nil {
		return nil, ConstrainStats{}, fmt.Errorf("create completion: no model loaded")
	}
	if len(rows) == 0 {
		return nil, ConstrainStats{}, fmt.Errorf("create completion: no prompts")
	}
	maxTokens := o.MaxTokens
	if maxTokens <= 0 {
		maxTokens = 128
	}

	toks, placed := make([][]int32, len(rows)), make([]placedRow, len(rows))
	for i, r := range rows {
		enc, err := mr.encodeRow(r)
		if err != nil {
			return nil, ConstrainStats{}, fmt.Errorf("create completion: tokenise prompt %d: %w", i, err)
		}
		if len(enc.tokens) == 0 {
			return nil, ConstrainStats{}, fmt.Errorf("create completion: prompt %d is empty after formatting", i)
		}
		toks[i], placed[i] = enc.tokens, enc
	}

	order := lengthOrder(toks)
	ordered := inOrder(rows, order)
	extras := &BatchedExtras{
		ImageTokenID: -1, RowConfigs: make([]text.SamplingConfig, len(rows)), RowMaxTokens: make([]int, len(rows)),
		Speculative: o.Speculative, DraftTokens: o.DraftTokens, JacobiWindow: o.JacobiWindow,
	}
	// An empty list is "auto": it is passed on so a strategy an earlier call
	// switched on does not stay on.
	if len(extras.Speculative) == 0 {
		extras.Speculative = []string{"auto"}
	}
	var commands [][]Command
	for i, r := range ordered {
		extras.RowConfigs[i], extras.RowMaxTokens[i] = o.Config, maxTokens
		if r.Config != nil {
			extras.RowConfigs[i] = *r.Config
		}
		if r.MaxTokens > 0 {
			extras.RowMaxTokens[i] = r.MaxTokens
		}
		if len(r.Commands) > 0 && commands == nil {
			commands = make([][]Command, len(rows))
		}
		if commands != nil {
			commands[i] = r.Commands
		}
	}
	if commands != nil {
		var err error
		if extras.Grammar, err = mr.NewCommandGrammar(commands, DEFAULT_GRAMMAR_WIDTH, o.Trigger); err != nil {
			return nil, ConstrainStats{}, fmt.Errorf("create completion: %w", err)
		}
	}

	free, err := mr.perceive(inOrder(placed, order), extras)
	if err != nil {
		return nil, ConstrainStats{}, fmt.Errorf("create completion: %w", err)
	}
	defer free()

	texts, err := mr.GenerateBatched(ctx, inOrder(toks, order), o.Config, maxTokens, orderedOnToken(onToken, order), stats, extras)
	return restoreOrder(texts, stats, order), extras.Grammar.Stats(), err
}
