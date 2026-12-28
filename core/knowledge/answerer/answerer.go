// Package answerer is the generation half of "answer a question from atoms": prompts in, greedy answers out. It is the chat model of the runner (any architecture whose
// template modelrunner/templates detects) behind the compiled batched decode path (GenerateBatched): one call at a time reaches the device, the rows of one call are
// decoded as one continuous batch.
//
// Where the PROMPT is built is a decision of the three-part split (plans/three-layer-split.md section 3): the prompt text (instruction, "[n] source label" lines, the
// citation convention, the cut length of an atom) is answer policy tuned by the answer evaluations and tied to the application's source labels; it lives in the application,
// which hands the finished prompt string to Generate / Stream. This package applies the model's chat template and decodes -- nothing else -- so a different instruction
// never needs a model-runner change.
//
// The memory head (headsync) is read on every decode row when Options.MemHeadDir names a store; empty means the model alone, byte-identical to a build without a head.
package answerer

import (
	"context"
	"fmt"
	"sync"
	"time"

	"github.com/siherrmann/modelrunner/core/knowledge"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/memory/headstore"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/templates"
)

// Options of Open. Only Model (or Runner) is required.
type Options struct {
	// Model is the chat model (GGUF path); Platform "auto" (default), "cpu", "rocm", "cuda", "metal".
	Model, Platform string
	// Slots is the width of the continuous batch (rows decoded at once; 0: 8). More prompts in one call are queued.
	Slots int
	// KVBudgetBytes is the KV budget of the runner (0: 4 GiB). Ignored with Runner.
	KVBudgetBytes int64
	// Runner, when set, is an already loaded runner (knowledge.OpenRunner) to decode on; Close does not close it.
	Runner *llm.ModelRunner
	// MemHeadDir, when set, is a head store directory (written by headsync) the decode reads. A directory without live atoms is the model alone.
	MemHeadDir string
}

// Stats of the last call.
type Stats = llm.BatchedStats

// Answerer decodes prompts.
type Answerer struct {
	mr    *llm.ModelRunner
	own   bool
	tmpl  templates.ChatTemplate
	slots int
	mu    sync.Mutex
	head  *headstore.Store
	// Last are the stats of the last call (prefill / decode durations and token counts).
	Last Stats
}

var greedy = text.SamplingConfig{Temperature: 0, RepetitionPenalty: 1.0}

// Open loads the model (unless Options.Runner is given) and, with MemHeadDir, the head store.
func Open(o Options) (*Answerer, error) {
	mr, own := o.Runner, false
	if mr == nil {
		if o.Model == "" {
			return nil, fmt.Errorf("answerer: Options.Model (GGUF path) or Options.Runner is required")
		}
		var err error
		if mr, err = knowledge.OpenRunner(o.Model, o.Platform, o.KVBudgetBytes); err != nil {
			return nil, err
		}
		own = true
	}
	slots := o.Slots
	if slots <= 0 {
		slots = 8
	}
	a := &Answerer{mr: mr, own: own, slots: slots, tmpl: templates.DetectTemplate(mr.Extractor.GetModelConfig().Architecture, mr.Tokenizer)}
	if o.MemHeadDir != "" {
		st, err := headstore.Open(mr, headstore.Options{Dir: o.MemHeadDir})
		if err != nil {
			if own {
				_ = mr.Close()
			}
			return nil, fmt.Errorf("answerer: head store %s: %w", o.MemHeadDir, err)
		}
		a.head = st
	}
	return a, nil
}

// Close frees the head store first, then the model runner when this Answerer opened it.
func (a *Answerer) Close() error {
	var err error
	if a.head != nil {
		err = a.head.Close()
	}
	if a.own {
		if cerr := a.mr.Close(); err == nil {
			err = cerr
		}
	}
	return err
}

// Runner exposes the runner behind the answers (for an application that runs the selection or a head on the same model).
func (a *Answerer) Runner() *llm.ModelRunner { return a.mr }

func (a *Answerer) extras() *llm.BatchedExtras {
	x := &llm.BatchedExtras{ImageTokenID: -1}
	if a.head != nil {
		x.MemHead = a.head.Head()
	}
	return x
}

func (a *Answerer) encode(prompt string) ([]int32, error) {
	enc, err := a.mr.Tokenizer.Encode(a.tmpl.Format(prompt), true, true)
	if err != nil {
		return nil, err
	}
	if len(enc) == 0 {
		return nil, fmt.Errorf("answerer: empty prompt")
	}
	return enc, nil
}

// Generate runs the prompts (greedy, chat template applied) as one continuous batch and returns one answer per prompt.
func (a *Answerer) Generate(ctx context.Context, prompts []string, maxTokens int) ([]string, error) {
	if len(prompts) == 0 {
		return nil, nil
	}
	toks := make([][]int32, len(prompts))
	for i, p := range prompts {
		var err error
		if toks[i], err = a.encode(p); err != nil {
			return nil, err
		}
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	ex := a.extras()
	if len(toks) > a.slots {
		ex.Slots = a.slots
	}
	var st Stats
	out, err := a.mr.GenerateBatched(ctx, toks, greedy, maxTokens, nil, &st, ex)
	a.Last = st
	return out, err
}

// Stream runs one prompt and hands the text to on as it is produced (on may be nil); it returns the whole answer.
func (a *Answerer) Stream(ctx context.Context, prompt string, maxTokens int, on func(string)) (string, error) {
	toks, err := a.encode(prompt)
	if err != nil {
		return "", err
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	var st Stats
	var cb func(int, string)
	if on != nil {
		cb = func(_ int, s string) { on(s) }
	}
	out, err := a.mr.GenerateBatched(ctx, [][]int32{toks}, greedy, maxTokens, cb, &st, a.extras())
	a.Last = st
	if err != nil {
		return "", err
	}
	if len(out) != 1 {
		return "", fmt.Errorf("answerer: %d outputs for one prompt", len(out))
	}
	return out[0], nil
}

// LastDurations are the prefill and decode times of the last call.
func (a *Answerer) LastDurations() (prefill, decode time.Duration) {
	return a.Last.PrefillDur, a.Last.DecodeDur
}

// LastTokens are the prompt tokens prefilled and the tokens generated by the last call (cost reports).
func (a *Answerer) LastTokens() (prefill, decode int) {
	return a.Last.PrefillTokens, a.Last.DecodeTokens
}
