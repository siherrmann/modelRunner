package brain

import (
	"context"

	"github.com/siherrmann/modelrunner/core/memory/caller"
	"github.com/siherrmann/modelrunner/core/memory/worker"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/templates"
)

// brain_models.go: the implementations of the model-bound interfaces of the memory parts. filler declares Encoder/Detokenizer, caller
// Tokenizer, the worker Generator, Replayer and AdapterSlots (the Trainer of the consolidation job is a separate process started by the cli); the
// brain is the only place that knows the loaded model.

// plainTok is the loaded tokenizer as the memory parts see it: plain encoding (no BOS, no special tokens) and decoding. It implements filler.Encoder,
// filler.Detokenizer and caller.Tokenizer.
type plainTok struct{ mr *llm.ModelRunner }

func (t plainTok) Encode(s string) ([]int32, error)    { return t.mr.Tokenizer.Encode(s, false, false) }
func (t plainTok) Decode(toks []int32) (string, error) { return t.mr.Tokenizer.Decode(toks) }

// thinkSuffix closes the reasoning block of a model that has one before it opens it (noThink).
func thinkSuffix(mr *llm.ModelRunner, noThink bool) string {
	if noThink && mr.Tokenizer.LookupToken("<think>") >= 0 {
		return "<think>\n\n</think>\n\n"
	}
	return ""
}

// oneShot is one greedy generation for a single user message (no history): the shared body of the idle-time scratch generation and the
// golden replay. The raw model output is returned.
func oneShot(ctx context.Context, mr *llm.ModelRunner, tmpl templates.ChatTemplate, user, prefill string, noThink bool, maxNew int, st *llm.BatchedStats) (string, error) {
	prompt := templates.FormatChat(tmpl, []templates.ChatMessage{{Role: "user", Content: user}}) + thinkSuffix(mr, noThink) + prefill
	toks, err := mr.Tokenizer.Encode(prompt, true, true)
	if err != nil {
		return "", err
	}
	out, err := mr.GenerateBatched(ctx, [][]int32{toks}, greedyCfg, maxNew, nil, st, &llm.BatchedExtras{ImageTokenID: -1})
	if err != nil {
		return "", err
	}
	return out[0], nil
}

// scratchGen implements worker.Generator with the model of the Endless: a throw-away turn of a scratch user (no admission, nothing is kept in
// any stream). It takes the turn lock, so a turn that arrives waits for the generation being written.
type scratchGen struct{ e *Endless }

// Generate implements worker.Generator.
func (g scratchGen) Generate(ctx context.Context, prompt, prefill string, maxNew int) (string, error) {
	g.e.turnMu.Lock()
	defer g.e.turnMu.Unlock()
	return oneShot(ctx, g.e.MR, g.e.tmpl, prompt, prefill, true, maxNew, &g.e.LastStats)
}

// replayer implements worker.Replayer.
type replayer struct {
	mr      *llm.ModelRunner
	tmpl    templates.ChatTemplate
	maxNew  int
	noThink bool
}

// NewReplayer answers questions under given excerpts with whatever adapter stack the runner currently holds (greedy, no history, no
// retrieval): how the golden log is replayed with a candidate adapter stack.
func NewReplayer(mr *llm.ModelRunner, maxNew int, noThink bool) worker.Replayer {
	return replayer{mr: mr, tmpl: templates.DetectTemplate(mr.Extractor.GetModelConfig().Architecture, mr.Tokenizer), maxNew: maxNew, noThink: noThink}
}

// Replay implements worker.Replayer.
func (r replayer) Replay(ctx context.Context, excerpts []string, question string) (string, error) {
	out, err := oneShot(ctx, r.mr, r.tmpl, caller.PresentNotes(excerpts, question), "", r.noThink, r.maxNew, nil)
	if err != nil {
		return "", err
	}
	return stripThinking(out), nil
}

// poolSlots implements worker.AdapterSlots over the device pool of the runner.
type poolSlots struct{ *llm.AdapterSlots }

// Loaded implements worker.AdapterSlots.
func (p poolSlots) Loaded() map[string]string {
	have := map[string]string{}
	for _, si := range p.Info() {
		have[si.Role] = si.ID
	}
	return have
}

// Load implements worker.AdapterSlots.
func (p poolSlots) Load(reg *worker.AdapterRegistry, role string) error {
	_, err := p.LoadFromRegistry(reg, role)
	return err
}

// UsePrincipals implements worker.AdapterSlots.
func (p poolSlots) UsePrincipals(acting []string) error {
	_, err := p.AdapterSlots.UsePrincipals(acting)
	return err
}
