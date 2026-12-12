package finetune

import (
	"context"
	"errors"
	"fmt"

	"github.com/siherrmann/modelrunner/core/training/fit"
	"github.com/siherrmann/modelrunner/model"
)

// CreateChoice answers each prompt with a choice among options, the way a decision model does: one forward pass over the prompt, then the
// probabilities of the options' first tokens, renormalized over the options, with the adapter SetAdapter chose. The prompts are the exact text the model continues (chat
// template applied, ending where the answer starts); every option must begin with its own token in that position. Train the attached
// adapter on examples whose learned segment is one of the options to turn the model into a decision model for that question.
func (f *FineTuner) CreateChoice(ctx context.Context, prompts []string, options []string, bos bool) ([]model.Choice, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.tok == nil {
		return nil, errors.New("finetune: the model has no tokenizer")
	}
	if len(options) < 2 {
		return nil, errors.New("finetune: a decision needs at least two options")
	}
	out := make([]model.Choice, len(prompts))
	for i, p := range prompts {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		ids, err := f.tok.Encode(p, bos, true)
		if err != nil {
			return nil, err
		}
		cand, err := f.optionTokens(p, ids, options, bos)
		if err != nil {
			return nil, fmt.Errorf("prompt %d: %w", i, err)
		}
		probs, err := fit.NextTokenProbs(f.model, ids, cand)
		if err != nil {
			return nil, err
		}
		out[i] = model.Choice{Options: options, P: probs}
	}
	return out, nil
}

// optionTokens returns, for each option, the first token the tokenizer produces for it right after the prompt (tokenized in context, so a
// leading space marker or a merge with the prompt's end is taken into account), and checks that the options start with distinct tokens.
func (f *FineTuner) optionTokens(prompt string, promptIDs []int32, options []string, bos bool) ([]int32, error) {
	ids := make([]int32, len(options))
	seen := map[int32]string{}
	for i, o := range options {
		full, err := f.tok.Encode(prompt+o, bos, true)
		if err != nil {
			return nil, err
		}
		if len(full) <= len(promptIDs) || !equalIDs(full[:len(promptIDs)], promptIDs) {
			return nil, fmt.Errorf("finetune: option %q merges with the end of the prompt; end the prompt at a token boundary (a newline or a space)", o)
		}
		ids[i] = full[len(promptIDs)]
		if prev, dup := seen[ids[i]]; dup {
			return nil, fmt.Errorf("finetune: options %q and %q start with the same token; use options with distinct first tokens", prev, o)
		}
		seen[ids[i]] = o
	}
	return ids, nil
}

// equalIDs reports whether a and b are the same token ids.
func equalIDs(a, b []int32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
