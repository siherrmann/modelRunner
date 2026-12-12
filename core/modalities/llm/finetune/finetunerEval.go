package finetune

import (
	"context"
	"errors"

	"github.com/siherrmann/modelrunner/core/training/fit"
	"github.com/siherrmann/modelrunner/model"
)

// EvaluateAdapter scores the examples with the adapter file at path ("" = the base model) on the training graph: teacher-forced loss and
// token accuracy over the trained tokens, per example in order and over all of them. Sequences are truncated to maxLen tokens (0 = no
// limit). The adapter SetAdapter chose is attached again afterwards.
func (f *FineTuner) EvaluateAdapter(ctx context.Context, path string, exs []model.TrainExample, maxLen int, bos bool) (each []model.ExampleScore, r model.EvalResult, err error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return nil, model.EvalResult{}, err
	}
	ds, err := f.examples(exs, bos)
	if err != nil {
		return nil, model.EvalResult{}, err
	}
	defer func() { err = errors.Join(err, f.restore()) }()
	if path == "" {
		f.clearAdapter()
	} else if err := f.useAdapter(path); err != nil {
		return nil, model.EvalResult{}, err
	}
	return fit.EvaluateEach(f.model, ds, maxLen)
}

// Generate decodes up to maxTokens tokens greedily after the prompt (special tokens in the prompt are parsed) with the training graph, the
// attached adapter included. It checks the training path end to end; for serving use the inference pipelines.
func (f *FineTuner) Generate(prompt string, maxTokens int, bos bool) (string, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.tok == nil {
		return "", errors.New("finetune: the model has no tokenizer")
	}
	ids, err := f.tok.Encode(prompt, bos, true)
	if err != nil {
		return "", err
	}
	stop := map[int32]bool{}
	for _, id := range f.tok.StopIDs() {
		stop[id] = true
	}
	out, err := fit.Greedy(f.model, ids, maxTokens, stop)
	if err != nil {
		return "", err
	}
	return f.tok.Decode(out)
}
