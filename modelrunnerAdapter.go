package modelrunner

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"

	"github.com/siherrmann/gpuer/core/learn/adapter"

	"github.com/siherrmann/modelrunner/core/modalities/llm/finetune"
	"github.com/siherrmann/modelrunner/model"
)

// adapterTrainer is a loaded KIND_ADAPTER model: it trains, scores, learns
// and benchmarks low-rank adapters on the training graph.
type adapterTrainer interface {
	CreateAdapter(ctx context.Context, train, eval []model.TrainExample, o model.TrainOptions) (model.TrainResult, error)
	EvaluateAdapter(ctx context.Context, path string, exs []model.TrainExample, maxLen int, bos bool) ([]model.ExampleScore, model.EvalResult, error)
	LearnAdapter(ctx context.Context, fresh, replay, holdout []model.TrainExample, o model.LearnOptions) (model.LearnReport, error)
	BenchAdapter(ctx context.Context, o model.BenchOptions) (model.BenchResult, error)
}

// loadAdapter opens the GGUF language model m names for training on the
// device of the runner, with m.Adapter attached when it is set.
func (mr *ModelRunner) loadAdapter(ctx context.Context, m *model.Model) (engine, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	var log io.Writer
	if mr.o.Verbose {
		log = os.Stderr
	}
	ft, err := finetune.New(m.Path, finetune.Options{Platform: mr.o.Platform, Log: log})
	if err != nil {
		return nil, err
	}
	if m.Adapter != "" {
		if err := ft.SetAdapter(m.Adapter, m.AdapterScale); err != nil {
			return nil, errors.Join(err, ft.Close())
		}
	}
	m.Architecture = ft.Info().Name
	return ft, nil
}

// CreateAdapter trains a low-rank adapter on the model a.Model with the
// examples of a.Data (scored before and after on a.Eval, when set) and writes
// it to a.Path. A cancelled context stops the run between examples: the file
// then holds what was trained so far and Result says Interrupted.
func (mr *ModelRunner) CreateAdapter(ctx context.Context, a *model.Adapter) (*model.Adapter, error) {
	if err := model.Validate(a, model.TAG_CREATE); err != nil {
		return nil, err
	}
	train, err := model.ReadTrainExamples(a.Data)
	if err != nil {
		return nil, fmt.Errorf("create adapter %s: %w", a.Path, err)
	}
	var eval []model.TrainExample
	if a.Eval != "" {
		if eval, err = model.ReadTrainExamples(a.Eval); err != nil {
			return nil, fmt.Errorf("create adapter %s: %w", a.Path, err)
		}
	}
	o := trainOptions(a)
	o.Out = a.Path
	t, done, err := engineOf[adapterTrainer](mr, a.Model)
	if err != nil {
		return nil, err
	}
	defer done()
	res, err := t.CreateAdapter(ctx, train, eval, o)
	if err != nil {
		return nil, fmt.Errorf("create adapter %s: %w", a.Path, err)
	}
	f, err := adapter.Read(a.Path)
	if err != nil {
		return nil, fmt.Errorf("create adapter %s: %w", a.Path, err)
	}
	out := *a
	out.Result, out.Meta = res, f.Meta
	return &out, nil
}

// GetAdapter reads the metadata of the adapter file at path.
func (mr *ModelRunner) GetAdapter(ctx context.Context, path string) (*model.Adapter, error) {
	if path == "" {
		return nil, fmt.Errorf("get adapter: the path is empty: %w", model.ErrInvalid)
	}
	f, err := adapter.Read(path)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, fmt.Errorf("adapter %s: %w", path, model.ErrNotFound)
	}
	if err != nil {
		return nil, fmt.Errorf("get adapter %s: %w", path, err)
	}
	return &model.Adapter{Path: path, Meta: f.Meta}, nil
}

// EvaluateAdapter scores the examples of a.Data with the base model a.Model
// (Result.EvalBefore) and with the adapter a.Path (Result.EvalAfter), every
// example in Scores. It reads MaxLen and BOS of a.Options.
func (mr *ModelRunner) EvaluateAdapter(ctx context.Context, a *model.Adapter) (*model.Adapter, error) {
	if err := model.Validate(a, model.TAG_CREATE); err != nil {
		return nil, err
	}
	exs, err := model.ReadTrainExamples(a.Data)
	if err != nil {
		return nil, fmt.Errorf("evaluate adapter %s: %w", a.Path, err)
	}
	o := trainOptions(a)
	t, done, err := engineOf[adapterTrainer](mr, a.Model)
	if err != nil {
		return nil, err
	}
	defer done()
	baseEach, base, err := t.EvaluateAdapter(ctx, "", exs, o.MaxLen, o.BOS)
	if err != nil {
		return nil, fmt.Errorf("evaluate the base model %s: %w", a.Model, err)
	}
	adEach, ad, err := t.EvaluateAdapter(ctx, a.Path, exs, o.MaxLen, o.BOS)
	if err != nil {
		return nil, fmt.Errorf("evaluate adapter %s: %w", a.Path, err)
	}
	out := *a
	out.Result = model.TrainResult{EvalBefore: base, EvalAfter: ad, Adapter: a.Path}
	out.Scores = make([]model.AdapterScore, len(baseEach))
	for i := range baseEach {
		out.Scores[i] = model.AdapterScore{Base: baseEach[i], Adapter: adEach[i]}
	}
	return &out, nil
}

// LearnAdapter is one gated online update on the model modelID: it learns
// fresh mixed with replay and commits a checkpoint to o.Store only when the
// fresh loss dropped and the holdout loss did not rise (LearnOptions).
func (mr *ModelRunner) LearnAdapter(ctx context.Context, modelID string, fresh, replay, holdout []model.TrainExample, o model.LearnOptions) (model.LearnReport, error) {
	t, done, err := engineOf[adapterTrainer](mr, modelID)
	if err != nil {
		return model.LearnReport{}, err
	}
	defer done()
	rep, err := t.LearnAdapter(ctx, fresh, replay, holdout, o)
	if err != nil {
		return rep, fmt.Errorf("learn adapter on model %q: %w", modelID, err)
	}
	return rep, nil
}

// BenchAdapter measures the training throughput of the model modelID.
func (mr *ModelRunner) BenchAdapter(ctx context.Context, modelID string, o model.BenchOptions) (model.BenchResult, error) {
	t, done, err := engineOf[adapterTrainer](mr, modelID)
	if err != nil {
		return model.BenchResult{}, err
	}
	defer done()
	res, err := t.BenchAdapter(ctx, o)
	if err != nil {
		return res, fmt.Errorf("bench adapter on model %q: %w", modelID, err)
	}
	return res, nil
}

// trainOptions are the options of a: a.Options, or DefaultTrainOptions.
func trainOptions(a *model.Adapter) model.TrainOptions {
	if a.Options != nil {
		return *a.Options
	}
	return model.DefaultTrainOptions()
}
