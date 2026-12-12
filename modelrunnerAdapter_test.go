package modelrunner

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/core/learn/adapter"

	"github.com/siherrmann/modelrunner/model"
)

// fakeTrainer is a KIND_ADAPTER engine that records what it was given: it
// writes an adapter file on create and scores the base model with loss 2 and
// an adapter with loss 1 per example.
type fakeTrainer struct {
	plainEngine
	train, eval []model.TrainExample
	opts        model.TrainOptions
	paths       []string
	learn       model.LearnOptions
	bench       model.BenchOptions
	err         error
}

// CreateAdapter records its input and writes an adapter file to o.Out.
func (f *fakeTrainer) CreateAdapter(_ context.Context, train, eval []model.TrainExample, o model.TrainOptions) (model.TrainResult, error) {
	f.train, f.eval, f.opts = train, eval, o
	if f.err != nil {
		return model.TrainResult{}, f.err
	}
	if err := adapter.Write(o.Out, &adapter.File{Meta: map[string]string{"rank": "4", "steps": "3"}}); err != nil {
		return model.TrainResult{}, err
	}
	return model.TrainResult{Steps: 3, Adapter: o.Out}, nil
}

// EvaluateAdapter records the path and scores every example.
func (f *fakeTrainer) EvaluateAdapter(_ context.Context, path string, exs []model.TrainExample, maxLen int, _ bool) ([]model.ExampleScore, model.EvalResult, error) {
	f.paths = append(f.paths, path)
	f.opts.MaxLen = maxLen
	if f.err != nil {
		return nil, model.EvalResult{}, f.err
	}
	loss := 2.0
	if path != "" {
		loss = 1
	}
	each := make([]model.ExampleScore, len(exs))
	for i := range each {
		each[i] = model.ExampleScore{Loss: loss, Tokens: 1}
	}
	return each, model.EvalResult{Loss: loss, Tokens: float64(len(exs))}, nil
}

// LearnAdapter records the options and accepts the update.
func (f *fakeTrainer) LearnAdapter(_ context.Context, fresh, _, _ []model.TrainExample, o model.LearnOptions) (model.LearnReport, error) {
	f.learn = o
	return model.LearnReport{Accepted: f.err == nil, Fresh: len(fresh)}, f.err
}

// BenchAdapter records the options and reports one sequence.
func (f *fakeTrainer) BenchAdapter(_ context.Context, o model.BenchOptions) (model.BenchResult, error) {
	f.bench = o
	return model.BenchResult{Seqs: 1, Tokens: o.Tokens}, f.err
}

// writeExamples writes n pre-tokenized examples as JSONL and returns the path.
func writeExamples(t *testing.T, n int) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "data.jsonl")
	var b []byte
	for i := 0; i < n; i++ {
		b = append(b, []byte(`{"tokens":[1,2,3]}`+"\n")...)
	}
	require.NoError(t, os.WriteFile(path, b, 0o600))
	return path
}

func TestModelRunner_loadAdapter(t *testing.T) {
	t.Run("a missing checkpoint fails", func(t *testing.T) {
		mr, err := Open(context.Background(), Options{Platform: gpuer.PLATFORM_CPU})
		require.NoError(t, err)
		_, err = mr.loadAdapter(context.Background(), &model.Model{Kind: model.KIND_ADAPTER, Path: filepath.Join(t.TempDir(), "nope.gguf")})
		assert.Error(t, err)
	})

	t.Run("a cancelled context loads nothing", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := testRunner(t).loadAdapter(ctx, &model.Model{Kind: model.KIND_ADAPTER, Path: "/models/a.gguf"})
		assert.ErrorIs(t, err, context.Canceled)
	})
}

func TestModelRunner_CreateAdapter(t *testing.T) {
	ctx := context.Background()

	t.Run("trains on the data and returns the result and the metadata", func(t *testing.T) {
		mr := testRunner(t)
		f := &fakeTrainer{}
		addFake(mr, "m", model.KIND_ADAPTER, f)
		out := filepath.Join(t.TempDir(), "a.safetensors")
		o := model.DefaultTrainOptions()
		o.Epochs = 7

		got, err := mr.CreateAdapter(ctx, &model.Adapter{Model: "m", Path: out, Data: writeExamples(t, 3), Eval: writeExamples(t, 2), Options: &o})
		require.NoError(t, err)
		assert.Len(t, f.train, 3)
		assert.Len(t, f.eval, 2)
		assert.Equal(t, out, f.opts.Out, "the adapter is written to Path")
		assert.Equal(t, 7, f.opts.Epochs)
		assert.Equal(t, 3, got.Result.Steps)
		assert.Equal(t, "3", got.Meta["steps"])
	})

	t.Run("nil options train with the defaults", func(t *testing.T) {
		mr := testRunner(t)
		f := &fakeTrainer{}
		addFake(mr, "m", model.KIND_ADAPTER, f)
		_, err := mr.CreateAdapter(ctx, &model.Adapter{Model: "m", Path: filepath.Join(t.TempDir(), "a.safetensors"), Data: writeExamples(t, 1)})
		require.NoError(t, err)
		assert.Equal(t, model.DefaultTrainOptions().Epochs, f.opts.Epochs)
		assert.Nil(t, f.eval)
	})

	t.Run("an adapter without data is invalid", func(t *testing.T) {
		_, err := testRunner(t).CreateAdapter(ctx, &model.Adapter{Model: "m", Path: "a.safetensors"})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})

	t.Run("a missing data file fails", func(t *testing.T) {
		_, err := testRunner(t).CreateAdapter(ctx, &model.Adapter{Model: "m", Path: "a.safetensors", Data: filepath.Join(t.TempDir(), "nope.jsonl")})
		assert.ErrorIs(t, err, os.ErrNotExist)
	})

	t.Run("a missing eval file fails", func(t *testing.T) {
		_, err := testRunner(t).CreateAdapter(ctx, &model.Adapter{Model: "m", Path: "a.safetensors", Data: writeExamples(t, 1), Eval: filepath.Join(t.TempDir(), "nope.jsonl")})
		assert.ErrorIs(t, err, os.ErrNotExist)
	})

	t.Run("a model of another kind is refused", func(t *testing.T) {
		mr := testRunner(t)
		addFake(mr, "e", model.KIND_EMBEDDING, &plainEngine{})
		_, err := mr.CreateAdapter(ctx, &model.Adapter{Model: "e", Path: "a.safetensors", Data: writeExamples(t, 1)})
		assert.ErrorIs(t, err, model.ErrKind)
	})

	t.Run("the error of the engine is wrapped", func(t *testing.T) {
		mr := testRunner(t)
		boom := errors.New("boom")
		addFake(mr, "m", model.KIND_ADAPTER, &fakeTrainer{err: boom})
		_, err := mr.CreateAdapter(ctx, &model.Adapter{Model: "m", Path: "a.safetensors", Data: writeExamples(t, 1)})
		assert.ErrorIs(t, err, boom)
		assert.ErrorContains(t, err, "create adapter a.safetensors")
	})
}

func TestModelRunner_GetAdapter(t *testing.T) {
	ctx := context.Background()

	t.Run("reads the metadata of the file", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "a.safetensors")
		require.NoError(t, adapter.Write(path, &adapter.File{Meta: map[string]string{"rank": "8", "base": "toy"}}))
		got, err := testRunner(t).GetAdapter(ctx, path)
		require.NoError(t, err)
		assert.Equal(t, path, got.Path)
		assert.Equal(t, "toy", got.Meta["base"])
	})

	t.Run("a missing file is not found", func(t *testing.T) {
		_, err := testRunner(t).GetAdapter(ctx, filepath.Join(t.TempDir(), "nope.safetensors"))
		assert.ErrorIs(t, err, model.ErrNotFound)
	})

	t.Run("a file that is no adapter fails", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "a.safetensors")
		require.NoError(t, os.WriteFile(path, []byte("x"), 0o600))
		_, err := testRunner(t).GetAdapter(ctx, path)
		assert.ErrorContains(t, err, "get adapter")
	})

	t.Run("an empty path is invalid", func(t *testing.T) {
		_, err := testRunner(t).GetAdapter(ctx, "")
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
}

func TestModelRunner_EvaluateAdapter(t *testing.T) {
	ctx := context.Background()

	t.Run("scores the base model and the adapter", func(t *testing.T) {
		mr := testRunner(t)
		f := &fakeTrainer{}
		addFake(mr, "m", model.KIND_ADAPTER, f)
		got, err := mr.EvaluateAdapter(ctx, &model.Adapter{Model: "m", Path: "a.safetensors", Data: writeExamples(t, 2)})
		require.NoError(t, err)
		assert.Equal(t, []string{"", "a.safetensors"}, f.paths)
		assert.Equal(t, model.DefaultTrainOptions().MaxLen, f.opts.MaxLen)
		assert.Equal(t, 2.0, got.Result.EvalBefore.Loss)
		assert.Equal(t, 1.0, got.Result.EvalAfter.Loss)
		assert.Equal(t, []model.AdapterScore{
			{Base: model.ExampleScore{Loss: 2, Tokens: 1}, Adapter: model.ExampleScore{Loss: 1, Tokens: 1}},
			{Base: model.ExampleScore{Loss: 2, Tokens: 1}, Adapter: model.ExampleScore{Loss: 1, Tokens: 1}},
		}, got.Scores)
	})

	t.Run("reads the length of the options", func(t *testing.T) {
		mr := testRunner(t)
		f := &fakeTrainer{}
		addFake(mr, "m", model.KIND_ADAPTER, f)
		_, err := mr.EvaluateAdapter(ctx, &model.Adapter{Model: "m", Path: "a.safetensors", Data: writeExamples(t, 1), Options: &model.TrainOptions{MaxLen: 64}})
		require.NoError(t, err)
		assert.Equal(t, 64, f.opts.MaxLen)
	})

	t.Run("an adapter without a model is invalid", func(t *testing.T) {
		_, err := testRunner(t).EvaluateAdapter(ctx, &model.Adapter{Path: "a.safetensors", Data: "d.jsonl"})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})

	t.Run("a missing data file fails", func(t *testing.T) {
		_, err := testRunner(t).EvaluateAdapter(ctx, &model.Adapter{Model: "m", Path: "a.safetensors", Data: filepath.Join(t.TempDir(), "nope.jsonl")})
		assert.ErrorIs(t, err, os.ErrNotExist)
	})

	t.Run("an unknown model is not found", func(t *testing.T) {
		_, err := testRunner(t).EvaluateAdapter(ctx, &model.Adapter{Model: "nope", Path: "a.safetensors", Data: writeExamples(t, 1)})
		assert.ErrorIs(t, err, model.ErrNotFound)
	})

	t.Run("the error of the engine is wrapped", func(t *testing.T) {
		mr := testRunner(t)
		boom := errors.New("boom")
		addFake(mr, "m", model.KIND_ADAPTER, &fakeTrainer{err: boom})
		_, err := mr.EvaluateAdapter(ctx, &model.Adapter{Model: "m", Path: "a.safetensors", Data: writeExamples(t, 1)})
		assert.ErrorIs(t, err, boom)
	})
}

func TestModelRunner_LearnAdapter(t *testing.T) {
	ctx := context.Background()

	t.Run("returns the report of the update", func(t *testing.T) {
		mr := testRunner(t)
		f := &fakeTrainer{}
		addFake(mr, "m", model.KIND_ADAPTER, f)
		o := model.DefaultLearnOptions()
		o.Store = "store"
		rep, err := mr.LearnAdapter(ctx, "m", make([]model.TrainExample, 2), nil, nil, o)
		require.NoError(t, err)
		assert.True(t, rep.Accepted)
		assert.Equal(t, 2, rep.Fresh)
		assert.Equal(t, "store", f.learn.Store)
	})

	t.Run("an unknown model is not found", func(t *testing.T) {
		_, err := testRunner(t).LearnAdapter(ctx, "nope", nil, nil, nil, model.LearnOptions{})
		assert.ErrorIs(t, err, model.ErrNotFound)
	})

	t.Run("the error of the engine is wrapped", func(t *testing.T) {
		mr := testRunner(t)
		boom := errors.New("boom")
		addFake(mr, "m", model.KIND_ADAPTER, &fakeTrainer{err: boom})
		_, err := mr.LearnAdapter(ctx, "m", nil, nil, nil, model.LearnOptions{})
		assert.ErrorIs(t, err, boom)
		assert.ErrorContains(t, err, `learn adapter on model "m"`)
	})
}

func TestModelRunner_BenchAdapter(t *testing.T) {
	ctx := context.Background()

	t.Run("returns the measurement", func(t *testing.T) {
		mr := testRunner(t)
		f := &fakeTrainer{}
		addFake(mr, "m", model.KIND_ADAPTER, f)
		res, err := mr.BenchAdapter(ctx, "m", model.BenchOptions{Tokens: 64})
		require.NoError(t, err)
		assert.Equal(t, 64, res.Tokens)
		assert.Equal(t, 64, f.bench.Tokens)
	})

	t.Run("a model of another kind is refused", func(t *testing.T) {
		mr := testRunner(t)
		addFake(mr, "e", model.KIND_EMBEDDING, &plainEngine{})
		_, err := mr.BenchAdapter(ctx, "e", model.BenchOptions{})
		assert.ErrorIs(t, err, model.ErrKind)
	})

	t.Run("the error of the engine is wrapped", func(t *testing.T) {
		mr := testRunner(t)
		boom := errors.New("boom")
		addFake(mr, "m", model.KIND_ADAPTER, &fakeTrainer{err: boom})
		_, err := mr.BenchAdapter(ctx, "m", model.BenchOptions{})
		assert.ErrorIs(t, err, boom)
	})
}

func Test_trainOptions(t *testing.T) {
	t.Run("nil options are the defaults", func(t *testing.T) {
		assert.Equal(t, model.DefaultTrainOptions().MaxLen, trainOptions(&model.Adapter{}).MaxLen)
	})

	t.Run("given options are kept", func(t *testing.T) {
		assert.Equal(t, 3, trainOptions(&model.Adapter{Options: &model.TrainOptions{Epochs: 3}}).Epochs)
	})
}
