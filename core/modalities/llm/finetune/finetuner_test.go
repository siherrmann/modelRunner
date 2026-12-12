package finetune_test

import (
	"context"
	"math/rand"
	"os"
	"path/filepath"
	"testing"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/core/learn/adapter"
	"github.com/siherrmann/modelrunner/core/modalities/llm/finetune"
	"github.com/siherrmann/modelrunner/core/training/weights/weightstest"
	"github.com/siherrmann/modelrunner/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// toyModel writes a tiny random GGUF and opens it on the host.
func toyModel(t *testing.T) (*finetune.FineTuner, string) {
	t.Helper()
	dir := t.TempDir()
	path := toyGGUF(t, dir)
	f, err := finetune.New(path, finetune.Options{Platform: gpuer.PLATFORM_CPU})
	require.NoError(t, err)
	t.Cleanup(func() { _ = f.Close() })
	return f, dir
}

// toyGGUF writes a tiny random GGUF into dir and returns its path.
func toyGGUF(t *testing.T, dir string) string {
	t.Helper()
	_, _, image := weightstest.Fixture(t, weightstest.Quants[0], 9)
	path := filepath.Join(dir, "m.gguf")
	require.NoError(t, os.WriteFile(path, image, 0o600))
	return path
}

// toyExamples are pre-tokenized: the first 3 tokens are context, the rest is learned.
func toyExamples() []model.TrainExample {
	rng := rand.New(rand.NewSource(2)) // #nosec G404 -- test data
	var exs []model.TrainExample
	for i := 0; i < 4; i++ {
		ex := model.TrainExample{Tokens: make([]int32, 9), Mask: make([]bool, 9)}
		for j := range ex.Tokens {
			ex.Tokens[j] = int32(rng.Intn(32))
			ex.Mask[j] = j >= 3
		}
		exs = append(exs, ex)
	}
	return exs
}

// trainToy trains a small adapter on the toy examples and returns its path and the result.
func trainToy(t *testing.T, f *finetune.FineTuner, dir string) (string, model.TrainResult) {
	t.Helper()
	exs := toyExamples()
	o := model.DefaultTrainOptions()
	o.Out = filepath.Join(dir, "a.safetensors")
	o.LoRA.Rank, o.LoRA.Targets = 4, []string{"all"}
	o.LR, o.Epochs, o.Batch, o.Warmup = 1e-2, 30, 4, 1
	res, err := f.CreateAdapter(context.Background(), exs, exs, o)
	require.NoError(t, err)
	return o.Out, res
}

func TestNew(t *testing.T) {
	t.Run("opens a GGUF on the host", func(t *testing.T) {
		f, _ := toyModel(t)
		assert.Equal(t, "cpu", f.Info().Device)
	})

	t.Run("a missing file is an error", func(t *testing.T) {
		_, err := finetune.New(filepath.Join(t.TempDir(), "missing.gguf"), finetune.Options{Platform: gpuer.PLATFORM_CPU})
		assert.Error(t, err)
	})
}

func TestFineTuner_Close(t *testing.T) {
	t.Run("a second close does nothing", func(t *testing.T) {
		f, err := finetune.New(toyGGUF(t, t.TempDir()), finetune.Options{Platform: gpuer.PLATFORM_CPU})
		require.NoError(t, err)
		assert.NoError(t, f.Close())
		assert.NoError(t, f.Close())
	})
}

func TestFineTuner_Info(t *testing.T) {
	t.Run("describes the architecture and the device", func(t *testing.T) {
		f, _ := toyModel(t)
		info := f.Info()
		assert.Equal(t, "cpu", info.Device)
		assert.Equal(t, 32, info.Vocab)
		assert.Positive(t, info.Layers)
	})
}

func TestFineTuner_CreateAdapter(t *testing.T) {
	t.Run("training lowers the eval loss and writes the adapter", func(t *testing.T) {
		f, dir := toyModel(t)
		exs := toyExamples()
		o := model.DefaultTrainOptions()
		o.Out = filepath.Join(dir, "a.safetensors")
		o.LoRA.Rank, o.LoRA.Targets = 4, []string{"all"}
		o.LR, o.Epochs, o.Batch, o.Warmup = 1e-2, 30, 4, 1
		var steps int
		o.OnStep = func(i model.StepInfo) {
			steps++
			assert.Equal(t, 30, i.Steps)
		}

		res, err := f.CreateAdapter(context.Background(), exs, exs, o)
		require.NoError(t, err)
		assert.Equal(t, 30, res.Steps)
		assert.Equal(t, 30, steps)
		assert.Equal(t, o.Out, res.Adapter)
		assert.False(t, res.Interrupted)
		assert.Less(t, res.EvalAfter.Loss, res.EvalBefore.Loss*0.5, "training does not help")

		file, err := adapter.Read(o.Out)
		require.NoError(t, err)
		assert.Equal(t, "30", file.Meta["steps"])
	})

	schedule := func(t *testing.T, s model.LRSchedule) []float64 {
		f, dir := toyModel(t)
		o := model.DefaultTrainOptions()
		o.Out = filepath.Join(dir, "a.safetensors")
		o.LoRA.Targets = []string{"all"}
		o.LR, o.Schedule, o.Warmup, o.Epochs, o.Batch = 1e-2, s, 2, 6, 4
		var lrs []float64
		o.OnStep = func(i model.StepInfo) { lrs = append(lrs, i.LR) }
		_, err := f.CreateAdapter(context.Background(), toyExamples(), nil, o)
		require.NoError(t, err)
		require.Len(t, lrs, 6)
		return lrs
	}

	t.Run("a constant schedule keeps the rate after the warmup", func(t *testing.T) {
		lrs := schedule(t, model.LR_SCHEDULE_CONSTANT)
		assert.InDeltaSlice(t, []float64{5e-3, 1e-2, 1e-2, 1e-2, 1e-2, 1e-2}, lrs, 1e-12)
	})

	t.Run("a cosine schedule decays after the peak", func(t *testing.T) {
		lrs := schedule(t, model.LR_SCHEDULE_COSINE)
		assert.InDelta(t, 1e-2, lrs[2], 1e-12, "the peak after the warmup")
		for i := 3; i < len(lrs); i++ {
			assert.Less(t, lrs[i], lrs[i-1], "decays after the peak")
		}
		assert.Greater(t, lrs[5], 1e-3, "stays above the floor before the end")
	})

	t.Run("an invalid schedule is refused", func(t *testing.T) {
		f, dir := toyModel(t)
		o := model.DefaultTrainOptions()
		o.Out, o.Schedule = filepath.Join(dir, "a.safetensors"), "linear"
		_, err := f.CreateAdapter(context.Background(), toyExamples(), nil, o)
		assert.ErrorContains(t, err, "unknown learning-rate schedule")
		o.Schedule, o.MinLRFrac = model.LR_SCHEDULE_COSINE, 2
		_, err = f.CreateAdapter(context.Background(), toyExamples(), nil, o)
		assert.ErrorContains(t, err, "MinLRFrac")
	})

	t.Run("the options and examples are checked", func(t *testing.T) {
		f, dir := toyModel(t)
		o := model.DefaultTrainOptions()
		o.Out = ""
		_, err := f.CreateAdapter(context.Background(), toyExamples(), nil, o)
		assert.ErrorContains(t, err, "Out is required")

		o.Out = filepath.Join(dir, "a.safetensors")
		_, err = f.CreateAdapter(context.Background(), nil, nil, o)
		assert.ErrorContains(t, err, "no training examples")

		_, err = f.CreateAdapter(context.Background(), []model.TrainExample{{Segments: []model.TrainSegment{{Text: "hi", Train: true}}}}, nil, o)
		assert.ErrorContains(t, err, "no tokenizer", "the toy model has no tokenizer, so text examples are rejected")
	})

	t.Run("an interrupted run still writes the adapter", func(t *testing.T) {
		f, dir := toyModel(t)
		o := model.DefaultTrainOptions()
		o.Out = filepath.Join(dir, "a.safetensors")
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		res, err := f.CreateAdapter(ctx, toyExamples(), nil, o)
		require.NoError(t, err)
		assert.True(t, res.Interrupted)
		_, err = os.Stat(o.Out)
		assert.NoError(t, err)
	})
}

func TestFineTuner_EvaluateAdapter(t *testing.T) {
	t.Run("scores the base model and an adapter file", func(t *testing.T) {
		f, dir := toyModel(t)
		path, res := trainToy(t, f, dir)
		exs := toyExamples()

		_, base, err := f.EvaluateAdapter(context.Background(), "", exs, 0, false)
		require.NoError(t, err)
		assert.InDelta(t, res.EvalBefore.Loss, base.Loss, 1e-4)
		assert.Equal(t, 24.0, base.Tokens, "4 examples with 6 trained tokens each")

		each, tuned, err := f.EvaluateAdapter(context.Background(), path, exs, 0, false)
		require.NoError(t, err)
		assert.Len(t, each, len(exs))
		assert.InDelta(t, res.EvalAfter.Loss, tuned.Loss, 1e-4)
	})

	t.Run("a missing adapter file is an error", func(t *testing.T) {
		f, dir := toyModel(t)
		_, _, err := f.EvaluateAdapter(context.Background(), filepath.Join(dir, "missing.safetensors"), toyExamples(), 0, false)
		assert.Error(t, err)
	})

	t.Run("a cancelled context is refused", func(t *testing.T) {
		f, _ := toyModel(t)
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, _, err := f.EvaluateAdapter(ctx, "", toyExamples(), 0, false)
		assert.ErrorIs(t, err, context.Canceled)
	})
}

func TestFineTuner_LearnAdapter(t *testing.T) {
	t.Run("an update that lowers the fresh loss is committed", func(t *testing.T) {
		f, dir := toyModel(t)
		exs := toyExamples()
		o := model.DefaultLearnOptions()
		o.Store, o.Base = filepath.Join(dir, "store"), "toy"
		o.LoRA.Rank, o.LoRA.Targets = 4, []string{"all"}
		o.LR, o.Steps, o.MinGain = 1e-2, 20, 0.001

		rep, err := f.LearnAdapter(context.Background(), exs[2:], exs[:2], nil, o)
		require.NoError(t, err)
		assert.Equal(t, 2, rep.Fresh)
		assert.True(t, rep.Accepted, rep.Reason)
		assert.NotEmpty(t, rep.Checkpoint)
		assert.Less(t, rep.FreshAfter, rep.FreshBefore)
	})

	t.Run("the store and the base are required", func(t *testing.T) {
		f, _ := toyModel(t)
		_, err := f.LearnAdapter(context.Background(), toyExamples(), nil, nil, model.LearnOptions{})
		assert.ErrorContains(t, err, "Store and Base are required")
	})
}

func TestFineTuner_BenchAdapter(t *testing.T) {
	t.Run("the bench needs a tokenizer", func(t *testing.T) {
		f, _ := toyModel(t)
		_, err := f.BenchAdapter(context.Background(), model.DefaultBenchOptions())
		assert.ErrorContains(t, err, "no tokenizer")
	})
}

func TestFineTuner_CreateChoice(t *testing.T) {
	t.Run("choices need a tokenizer", func(t *testing.T) {
		f, _ := toyModel(t)
		_, err := f.CreateChoice(context.Background(), []string{"x"}, []string{"a", "b"}, false)
		assert.ErrorContains(t, err, "no tokenizer")
	})
}

func TestFineTuner_SetAdapter(t *testing.T) {
	t.Run("attaches an adapter file and removes it again", func(t *testing.T) {
		f, dir := toyModel(t)
		path, res := trainToy(t, f, dir)

		require.NoError(t, f.SetAdapter(path, 0))
		require.NoError(t, f.SetAdapter("", 0))
		_, base, err := f.EvaluateAdapter(context.Background(), "", toyExamples(), 0, false)
		require.NoError(t, err)
		assert.InDelta(t, res.EvalBefore.Loss, base.Loss, 1e-4)
	})

	t.Run("a scale other than 1 is refused", func(t *testing.T) {
		f, _ := toyModel(t)
		assert.ErrorIs(t, f.SetAdapter("", 0.5), model.ErrInvalid)
	})

	t.Run("a missing file is an error", func(t *testing.T) {
		f, dir := toyModel(t)
		assert.Error(t, f.SetAdapter(filepath.Join(dir, "missing.safetensors"), 1))
	})
}
