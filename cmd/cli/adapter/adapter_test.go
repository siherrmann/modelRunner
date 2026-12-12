package adapter

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/spf13/pflag"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/cmd/cli/clitest"
	"github.com/siherrmann/modelrunner/mocks"
	"github.com/siherrmann/modelrunner/model"
)

// withModel is a mock API on which the GGUF at path loads for training as "m".
func withModel(t *testing.T, path string) *mocks.MockAPI {
	t.Helper()
	api := clitest.NewAPI(t)
	api.EXPECT().CreateModel(mock.Anything, &model.Model{Kind: model.KIND_ADAPTER, Path: path}).Return(&model.Model{ID: "m"}, nil)
	return api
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

func TestAdapter_Columns(t *testing.T) {
	t.Run("the run and its losses", func(t *testing.T) {
		assert.Equal(t, []string{"path", "steps", "first loss", "last loss", "eval before", "eval after", "interrupted"}, (&Adapter{}).Columns())
	})
}

func TestAdapter_Rows(t *testing.T) {
	t.Run("one row, an evaluation that did not run is a dash", func(t *testing.T) {
		a := &Adapter{Path: "a.st", Result: model.TrainResult{Steps: 3, FirstLoss: 2, LastLoss: 1, EvalAfter: model.EvalResult{Loss: 0.5, Tokens: 4}}}
		assert.Equal(t, [][]string{{"a.st", "3", "2.0000", "1.0000", "-", "0.5000", "false"}}, a.Rows())
	})
}

func TestAdapter_Keys(t *testing.T) {
	t.Run("the path of the file", func(t *testing.T) {
		assert.Equal(t, []string{"a.st"}, (&Adapter{Path: "a.st"}).Keys())
	})
}

func TestMeta_Columns(t *testing.T) {
	t.Run("key and value", func(t *testing.T) {
		assert.Equal(t, []string{"key", "value"}, (&Meta{}).Columns())
	})
}

func TestMeta_Rows(t *testing.T) {
	t.Run("the metadata sorted by key", func(t *testing.T) {
		m := &Meta{Meta: map[string]string{"rank": "8", "base": "toy"}}
		assert.Equal(t, [][]string{{"base", "toy"}, {"rank", "8"}}, m.Rows())
	})
}

func TestMeta_Keys(t *testing.T) {
	t.Run("the path of the file", func(t *testing.T) {
		assert.Equal(t, []string{"a.st"}, (&Meta{Path: "a.st"}).Keys())
	})
}

func TestEvaluation_Columns(t *testing.T) {
	t.Run("the scores of a model", func(t *testing.T) {
		assert.Equal(t, []string{"model", "loss", "perplexity", "accuracy", "tokens"}, (&Evaluation{}).Columns())
	})
}

func TestEvaluation_Rows(t *testing.T) {
	t.Run("the base model, then the adapter", func(t *testing.T) {
		e := &Evaluation{Path: "a.st", Result: model.TrainResult{
			EvalBefore: model.EvalResult{Loss: 0, Accuracy: 0.5, Tokens: 10},
			EvalAfter:  model.EvalResult{Loss: 0, Accuracy: 0.75, Tokens: 10},
		}}
		assert.Equal(t, [][]string{{"base", "0.0000", "1.00", "0.500", "10"}, {"a.st", "0.0000", "1.00", "0.750", "10"}}, e.Rows())
	})
}

func TestEvaluation_Keys(t *testing.T) {
	t.Run("the path of the adapter", func(t *testing.T) {
		assert.Equal(t, []string{"a.st"}, (&Evaluation{Path: "a.st"}).Keys())
	})
}

func TestReport_Columns(t *testing.T) {
	t.Run("the gate and its losses", func(t *testing.T) {
		assert.Equal(t, []string{"accepted", "fresh", "steps", "fresh loss", "holdout loss", "checkpoint", "reason"}, (&Report{}).Columns())
	})
}

func TestReport_Rows(t *testing.T) {
	t.Run("a loss reads before and after", func(t *testing.T) {
		r := &Report{Accepted: true, Fresh: 2, Steps: 8, FreshBefore: 2, FreshAfter: 1, Checkpoint: "c1"}
		assert.Equal(t, [][]string{{"true", "2", "8", "2.0000 -> 1.0000", "0.0000 -> 0.0000", "c1", ""}}, r.Rows())
	})
}

func TestReport_Keys(t *testing.T) {
	t.Run("the committed checkpoint", func(t *testing.T) {
		assert.Equal(t, []string{"c1"}, (&Report{Checkpoint: "c1"}).Keys())
	})

	t.Run("a rejected update has none", func(t *testing.T) {
		assert.Nil(t, (&Report{}).Keys())
	})
}

func TestBench_String(t *testing.T) {
	t.Run("the report and the result line", func(t *testing.T) {
		b := &Bench{Report: "seq 0: 1.00 s\n", SecondsPerSeq: 1.5, TokensPerSecond: 200, Seqs: 2, Tokens: 600}
		assert.Equal(t, "seq 0: 1.00 s\nRESULT: 1.50 s/seq  200 tok/s over 2 seqs (600 tokens)\n", b.String())
	})
}

func Test_loss(t *testing.T) {
	t.Run("four decimals", func(t *testing.T) {
		assert.Equal(t, "1.2346", loss(1.23456))
	})
}

func Test_evalLoss(t *testing.T) {
	t.Run("the loss of an evaluation that ran", func(t *testing.T) {
		assert.Equal(t, "0.5000", evalLoss(model.EvalResult{Loss: 0.5, Tokens: 1}))
	})

	t.Run("a dash for one that did not", func(t *testing.T) {
		assert.Equal(t, "-", evalLoss(model.EvalResult{}))
	})
}

func Test_loraFlags(t *testing.T) {
	t.Run("binds the shape and the frozen cache", func(t *testing.T) {
		var l model.LoRAOptions
		var fz model.FrozenCacheOptions
		f := pflag.NewFlagSet("t", pflag.ContinueOnError)
		loraFlags(f, &l, &fz)
		require.NoError(t, f.Parse([]string{"--rank", "4", "--alpha", "8", "--targets", "attn_q,ffn_down", "--min-layer", "2", "--frozen-cache-mb", "1", "--frozen-host-mb", "2"}))
		assert.Equal(t, model.LoRAOptions{Rank: 4, Alpha: 8, Targets: []string{"attn_q", "ffn_down"}, MinLayer: 2}, l)
		assert.Equal(t, model.FrozenCacheOptions{DeviceMB: 1, HostMB: 2}, fz)
	})
}

func Test_examples(t *testing.T) {
	t.Run("reads the lines of a file", func(t *testing.T) {
		exs, err := examples(writeExamples(t, 2))
		require.NoError(t, err)
		assert.Len(t, exs, 2)
	})

	t.Run("no path is no examples", func(t *testing.T) {
		exs, err := examples("")
		require.NoError(t, err)
		assert.Nil(t, exs)
	})

	t.Run("a missing file is an error", func(t *testing.T) {
		_, err := examples(filepath.Join(t.TempDir(), "nope.jsonl"))
		assert.ErrorIs(t, err, os.ErrNotExist)
	})
}

func TestResource(t *testing.T) {
	t.Run("create, get, evaluate, learn and bench", func(t *testing.T) {
		var verbs []cli.Verb
		for _, cmd := range Resource(cli.New(nil, nil, nil)) {
			assert.Equal(t, "adapter", cmd.Kind)
			verbs = append(verbs, cmd.Verb)
		}
		assert.Equal(t, []cli.Verb{cli.Create, cli.Get, cli.Evaluate, cli.Learn, cli.Bench}, verbs)
	})
}

func Test_create(t *testing.T) {
	trained := func(_ context.Context, a *model.Adapter) (*model.Adapter, error) {
		a.Options.OnStep(model.StepInfo{Step: 0, Steps: 1, Loss: 2, Tokens: 3})
		out := *a
		out.Result = model.TrainResult{Steps: 1, FirstLoss: 2, LastLoss: 2, Adapter: a.Path}
		return &out, nil
	}

	t.Run("trains with the flags and prints the run", func(t *testing.T) {
		api := withModel(t, "m.gguf")
		api.EXPECT().CreateAdapter(mock.Anything, mock.MatchedBy(func(a *model.Adapter) bool {
			return a.Model == "m" && a.Path == "out.st" && a.Data == "train.jsonl" && a.Eval == "eval.jsonl" &&
				a.Options.Epochs == 3 && a.Options.LoRA.Rank == 4 && a.Options.Schedule == model.LR_SCHEDULE_CONSTANT
		})).RunAndReturn(trained)

		out, errOut, err := clitest.Run(t, api, Resource, "", "create", "adapter", "--model", "m.gguf", "--data", "train.jsonl",
			"--eval", "eval.jsonl", "--out", "out.st", "--epochs", "3", "--rank", "4", "--schedule", "constant")
		require.NoError(t, err)
		assert.Equal(t, "PATH    STEPS  FIRST LOSS  LAST LOSS  EVAL BEFORE  EVAL AFTER  INTERRUPTED\nout.st  1      2.0000      2.0000     -            -           false\n", out)
		assert.Contains(t, errOut, "step 1/1  loss 2.0000")
	})

	t.Run("the default file and -o json", func(t *testing.T) {
		api := withModel(t, "m.gguf")
		api.EXPECT().CreateAdapter(mock.Anything, mock.MatchedBy(func(a *model.Adapter) bool { return a.Path == "adapter.safetensors" })).RunAndReturn(trained)
		out, _, err := clitest.Run(t, api, Resource, "", "create", "adapter", "-m", "m.gguf", "--data", "train.jsonl", "-o", "json")
		require.NoError(t, err)
		assert.Contains(t, out, `"path": "adapter.safetensors"`)
		assert.Contains(t, out, `"steps": 1`)
	})

	t.Run("-o id prints the path", func(t *testing.T) {
		api := withModel(t, "m.gguf")
		api.EXPECT().CreateAdapter(mock.Anything, mock.Anything).RunAndReturn(trained)
		out, _, err := clitest.Run(t, api, Resource, "", "create", "adapter", "-m", "m.gguf", "--data", "train.jsonl", "--out", "a.st", "-o", "id")
		require.NoError(t, err)
		assert.Equal(t, "a.st\n", out)
	})

	t.Run("without --data the command is refused", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "create", "adapter", "--model", "m.gguf")
		assert.ErrorContains(t, err, "data")
	})

	t.Run("the error of the API is returned", func(t *testing.T) {
		api := withModel(t, "m.gguf")
		boom := errors.New("boom")
		api.EXPECT().CreateAdapter(mock.Anything, mock.Anything).Return(nil, boom)
		_, errOut, err := clitest.Run(t, api, Resource, "", "create", "adapter", "-m", "m.gguf", "--data", "train.jsonl")
		assert.ErrorIs(t, err, boom)
		assert.Contains(t, errOut, "boom")
	})

	t.Run("a model that does not load is an error", func(t *testing.T) {
		api := clitest.NewAPI(t)
		boom := errors.New("no checkpoint")
		api.EXPECT().CreateModel(mock.Anything, mock.Anything).Return(nil, boom)
		_, _, err := clitest.Run(t, api, Resource, "", "create", "adapter", "-m", "nope.gguf", "--data", "train.jsonl")
		assert.ErrorIs(t, err, boom)
	})
}

func Test_get(t *testing.T) {
	meta := &model.Adapter{Path: "a.st", Meta: map[string]string{"rank": "8", "base": "toy"}}

	t.Run("prints the metadata", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().GetAdapter(mock.Anything, "a.st").Return(meta, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "get", "adapter", "a.st")
		require.NoError(t, err)
		assert.Equal(t, "KEY   VALUE\nbase  toy\nrank  8\n", out)
	})

	t.Run("-o json and -o id", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().GetAdapter(mock.Anything, "a.st").Return(meta, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "get", "adapter", "a.st", "-o", "json")
		require.NoError(t, err)
		assert.Contains(t, out, `"rank": "8"`)

		api = clitest.NewAPI(t)
		api.EXPECT().GetAdapter(mock.Anything, "a.st").Return(meta, nil)
		out, _, err = clitest.Run(t, api, Resource, "", "get", "adapter", "a.st", "-o", "id")
		require.NoError(t, err)
		assert.Equal(t, "a.st\n", out)
	})

	t.Run("without a path the command is refused", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "get", "adapter")
		assert.Error(t, err)
	})

	t.Run("a missing file is not found", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().GetAdapter(mock.Anything, "nope").Return(nil, model.ErrNotFound)
		_, _, err := clitest.Run(t, api, Resource, "", "get", "adapter", "nope")
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
}

func Test_evaluate(t *testing.T) {
	evaluated := &model.Adapter{Model: "m", Path: "a.st", Data: "eval.jsonl", Result: model.TrainResult{
		EvalBefore: model.EvalResult{Loss: 0, Accuracy: 0.5, Tokens: 4},
		EvalAfter:  model.EvalResult{Loss: 0, Accuracy: 1, Tokens: 4},
	}, Scores: []model.AdapterScore{{Base: model.ExampleScore{Loss: 1, Tokens: 4}}}}

	t.Run("prints the base model and the adapter", func(t *testing.T) {
		api := withModel(t, "m.gguf")
		api.EXPECT().EvaluateAdapter(mock.Anything, mock.MatchedBy(func(a *model.Adapter) bool {
			return a.Model == "m" && a.Path == "a.st" && a.Data == "eval.jsonl" && a.Options.MaxLen == 64 && a.Options.BOS
		})).Return(evaluated, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "evaluate", "adapter", "a.st", "-m", "m.gguf", "--data", "eval.jsonl", "--max-len", "64", "--bos")
		require.NoError(t, err)
		assert.Equal(t, "MODEL  LOSS    PERPLEXITY  ACCURACY  TOKENS\nbase   0.0000  1.00        0.500     4\na.st   0.0000  1.00        1.000     4\n", out)
	})

	t.Run("-o json has every example, -o id the path", func(t *testing.T) {
		api := withModel(t, "m.gguf")
		api.EXPECT().EvaluateAdapter(mock.Anything, mock.Anything).Return(evaluated, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "evaluate", "adapter", "a.st", "-m", "m.gguf", "--data", "eval.jsonl", "-o", "json")
		require.NoError(t, err)
		assert.Contains(t, out, `"scores"`)

		api = withModel(t, "m.gguf")
		api.EXPECT().EvaluateAdapter(mock.Anything, mock.Anything).Return(evaluated, nil)
		out, _, err = clitest.Run(t, api, Resource, "", "evaluate", "adapter", "a.st", "-m", "m.gguf", "--data", "eval.jsonl", "-o", "id")
		require.NoError(t, err)
		assert.Equal(t, "a.st\n", out)
	})

	t.Run("without --data the command is refused", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "evaluate", "adapter", "a.st", "-m", "m.gguf")
		assert.ErrorContains(t, err, "data")
	})

	t.Run("the error of the API is returned", func(t *testing.T) {
		api := withModel(t, "m.gguf")
		boom := errors.New("boom")
		api.EXPECT().EvaluateAdapter(mock.Anything, mock.Anything).Return(nil, boom)
		_, _, err := clitest.Run(t, api, Resource, "", "evaluate", "adapter", "a.st", "-m", "m.gguf", "--data", "eval.jsonl")
		assert.ErrorIs(t, err, boom)
	})
}

func Test_learn(t *testing.T) {
	report := model.LearnReport{Accepted: true, Fresh: 2, Steps: 8, FreshBefore: 2, FreshAfter: 1, Checkpoint: "c1", Reason: "gain 1.0000"}

	t.Run("learns the fresh examples with replay and holdout", func(t *testing.T) {
		fresh, replay, holdout := writeExamples(t, 2), writeExamples(t, 3), writeExamples(t, 1)
		api := withModel(t, "m.gguf")
		api.EXPECT().LearnAdapter(mock.Anything, "m", mock.Anything, mock.Anything, mock.Anything, mock.Anything).
			RunAndReturn(func(_ context.Context, _ string, f, r, h []model.TrainExample, o model.LearnOptions) (model.LearnReport, error) {
				assert.Len(t, f, 2)
				assert.Len(t, r, 3)
				assert.Len(t, h, 1)
				assert.Equal(t, "ckpt", o.Store)
				assert.Equal(t, "m", o.Base, "the base defaults to the id of the model")
				assert.Equal(t, 4, o.Steps)
				o.Log("step %d", 1)
				return report, nil
			})
		out, errOut, err := clitest.Run(t, api, Resource, "", "learn", "adapter", "-m", "m.gguf", "--fresh", fresh, "--replay", replay,
			"--holdout", holdout, "--store", "ckpt", "--steps", "4")
		require.NoError(t, err)
		assert.Equal(t, "ACCEPTED  FRESH  STEPS  FRESH LOSS        HOLDOUT LOSS      CHECKPOINT  REASON\n"+
			"true      2      8      2.0000 -> 1.0000  0.0000 -> 0.0000  c1          gain 1.0000\n", out)
		assert.Contains(t, errOut, "step 1")
	})

	t.Run("a given base is kept, -o json and -o id", func(t *testing.T) {
		fresh := writeExamples(t, 1)
		api := withModel(t, "m.gguf")
		api.EXPECT().LearnAdapter(mock.Anything, "m", mock.Anything, []model.TrainExample(nil), []model.TrainExample(nil),
			mock.MatchedBy(func(o model.LearnOptions) bool { return o.Base == "gemma" })).Return(report, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "learn", "adapter", "-m", "m.gguf", "--fresh", fresh, "--store", "ckpt", "--base", "gemma", "-o", "json")
		require.NoError(t, err)
		assert.Contains(t, out, `"checkpoint": "c1"`)

		api = withModel(t, "m.gguf")
		api.EXPECT().LearnAdapter(mock.Anything, "m", mock.Anything, mock.Anything, mock.Anything, mock.Anything).Return(report, nil)
		out, _, err = clitest.Run(t, api, Resource, "", "learn", "adapter", "-m", "m.gguf", "--fresh", fresh, "--store", "ckpt", "-o", "id")
		require.NoError(t, err)
		assert.Equal(t, "c1\n", out)
	})

	t.Run("a missing file is refused before loading", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "learn", "adapter", "-m", "m.gguf", "--fresh", filepath.Join(t.TempDir(), "nope"), "--store", "ckpt")
		assert.ErrorIs(t, err, os.ErrNotExist)
	})

	t.Run("without --store the command is refused", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "learn", "adapter", "-m", "m.gguf", "--fresh", "f.jsonl")
		assert.ErrorContains(t, err, "store")
	})

	t.Run("the error of the API is returned", func(t *testing.T) {
		api := withModel(t, "m.gguf")
		boom := errors.New("boom")
		api.EXPECT().LearnAdapter(mock.Anything, "m", mock.Anything, mock.Anything, mock.Anything, mock.Anything).Return(model.LearnReport{}, boom)
		_, _, err := clitest.Run(t, api, Resource, "", "learn", "adapter", "-m", "m.gguf", "--fresh", writeExamples(t, 1), "--store", "ckpt")
		assert.ErrorIs(t, err, boom)
	})
}

func Test_bench(t *testing.T) {
	res := model.BenchResult{Report: "seq 0: 1.00 s\n", SecondsPerSeq: 1, TokensPerSecond: 512, Seqs: 1, Tokens: 512}

	t.Run("prints the report and the result line", func(t *testing.T) {
		api := withModel(t, "m.gguf")
		api.EXPECT().BenchAdapter(mock.Anything, "m", mock.MatchedBy(func(o model.BenchOptions) bool { return o.Tokens == 512 && o.Seqs == 1 })).Return(res, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "bench", "adapter", "-m", "m.gguf", "--tokens", "512", "--seqs", "1")
		require.NoError(t, err)
		assert.Equal(t, "seq 0: 1.00 s\nRESULT: 1.00 s/seq  512 tok/s over 1 seqs (512 tokens)\n", out)
	})

	t.Run("-o json prints the measurement", func(t *testing.T) {
		api := withModel(t, "m.gguf")
		api.EXPECT().BenchAdapter(mock.Anything, "m", mock.Anything).Return(res, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "bench", "adapter", "-m", "m.gguf", "-o", "json")
		require.NoError(t, err)
		assert.Contains(t, out, `"tokensPerSecond": 512`)
	})

	t.Run("-o id is refused: a measurement has no keys", func(t *testing.T) {
		api := withModel(t, "m.gguf")
		api.EXPECT().BenchAdapter(mock.Anything, "m", mock.Anything).Return(res, nil)
		_, _, err := clitest.Run(t, api, Resource, "", "bench", "adapter", "-m", "m.gguf", "-o", "id")
		assert.ErrorIs(t, err, cli.ErrOutput)
	})

	t.Run("the error of the API is returned", func(t *testing.T) {
		api := withModel(t, "m.gguf")
		boom := errors.New("boom")
		api.EXPECT().BenchAdapter(mock.Anything, "m", mock.Anything).Return(model.BenchResult{}, boom)
		_, _, err := clitest.Run(t, api, Resource, "", "bench", "adapter", "-m", "m.gguf")
		assert.ErrorIs(t, err, boom)
	})
}
