// Package adapter is the adapter resource of the command line: low-rank
// adapters of a GGUF language model, trained on modelrunner's training
// engine (the --platform device; cpu trains on the host). create adapter
// trains one, get adapter reads its metadata, evaluate adapter scores it
// against the base model, learn adapter is one gated online update and bench
// adapter measures the training throughput.
package adapter

import (
	"context"
	"fmt"
	"maps"
	"os"
	"os/signal"
	"slices"
	"strconv"
	"time"

	"github.com/spf13/cobra"
	"github.com/spf13/pflag"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/model"
)

// dataHelp is how the examples of a JSONL file look, for the help of the
// commands that read them.
const dataHelp = "Examples are JSON lines, one per line: text segments tokenized with the model's own tokenizer,\n\n" +
	`  {"segments":[{"text":"<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n","train":false},{"text":"hello!<|im_end|>","train":true}]}` + "\n\n" +
	`or pre-tokenized {"tokens":[...],"mask":[...]} (or "weights"). Segments with "train":false are read, not learned; ` +
	`"weight" up- or down-weights a learned segment.`

// Adapter is a trained adapter as create adapter prints it: the run in one
// row.
type Adapter model.Adapter

// Columns are the columns of the table.
func (a *Adapter) Columns() []string {
	return []string{"path", "steps", "first loss", "last loss", "eval before", "eval after", "interrupted"}
}

// Rows are the one row of the run.
func (a *Adapter) Rows() [][]string {
	r := a.Result
	return [][]string{{a.Path, strconv.Itoa(r.Steps), loss(r.FirstLoss), loss(r.LastLoss), evalLoss(r.EvalBefore), evalLoss(r.EvalAfter), strconv.FormatBool(r.Interrupted)}}
}

// Keys is the path of the adapter file.
func (a *Adapter) Keys() []string { return []string{a.Path} }

// Meta is an adapter file as get adapter prints it: a row per metadata key.
type Meta model.Adapter

// Columns are the columns of the table.
func (m *Meta) Columns() []string { return []string{"key", "value"} }

// Rows are the metadata, sorted by key.
func (m *Meta) Rows() [][]string {
	rows := make([][]string, 0, len(m.Meta))
	for _, k := range slices.Sorted(maps.Keys(m.Meta)) {
		rows = append(rows, []string{k, m.Meta[k]})
	}
	return rows
}

// Keys is the path of the adapter file.
func (m *Meta) Keys() []string { return []string{m.Path} }

// Evaluation is an evaluated adapter as evaluate adapter prints it: a row for
// the base model and one for the adapter; -o json adds every example.
type Evaluation model.Adapter

// Columns are the columns of the table.
func (e *Evaluation) Columns() []string {
	return []string{"model", "loss", "perplexity", "accuracy", "tokens"}
}

// Rows are the base model and the adapter.
func (e *Evaluation) Rows() [][]string {
	row := func(name string, r model.EvalResult) []string {
		return []string{name, loss(r.Loss), strconv.FormatFloat(r.Perplexity(), 'f', 2, 64), strconv.FormatFloat(r.Accuracy, 'f', 3, 64), strconv.FormatFloat(r.Tokens, 'f', 0, 64)}
	}
	return [][]string{row("base", e.Result.EvalBefore), row(e.Path, e.Result.EvalAfter)}
}

// Keys is the path of the adapter file.
func (e *Evaluation) Keys() []string { return []string{e.Path} }

// Report is a learning update as learn adapter prints it.
type Report model.LearnReport

// Columns are the columns of the table.
func (r *Report) Columns() []string {
	return []string{"accepted", "fresh", "steps", "fresh loss", "holdout loss", "checkpoint", "reason"}
}

// Rows are the one row of the update; a loss reads before -> after.
func (r *Report) Rows() [][]string {
	return [][]string{{strconv.FormatBool(r.Accepted), strconv.Itoa(r.Fresh), strconv.Itoa(r.Steps),
		loss(r.FreshBefore) + " -> " + loss(r.FreshAfter), loss(r.HoldoutBefore) + " -> " + loss(r.HoldoutAfter), r.Checkpoint, r.Reason}}
}

// Keys is the committed checkpoint, none when the update was rejected.
func (r *Report) Keys() []string {
	if r.Checkpoint == "" {
		return nil
	}
	return []string{r.Checkpoint}
}

// Bench is a benchmark as bench adapter prints it: the details and the
// result line.
type Bench model.BenchResult

// String is the report and the result line.
func (b *Bench) String() string {
	return fmt.Sprintf("%sRESULT: %.2f s/seq  %.0f tok/s over %d seqs (%d tokens)\n", b.Report, b.SecondsPerSeq, b.TokensPerSecond, b.Seqs, b.Tokens)
}

// loss is a loss with four decimals.
func loss(v float64) string { return strconv.FormatFloat(v, 'f', 4, 64) }

// evalLoss is the loss of an evaluation, "-" for one that did not run.
func evalLoss(r model.EvalResult) string {
	if r.Tokens == 0 {
		return "-"
	}
	return loss(r.Loss)
}

// loraFlags registers the shape of a new adapter and the cache of the frozen
// layers on f.
func loraFlags(f *pflag.FlagSet, l *model.LoRAOptions, fz *model.FrozenCacheOptions) {
	f.IntVar(&l.Rank, "rank", l.Rank, "LoRA rank of a new adapter")
	f.Float64Var(&l.Alpha, "alpha", l.Alpha, "LoRA alpha of a new adapter")
	f.StringSliceVar(&l.Targets, "targets", l.Targets, "adapted projections: name substrings, or all")
	f.IntVar(&l.MinLayer, "min-layer", l.MinLayer, "first adapted layer (higher = shorter backward; the frozen layers below are cached per example)")
	f.IntVar(&fz.DeviceMB, "frozen-cache-mb", fz.DeviceMB, "device memory for the per-example cache of the frozen layers (0: off)")
	f.IntVar(&fz.HostMB, "frozen-host-mb", fz.HostMB, "host tier of the frozen-layer cache: later epochs skip the frozen layers for every example (0: off)")
}

// examples reads the JSONL examples at path, none for an empty path.
func examples(path string) ([]model.TrainExample, error) {
	if path == "" {
		return nil, nil
	}
	return model.ReadTrainExamples(path)
}

// Resource is the commands of the adapter resource for the run c.
func Resource(c *cli.CLI) []cli.Command {
	return []cli.Command{create(), get(), evaluate(), learn(), bench()}
}

// create is create adapter: train an adapter on a JSONL dataset.
func create() cli.Command {
	m := model.Model{Kind: model.KIND_ADAPTER}
	t := model.DefaultTrainOptions()
	var data, eval string
	return cli.Command{
		Verb:  cli.Create,
		Kind:  "adapter",
		Short: "Train a LoRA adapter on a JSONL dataset and write it to --out",
		Long: "Trains a low-rank adapter for the GGUF language model --model on the examples of --data and writes it to --out; " +
			"with --eval the loss on those examples is measured before and after. Ctrl-C stops between examples and keeps what " +
			"was trained so far. Run a model with the adapter with --adapter.\n\n" + dataHelp,
		Example: cli.Self + " create adapter --model m.gguf --data train.jsonl --eval eval.jsonl --out adapter.safetensors",
		Flags: func(f *pflag.FlagSet) {
			cli.ModelFlags(f, &m)
			f.StringVar(&data, "data", "", "training JSONL")
			_ = cobra.MarkFlagRequired(f, "data")
			f.StringVar(&eval, "eval", "", "evaluation JSONL (loss before and after)")
			f.StringVar(&t.Out, "out", t.Out, "the adapter file to write")
			f.StringVar(&t.Resume, "resume", "", "continue from an existing adapter")
			f.BoolVar(&t.AutoResume, "auto-resume", false, "continue from --out and its .state.json when both exist and describe the same run")
			f.Float64Var(&t.LR, "lr", t.LR, "peak learning rate")
			f.StringVar((*string)(&t.Schedule), "schedule", string(t.Schedule), "learning rate after the warmup: cosine (decay to --min-lr-frac) or constant")
			f.Float64Var(&t.MinLRFrac, "min-lr-frac", t.MinLRFrac, "cosine: learning rate at the last step as a fraction of --lr")
			f.IntVar(&t.Warmup, "warmup", t.Warmup, "warmup steps")
			f.IntVar(&t.Epochs, "epochs", t.Epochs, "epochs")
			f.IntVar(&t.Batch, "batch", t.Batch, "examples per optimizer step")
			f.IntVar(&t.MaxLen, "max-len", t.MaxLen, "truncate sequences to this many tokens")
			f.Float64Var(&t.Clip, "clip", t.Clip, "gradient-norm clip")
			f.Float64Var(&t.WeightDecay, "wd", t.WeightDecay, "weight decay")
			f.BoolVar(&t.Checkpoint, "checkpoint", t.Checkpoint, "activation checkpointing")
			f.BoolVar(&t.BOS, "bos", t.BOS, "prepend BOS to text examples")
			f.Int64Var(&t.Seed, "seed", t.Seed, "seed")
			f.IntVar(&t.Pack, "pack", 0, "pack independent examples into sequences of up to this many tokens (models that support packing)")
			f.IntVar(&t.SaveEvery, "save-every", 0, "write the adapter and a resume state every N batches (0: only at the end)")
			loraFlags(f, &t.LoRA, &t.Frozen)
		},
		Run: func(ctx context.Context, c *cli.CLI, _ string) (any, error) {
			api, id, err := c.Load(ctx, &m)
			if err != nil {
				return nil, err
			}
			var tokens float64 // trained (answer) tokens, not sequence tokens
			start := time.Now()
			t.OnStep = func(i model.StepInfo) {
				tokens += i.Tokens
				fmt.Fprintf(c.Err, "step %d/%d  loss %.4f  |g| %.3f  lr %.2e  %.1f trained tok/s\n",
					i.Step+1, i.Steps, i.Loss, i.GradNorm, i.LR, tokens/time.Since(start).Seconds())
			}
			ctx, stop := signal.NotifyContext(ctx, os.Interrupt)
			defer stop()
			out, err := api.CreateAdapter(ctx, &model.Adapter{Model: id, Path: t.Out, Data: data, Eval: eval, Options: &t})
			if err != nil {
				return nil, err
			}
			return (*Adapter)(out), nil
		},
	}
}

// get is get adapter: the metadata of an adapter file.
func get() cli.Command {
	return cli.Command{
		Verb:    cli.Get,
		Kind:    "adapter",
		Key:     "path",
		Short:   "Show the metadata of an adapter file",
		Example: cli.Self + " get adapter adapter.safetensors",
		Run: func(ctx context.Context, c *cli.CLI, path string) (any, error) {
			api, err := c.API(ctx)
			if err != nil {
				return nil, err
			}
			out, err := api.GetAdapter(ctx, path)
			if err != nil {
				return nil, err
			}
			return (*Meta)(out), nil
		},
	}
}

// evaluate is evaluate adapter: score a dataset with the base model and the
// adapter.
func evaluate() cli.Command {
	m := model.Model{Kind: model.KIND_ADAPTER}
	o := model.DefaultTrainOptions()
	var data string
	return cli.Command{
		Verb:  cli.Evaluate,
		Kind:  "adapter",
		Key:   "path",
		Short: "Score a JSONL dataset with the base model and with an adapter",
		Long: "Scores the examples of --data with the base model --model and with the adapter PATH: the teacher-forced loss, " +
			"perplexity and token accuracy over the learned tokens. -o json adds the scores of every example.\n\n" + dataHelp,
		Example: cli.Self + " evaluate adapter adapter.safetensors --model m.gguf --data eval.jsonl",
		Flags: func(f *pflag.FlagSet) {
			cli.ModelFlags(f, &m)
			f.StringVar(&data, "data", "", "evaluation JSONL")
			_ = cobra.MarkFlagRequired(f, "data")
			f.IntVar(&o.MaxLen, "max-len", o.MaxLen, "truncate sequences to this many tokens")
			f.BoolVar(&o.BOS, "bos", false, "prepend BOS to text examples")
		},
		Run: func(ctx context.Context, c *cli.CLI, path string) (any, error) {
			api, id, err := c.Load(ctx, &m)
			if err != nil {
				return nil, err
			}
			out, err := api.EvaluateAdapter(ctx, &model.Adapter{Model: id, Path: path, Data: data, Options: &o})
			if err != nil {
				return nil, err
			}
			return (*Evaluation)(out), nil
		},
	}
}

// learn is learn adapter: one gated online update.
func learn() cli.Command {
	m := model.Model{Kind: model.KIND_ADAPTER}
	l := model.DefaultLearnOptions()
	var fresh, replay, holdout string
	return cli.Command{
		Verb:  cli.Learn,
		Kind:  "adapter",
		Short: "One gated online update: learn fresh examples, keep the result only if the gate passes",
		Long: "Learns the examples of --fresh mixed with those of --replay (learned before, replayed so the update does not " +
			"overwrite them). The update continues the active checkpoint of --store and is committed only when the fresh loss " +
			"drops and the loss on --holdout does not rise; a stopped run stores nothing. --base names the model the " +
			"checkpoints belong to (default: the id of --model).\n\n" + dataHelp,
		Example: cli.Self + " learn adapter --model m.gguf --fresh new.jsonl --replay old.jsonl --holdout holdout.jsonl --store ckpt",
		Flags: func(f *pflag.FlagSet) {
			cli.ModelFlags(f, &m)
			f.StringVar(&fresh, "fresh", "", "JSONL of the fresh examples to learn")
			_ = cobra.MarkFlagRequired(f, "fresh")
			f.StringVar(&replay, "replay", "", "JSONL of the examples learned before, replayed")
			f.StringVar(&holdout, "holdout", "", "JSONL the update must not get worse on")
			f.StringVar(&l.Store, "store", "", "checkpoint store directory")
			_ = cobra.MarkFlagRequired(f, "store")
			f.StringVar(&l.Base, "base", "", "id of the model the adapter belongs to (default: the id of --model)")
			f.StringVar(&l.Note, "note", "", "note stored with the checkpoint")
			f.StringVar(&l.Source, "source", l.Source, "checkpoint source")
			f.IntVar(&l.MaxFresh, "max-fresh", l.MaxFresh, "most fresh examples learned in one run")
			f.IntVar(&l.MaxReplay, "max-replay", l.MaxReplay, "most replayed examples")
			f.IntVar(&l.Steps, "steps", l.Steps, "optimizer steps")
			f.DurationVar(&l.Budget, "budget", 0, "stop taking steps after this long (the gate evaluation comes on top)")
			f.Float64Var(&l.ReplayRatio, "replay-ratio", l.ReplayRatio, "replayed examples mixed in per fresh example")
			f.Float64Var(&l.LR, "lr", l.LR, "learning rate")
			f.IntVar(&l.MaxLen, "max-len", l.MaxLen, "examples longer than this many tokens are skipped")
			f.Float64Var(&l.MaxRegress, "max-regress", l.MaxRegress, "largest holdout loss increase tolerated (nats/token)")
			f.Float64Var(&l.MinGain, "min-gain", l.MinGain, "smallest fresh loss drop worth keeping (nats/token)")
			f.BoolVar(&l.BOS, "bos", false, "prepend BOS to text examples")
			f.Int64Var(&l.Seed, "seed", l.Seed, "seed")
			loraFlags(f, &l.LoRA, &l.Frozen)
		},
		Run: func(ctx context.Context, c *cli.CLI, _ string) (any, error) {
			sets := make([][]model.TrainExample, 3)
			for i, path := range []string{fresh, replay, holdout} {
				exs, err := examples(path)
				if err != nil {
					return nil, err
				}
				sets[i] = exs
			}
			api, id, err := c.Load(ctx, &m)
			if err != nil {
				return nil, err
			}
			if l.Base == "" {
				l.Base = id
			}
			l.Log = func(format string, a ...any) {
				fmt.Fprintf(c.Err, time.Now().Format("15:04:05 ")+format+"\n", a...)
			}
			ctx, stop := signal.NotifyContext(ctx, os.Interrupt)
			defer stop()
			rep, err := api.LearnAdapter(ctx, id, sets[0], sets[1], sets[2], l)
			if err != nil {
				return nil, err
			}
			return (*Report)(&rep), nil
		},
	}
}

// bench is bench adapter: the training throughput.
func bench() cli.Command {
	m := model.Model{Kind: model.KIND_ADAPTER}
	b := model.DefaultBenchOptions()
	return cli.Command{
		Verb:    cli.Bench,
		Kind:    "adapter",
		Short:   "Measure the LoRA training throughput (seconds per sequence, tokens per second)",
		Example: cli.Self + " bench adapter --model m.gguf --tokens 3000 --seqs 3",
		Flags: func(f *pflag.FlagSet) {
			cli.ModelFlags(f, &m)
			f.StringVar(&b.Text, "text", "", "text file the sequences are cut from (default: a built-in paragraph)")
			f.IntVar(&b.Tokens, "tokens", b.Tokens, "tokens per sequence")
			f.IntVar(&b.Seqs, "seqs", b.Seqs, "measured sequences")
			f.IntVar(&b.Warm, "warm", b.Warm, "warm-up sequences (not measured)")
			f.IntVar(&b.Batch, "batch", b.Batch, "sequences per optimizer step")
			f.IntVar(&b.ExampleLen, "example-len", b.ExampleLen, "tokens per packed example (models that support packing)")
			f.IntVar(&b.MaxSteps, "steps", 0, "stop after this many optimizer steps (0: all sequences)")
			f.BoolVar(&b.Checkpoint, "checkpoint", b.Checkpoint, "activation checkpointing")
			f.BoolVar(&b.Profile, "prof", false, "per-op-kind time table of one extra sequence (device synced after every node)")
			loraFlags(f, &b.LoRA, &b.Frozen)
		},
		Run: func(ctx context.Context, c *cli.CLI, _ string) (any, error) {
			api, id, err := c.Load(ctx, &m)
			if err != nil {
				return nil, err
			}
			res, err := api.BenchAdapter(ctx, id, b)
			if err != nil {
				return nil, err
			}
			return (*Bench)(&res), nil
		},
	}
}
