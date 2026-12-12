package finetune

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/siherrmann/modelrunner/core/training/arch"
	"github.com/siherrmann/modelrunner/core/training/autograd"
	"github.com/siherrmann/modelrunner/core/training/data"
	"github.com/siherrmann/modelrunner/core/training/fit"
	"github.com/siherrmann/modelrunner/core/training/optim"
	"github.com/siherrmann/modelrunner/core/training/tensor"
	"github.com/siherrmann/modelrunner/model"
)

const benchCorpus = "The quick brown fox jumps over the lazy dog. Retrieval memory holds blocks of text; an adapter learns to read them. "

// BenchAdapter measures training throughput: sequences of o.Tokens tokens cut from o.Text (packed from o.ExampleLen-token examples when the model
// supports packing), LoRA forward+backward per sequence and an optimizer step every o.Batch sequences, o.Warm sequences of warm-up. The
// report also carries the device counters, the frozen-cache statistics and, with o.Profile, a per-op-kind time table of one extra sequence
// (the device is synced after every node, so use the first numbers for throughput and the table for attribution).
// The adapter SetAdapter chose is attached again afterwards.
func (f *FineTuner) BenchAdapter(ctx context.Context, o model.BenchOptions) (res model.BenchResult, err error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.tok == nil {
		return res, errors.New("finetune: the model has no tokenizer")
	}
	corpus := benchCorpus
	if o.Text != "" {
		b, err := os.ReadFile(o.Text)
		if err != nil {
			return res, err
		}
		corpus = string(b)
	}
	ids, err := f.tok.Encode(corpus, false, true)
	if err != nil {
		return res, err
	}
	seqs, packed, err := f.benchSequences(ids, o)
	if err != nil {
		return res, err
	}
	defer func() { err = errors.Join(err, f.restore()) }()
	ad, err := f.newAdapter(o.LoRA)
	if err != nil {
		return res, err
	}
	if o.LoRA.MinLayer > 0 {
		f.enableFrozenCache(o.Frozen)
	}
	tr := fit.New(f.model, ad.Params(), fit.Config{Checkpoint: o.Checkpoint, ClipNorm: 1, BatchExamples: o.Batch, Epochs: 1, MaxLen: o.Tokens, Seed: 1,
		Schedule: optim.Constant(2e-4)})
	var rep strings.Builder
	fmt.Fprintf(&rep, "bench: %s, %d layers, adapter on %d projections (min-layer %d), %d tokens/seq (%d examples packed), batch %d\n",
		f.spec.Name, f.spec.Layers, len(ad.Pairs), o.LoRA.MinLayer, len(seqs[0].Tokens), packed, o.Batch)

	step := 0
	run := func(i int) (float64, error) {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		t0 := time.Now()
		if err := tr.Accumulate(seqs[i]); err != nil {
			return 0, err
		}
		if (i+1)%o.Batch == 0 {
			info, _, err := tr.Apply()
			if err != nil {
				return 0, err
			}
			fmt.Fprintf(&rep, "step %d: loss %.6f  |g| %.6f\n", step, info.Loss, info.GradNorm)
			step++
		}
		if f.dev != nil {
			_ = f.dev.Sync()
		}
		return time.Since(t0).Seconds(), nil
	}
	i := 0
	for ; i < o.Warm; i++ {
		dt, err := run(i)
		if err != nil {
			return res, err
		}
		fmt.Fprintf(&rep, "warm %d: %.2f s\n", i, dt)
	}
	if f.dev != nil {
		f.dev.ResetProfile()
	}
	var total float64
	for k := 0; k < o.Seqs; k++ {
		dt, err := run(i)
		if err != nil {
			return res, err
		}
		total += dt
		res.Seqs++
		res.Tokens += len(seqs[i].Tokens)
		fmt.Fprintf(&rep, "seq %d: %.2f s  (%d tokens, %.0f tok/s)\n", k, dt, len(seqs[i].Tokens), float64(len(seqs[i].Tokens))/dt)
		i++
		if o.MaxSteps > 0 && step >= o.MaxSteps {
			break
		}
	}
	res.SecondsPerSeq = total / float64(res.Seqs)
	res.TokensPerSecond = float64(res.Tokens) / total
	f.benchCounters(&rep)
	if o.Profile && i < len(seqs) {
		if err := f.benchProfile(&rep, seqs[i], o.Checkpoint); err != nil {
			return res, err
		}
	}
	res.Report = rep.String()
	return res, nil
}

// benchSequences cuts the measured sequences (and reports how many examples were packed into them).
func (f *FineTuner) benchSequences(ids []int32, o model.BenchOptions) ([]data.Example, int, error) {
	need := (o.Seqs + o.Warm + 1) * o.Tokens
	for len(ids) < need {
		ids = append(ids, ids...)
	}
	learnTail := func(toks []int32, from int) data.Example {
		e := data.Example{Tokens: append([]int32(nil), toks...), Weights: make([]float32, len(toks))}
		for j := from; j < len(toks); j++ {
			e.Weights[j] = 1
		}
		return e
	}
	var seqs []data.Example
	packed := 0
	if f.spec.Packing {
		var exs []data.Example
		for off := 0; off+o.ExampleLen <= len(ids) && len(exs) < need/o.ExampleLen+8; off += o.ExampleLen {
			exs = append(exs, learnTail(ids[off:off+o.ExampleLen], o.ExampleLen*3/4)) // the last quarter is the "answer"
		}
		packed = len(exs)
		seqs = data.Pack(exs, o.Tokens)
	} else {
		for off := 0; off+o.Tokens <= len(ids); off += o.Tokens { // one long example per sequence
			seqs = append(seqs, learnTail(ids[off:off+o.Tokens], o.Tokens/4))
		}
	}
	if len(seqs) < o.Seqs+o.Warm+1 {
		return nil, 0, fmt.Errorf("finetune: only %d sequences built, need %d", len(seqs), o.Seqs+o.Warm+1)
	}
	return seqs, packed, nil
}

// benchCounters appends the device and frozen-cache counters.
func (f *FineTuner) benchCounters(rep *strings.Builder) {
	if f.dev != nil {
		p := f.dev.Profile()
		fmt.Fprintf(rep, "device: %d launches (%.1f s host enqueue), %d matmuls, %d uploads (%.1f MB), %d downloads (%.1f MB), %d syncs, expert-stack uploads %d (%.1f GB)\n",
			p.Launches, p.LaunchTime.Seconds(), p.MatMuls, p.Uploads, float64(p.UploadBytes)/1e6, p.Downloads, float64(p.DownloadBytes)/1e6, p.Syncs,
			f.dev.StackUploads(), float64(f.dev.StackBytes())/1e9)
		if us := f.dev.UploadStats(); us.Stacks > 0 {
			fmt.Fprintf(rep, "expert upload: %d stacks (%.1f GB) %d prefetched, compute waited %.2f s for stacks\n", us.Stacks, float64(us.Bytes)/1e9, us.Prefetch, us.WaitTime.Seconds())
		}
	}
	if f.model.Frozen != nil {
		h, m := f.model.Frozen.Stats()
		fmt.Fprintf(rep, "frozen cache: %d hits, %d misses, %.0f MB\n", h, m, float64(f.model.Frozen.Bytes())/1e6)
	}
}

// benchProfile runs one sequence with per-node timing (o.Profile).
func (f *FineTuner) benchProfile(rep *strings.Builder, seq data.Example, checkpoint bool) error {
	pr := &autograd.Prof{}
	if f.dev != nil {
		pr.Sync = func() { _ = f.dev.Sync() }
	}
	t0 := time.Now()
	run, err := f.model.Graph.Forward(arch.InputsOf(f.model, seq), []string{arch.OutLoss},
		autograd.Options{Checkpoint: checkpoint, Device: f.model.Device, Frozen: f.model.Frozen, Prof: pr})
	if err != nil {
		return err
	}
	defer run.Close()
	if err := run.Backward(map[string]*tensor.T{arch.OutLoss: tensor.FromData([]float32{1}, 1)}); err != nil {
		return err
	}
	fmt.Fprintf(rep, "\nprofiled sequence: %.2f s wall (device synced after every node)\n%s", time.Since(t0).Seconds(), pr.Report())
	return nil
}
