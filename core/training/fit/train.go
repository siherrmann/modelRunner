// Package train runs optimization: gradient accumulation with exact
// token-weighted averaging, clipping, schedules, evaluation, greedy generation
// for checks, and the online learner that turns feedback into gated adapter
// updates.
package fit

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand"

	"github.com/siherrmann/modelrunner/core/training/arch"
	"github.com/siherrmann/modelrunner/core/training/autograd"
	"github.com/siherrmann/modelrunner/core/training/data"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/optim"
	"github.com/siherrmann/modelrunner/core/training/tensor"
	"github.com/siherrmann/modelrunner/model"
)

// Config controls a training run.
type Config struct {
	Schedule      optim.Schedule // default: constant 1e-4
	WeightDecay   float64
	ClipNorm      float64 // global grad-norm clip, 0 = off
	BatchExamples int     // examples accumulated per optimizer step (default 1)
	Epochs        int     // default 1
	MaxLen        int     // truncate examples to this many tokens, 0 = no limit
	Checkpoint    bool    // block-level activation checkpointing
	Seed          int64
	// OnStep, if set, is called after every optimizer step.
	OnStep func(model.StepInfo)
	// SkipBatches resumes an interrupted run: the first SkipBatches batches (of the same seeded order) are not trained again, and the
	// learning-rate schedule continues from there. OnBatch is called after every batch with the number of batches done so far (a place to
	// write a checkpoint). Optimizer moments are not part of a checkpoint: a resumed run re-warms them.
	SkipBatches int
	OnBatch     func(done int)
}

// Trainer owns an optimizer over a chosen set of parameters of one model.
type Trainer struct {
	M      *arch.Model
	Params []*ops.Param
	Opt    ops.Optimizer
	Cfg    Config

	step              int
	accLoss, accToken float64
	accExamples       int
	lastLen           int // length of the previous example: pooled device buffers are sized for it
}

// New returns a trainer updating params (nil means every trainable parameter
// currently in the graph -- the adapter, once one is attached).
func New(m *arch.Model, params []*ops.Param, cfg Config) *Trainer {
	if params == nil {
		params = m.Graph.Trainable()
	}
	if cfg.Schedule == nil {
		cfg.Schedule = optim.Constant(1e-4)
	}
	if cfg.BatchExamples <= 0 {
		cfg.BatchExamples = 1
	}
	if cfg.Epochs <= 0 {
		cfg.Epochs = 1
	}
	var opt ops.Optimizer = optim.NewAdamW(cfg.WeightDecay)
	if f, ok := m.Device.(ops.OptimizerFactory); ok {
		opt = f.NewOptimizer(cfg.WeightDecay) // parameters, gradients and moments stay on the device
	}
	return &Trainer{M: m, Params: params, Opt: opt, Cfg: cfg}
}

// Steps is the number of optimizer steps taken so far.
func (t *Trainer) Steps() int { return t.step }

// StepsFor is the optimizer-step count Fit will take for n examples, for
// building a schedule.
func (t *Trainer) StepsFor(n int) int {
	per := (n + t.Cfg.BatchExamples - 1) / t.Cfg.BatchExamples
	return per * t.Cfg.Epochs
}

// Accumulate runs forward and backward for one example and adds its gradient to
// the accumulators. Gradients are token-weighted sums; Apply divides by the
// total weight so the update equals the gradient of the mean loss over every
// accumulated token, however the examples were split.
func (t *Trainer) Accumulate(ex data.Example) error {
	if t.Cfg.MaxLen > 0 {
		ex = ex.Truncate(t.Cfg.MaxLen, true)
	}
	if err := ex.Validate(t.M.Spec.Vocab); err != nil {
		return err
	}
	if ex.TrainedTokens() == 0 {
		return nil // nothing to learn from this sequence
	}
	if ex.Len() != t.lastLen {
		trimDevice(t.M) // buffers sized for the last length are dead weight for this one
		t.lastLen = ex.Len()
	}
	inputs := arch.InputsOf(t.M, ex)
	run, err := t.M.Graph.Forward(inputs, []string{arch.OutLoss}, autograd.Options{Checkpoint: t.Cfg.Checkpoint, Device: t.M.Device, Frozen: t.M.Frozen})
	if err != nil {
		return err
	}
	defer run.Close()
	loss := float64(run.Value(arch.OutLoss).Host()[0])
	if math.IsNaN(loss) || math.IsInf(loss, 0) {
		return fmt.Errorf("train: loss is %v (example of %d tokens)", loss, ex.Len())
	}
	if err := run.Backward(map[string]*tensor.T{arch.OutLoss: tensor.FromData([]float32{1}, 1)}); err != nil {
		return err
	}
	t.accLoss += loss
	t.accToken += t.M.Head.LastWeight
	t.accExamples++
	return nil
}

// Discard drops accumulated gradients without updating.
func (t *Trainer) Discard() {
	for _, p := range t.Params {
		p.ZeroGrad()
	}
	t.accLoss, t.accToken, t.accExamples = 0, 0, 0
}

// Apply turns the accumulated gradients into one optimizer step. It is a no-op
// when nothing was accumulated, and refuses (and clears) a non-finite gradient
// rather than poisoning the weights.
func (t *Trainer) Apply() (model.StepInfo, bool, error) {
	if t.accToken == 0 {
		t.Discard()
		return model.StepInfo{}, false, nil
	}

	norm := t.Opt.ScaleClip(t.Params, float32(1/t.accToken), t.Cfg.ClipNorm)
	if math.IsNaN(norm) || math.IsInf(norm, 0) {
		t.Discard()
		return model.StepInfo{}, false, errors.New("train: gradient norm is not finite, update skipped")
	}
	lr := t.Cfg.Schedule(t.step)
	t.Opt.Step(t.Params, lr)
	info := model.StepInfo{Step: t.step, LR: lr, Loss: t.accLoss / t.accToken, GradNorm: norm, Tokens: t.accToken}
	t.step++
	t.Discard()
	if t.Cfg.OnStep != nil {
		t.Cfg.OnStep(info)
	}
	return info, true, nil
}

// Fit trains for Cfg.Epochs over ds, cancellable between examples. On
// cancellation the partial window is discarded so the weights never hold a
// half-accumulated update.
func (t *Trainer) Fit(ctx context.Context, ds []data.Example) (model.TrainResult, error) {
	rng := rand.New(rand.NewSource(t.Cfg.Seed)) // #nosec G404 -- seeded so that a run can be repeated, not security
	var res model.TrainResult
	first := true
	done := 0
	if t.Cfg.SkipBatches > 0 {
		t.step = t.Cfg.SkipBatches
	}
	for ep := 0; ep < t.Cfg.Epochs; ep++ {
		order := data.Shuffled(ds, rng)
		for i := 0; i < len(order); i += t.Cfg.BatchExamples {
			end := i + t.Cfg.BatchExamples
			if end > len(order) {
				end = len(order)
			}
			if done < t.Cfg.SkipBatches {
				done++
				continue
			}
			for _, ex := range order[i:end] {
				if err := ctx.Err(); err != nil {
					t.Discard()
					return res, err
				}
				if err := t.Accumulate(ex); err != nil {
					res.Skipped++
				}
			}
			info, ok, err := t.Apply()
			done++
			if err != nil {
				res.Skipped++
			} else if ok {
				if first {
					res.FirstLoss, first = info.Loss, false
				}
				res.LastLoss = info.Loss
				res.Steps++
			}
			if t.Cfg.OnBatch != nil {
				t.Cfg.OnBatch(done)
			}
		}
	}
	return res, nil
}

// Accumulated returns the loss sum and the trained-token weight accumulated since the last Apply/Discard (bench instrumentation).
func (t *Trainer) Accumulated() (loss, tokens float64) { return t.accLoss, t.accToken }
