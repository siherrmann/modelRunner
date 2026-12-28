package finetune

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math/rand"
	"os"

	"github.com/siherrmann/modelrunner/core/training/data"
	"github.com/siherrmann/modelrunner/core/training/fit"
	"github.com/siherrmann/modelrunner/core/training/lora"
	"github.com/siherrmann/modelrunner/core/training/optim"
	"github.com/siherrmann/modelrunner/model"
)

// trainState is the resume record next to a periodically saved adapter (TrainOptions.SaveEvery / AutoResume).
type trainState struct {
	Done     int   `json:"done"` // batches finished
	Examples int   `json:"examples"`
	Batch    int   `json:"batch"`
	Epochs   int   `json:"epochs"`
	Seed     int64 `json:"seed"`
}

// CreateAdapter trains a LoRA adapter on the examples and writes it to o.Out; with evaluation examples it scores them before and after (the
// scores are in the result and in the adapter's metadata). A cancelled context stops between examples: the adapter then holds what was
// trained so far and the result says Interrupted. The adapter SetAdapter chose is attached again afterwards.
func (f *FineTuner) CreateAdapter(ctx context.Context, trainSet, evalSet []model.TrainExample, o model.TrainOptions) (res model.TrainResult, err error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if o.Out == "" {
		return res, errors.New("finetune: TrainOptions.Out is required")
	}
	ds, err := f.examples(trainSet, o.BOS)
	if err != nil {
		return res, err
	}
	if len(ds) == 0 {
		return res, errors.New("finetune: no training examples")
	}
	if o.Pack > 0 {
		if !f.spec.Packing {
			return res, fmt.Errorf("finetune: %s does not support packed sequences", f.spec.Name)
		}
		before := len(ds)
		ds = data.Pack(data.Shuffled(ds, rand.New(rand.NewSource(o.Seed))), o.Pack) // #nosec G404 -- example order, not security
		f.logf("finetune: packed %d examples into %d sequences of <= %d tokens\n", before, len(ds), o.Pack)
	}
	evalDS, err := f.examples(evalSet, o.BOS)
	if err != nil {
		return res, err
	}

	statePath := o.Out + ".state.json"
	st := f.resumeState(o, statePath, len(ds))
	resume := o.Resume
	if st.Done > 0 {
		resume = o.Out
		f.logf("finetune: resuming %s after %d batches\n", o.Out, st.Done)
	}
	defer func() { err = errors.Join(err, f.restore()) }()
	var ad *lora.Adapter
	if resume != "" {
		if err := f.useAdapter(resume); err != nil {
			return res, err
		}
		ad = f.ad
	} else if ad, err = f.newAdapter(o.LoRA); err != nil {
		return res, err
	}
	if o.LoRA.MinLayer > 0 {
		f.enableFrozenCache(o.Frozen)
	}
	f.logf("finetune: %s, %d layers, adapter on %d projections (%d params), %d examples\n", f.spec.Name, f.spec.Layers, len(ad.Pairs), ad.NumParams(), len(ds))

	tr := fit.New(f.model, ad.Params(), fit.Config{WeightDecay: o.WeightDecay, ClipNorm: o.Clip, BatchExamples: o.Batch, Epochs: o.Epochs,
		MaxLen: o.MaxLen, Checkpoint: o.Checkpoint, Seed: o.Seed, SkipBatches: st.Done})
	total := tr.StepsFor(len(ds))
	if tr.Cfg.Schedule, err = schedule(o, total); err != nil {
		return res, err
	}
	if o.SaveEvery > 0 {
		tr.Cfg.OnBatch = func(done int) {
			if done%o.SaveEvery != 0 {
				return
			}
			if serr := ad.Save(o.Out, lora.Meta{"base": f.spec.Name, "partial_batches": fmt.Sprint(done)}); serr != nil {
				f.logf("finetune: checkpoint failed: %v\n", serr)
				return
			}
			b, _ := json.Marshal(trainState{Done: done, Examples: len(ds), Batch: o.Batch, Epochs: o.Epochs, Seed: o.Seed})
			_ = os.WriteFile(statePath, b, 0o600)
		}
	}
	if o.OnStep != nil {
		tr.Cfg.OnStep = func(i model.StepInfo) {
			i.Steps = total
			o.OnStep(i)
		}
	}

	if len(evalDS) > 0 {
		if res.EvalBefore, err = fit.Evaluate(f.model, evalDS, o.MaxLen); err != nil {
			return res, err
		}
		f.logf("finetune: eval before: loss %.4f  accuracy %.3f\n", res.EvalBefore.Loss, res.EvalBefore.Accuracy)
	}
	fitted, err := tr.Fit(ctx, ds)
	fitted.EvalBefore = res.EvalBefore
	res = fitted
	if err != nil {
		if ctx.Err() == nil {
			return res, err
		}
		res.Interrupted = true
		f.logf("finetune: interrupted; saving what was trained so far\n")
	}
	meta := lora.Meta{"base": f.spec.Name, "steps": fmt.Sprint(res.Steps), "final_loss": fmt.Sprintf("%.4f", res.LastLoss)}
	if len(evalDS) > 0 {
		if after, eerr := fit.Evaluate(f.model, evalDS, o.MaxLen); eerr == nil {
			res.EvalAfter = after
			f.logf("finetune: eval after:  loss %.4f  accuracy %.3f\n", after.Loss, after.Accuracy)
			meta["eval_loss_before"] = fmt.Sprintf("%.4f", res.EvalBefore.Loss)
			meta["eval_loss_after"] = fmt.Sprintf("%.4f", after.Loss)
			if after.Loss > res.EvalBefore.Loss {
				f.logf("finetune: WARNING eval loss got worse; the adapter is saved anyway, do not ship it\n")
			}
		}
	}
	if err := ad.Save(o.Out, meta); err != nil {
		return res, err
	}
	_ = os.Remove(statePath)
	res.Adapter = o.Out
	f.logf("finetune: saved %s (%d steps, skipped %d)\n", o.Out, res.Steps, res.Skipped)
	return res, nil
}

// schedule is the learning-rate schedule of a run of total optimizer steps.
func schedule(o model.TrainOptions, total int) (optim.Schedule, error) {
	s, err := model.ParseLRSchedule(string(o.Schedule))
	if err != nil {
		return nil, err
	}
	if s == model.LR_SCHEDULE_CONSTANT {
		return optim.WarmupConstant(o.LR, o.Warmup), nil
	}
	if o.MinLRFrac < 0 || o.MinLRFrac > 1 {
		return nil, fmt.Errorf("finetune: MinLRFrac %v is outside [0, 1]", o.MinLRFrac)
	}
	return optim.WarmupCosine(o.LR, o.Warmup, total, o.MinLRFrac), nil
}

// resumeState is the saved state of an interrupted run with the same shape, when AutoResume is set and both files exist.
func (f *FineTuner) resumeState(o model.TrainOptions, statePath string, examples int) trainState {
	var st trainState
	if !o.AutoResume {
		return st
	}
	b, err := os.ReadFile(statePath) // #nosec G304 -- next to the caller's own output file
	if err != nil || json.Unmarshal(b, &st) != nil {
		return trainState{}
	}
	if st.Examples != examples || st.Batch != o.Batch || st.Epochs != o.Epochs || st.Seed != o.Seed || st.Done <= 0 {
		return trainState{}
	}
	if _, err := os.Stat(o.Out); err != nil {
		return trainState{}
	}
	return st
}
