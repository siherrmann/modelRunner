package finetune

import (
	"context"
	"errors"
	"fmt"

	"github.com/siherrmann/gpuer/core/learn/adapter"
	"github.com/siherrmann/modelrunner/core/training/fit"
	"github.com/siherrmann/modelrunner/model"
)

// LearnAdapter is one gated online update, meant for an idle window and safe to cancel: nothing is stored unless the whole update passed the gate.
// It continues the active checkpoint of the store o.Store (or a new adapter shaped by o.LoRA), trains on fresh mixed with replay (older
// examples, so the update does not overwrite them), and commits a checkpoint only when the fresh loss dropped by o.MinGain and the holdout
// loss rose by at most o.MaxRegress. At most o.MaxFresh fresh and the last o.MaxReplay replay examples are used. The adapter SetAdapter
// chose is attached again afterwards.
func (f *FineTuner) LearnAdapter(ctx context.Context, fresh, replay, holdout []model.TrainExample, o model.LearnOptions) (rep model.LearnReport, err error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if o.Store == "" || o.Base == "" {
		return model.LearnReport{}, errors.New("finetune: LearnOptions.Store and Base are required")
	}
	if len(fresh) > o.MaxFresh {
		fresh = fresh[:o.MaxFresh]
	}
	if len(replay) > o.MaxReplay {
		replay = replay[len(replay)-o.MaxReplay:]
	}
	freshDS, err := f.examples(fresh, o.BOS)
	if err != nil {
		return model.LearnReport{}, err
	}
	replayDS, err := f.examples(replay, o.BOS)
	if err != nil {
		return model.LearnReport{}, err
	}
	holdDS, err := f.examples(holdout, o.BOS)
	if err != nil {
		return model.LearnReport{}, err
	}
	if o.Frozen.DeviceMB > 0 {
		f.enableFrozenCache(o.Frozen)
	}
	defer func() { err = errors.Join(err, f.restore()) }()
	st, err := adapter.Open(o.Store)
	if err != nil {
		return model.LearnReport{}, err
	}
	parent := ""
	if cp, ok := st.Active(); ok {
		if err := f.useAdapter(st.Path(cp)); err != nil {
			return model.LearnReport{}, fmt.Errorf("finetune: loading the active checkpoint %s: %w", cp.ID, err)
		}
		parent = cp.ID
	} else if _, err := f.newAdapter(o.LoRA); err != nil {
		return model.LearnReport{}, err
	}
	f.logf("finetune: learn on %s, %d fresh, %d replay, %d holdout, parent %q\n", f.spec.Name, len(freshDS), len(replayDS), len(holdDS), parent)

	rp := fit.NewReplay(o.MaxReplay, o.Seed)
	for _, ex := range replayDS {
		rp.Add(ex)
	}
	tr := fit.New(f.model, f.ad.Params(), fit.Config{Seed: o.Seed})
	on := fit.NewOnline(tr, f.ad, rp, fit.Gate{Holdout: holdDS, MaxRegress: o.MaxRegress, MinGain: o.MinGain},
		fit.OnlineConfig{Steps: o.Steps, Budget: o.Budget, ReplayRatio: o.ReplayRatio, LR: o.LR, MaxLen: o.MaxLen, Checkpoint: true})
	on.Log = o.Log
	rep, err = on.Learn(ctx, freshDS)
	if err != nil {
		return rep, err
	}
	rep.Fresh = len(freshDS)
	if rep.Accepted {
		cp, err := on.Commit(st, o.Base, rep, o.Note, o.Source)
		if err != nil {
			return rep, err
		}
		rep.Checkpoint = cp.ID
	}
	return rep, nil
}
