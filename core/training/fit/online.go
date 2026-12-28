package fit

import (
	"context"
	"fmt"
	"math"
	"math/rand"
	"time"

	"github.com/siherrmann/gpuer/core/learn/adapter"
	"github.com/siherrmann/modelrunner/core/training/data"
	"github.com/siherrmann/modelrunner/core/training/lora"
	"github.com/siherrmann/modelrunner/core/training/optim"
	"github.com/siherrmann/modelrunner/model"
)

// finite reports whether v is neither NaN nor an infinity.
func finite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }

// Replay is a fixed-size reservoir of past training examples. Mixing it into
// every update is what keeps one piece of feedback from overwriting what the
// adapter already knows.
type Replay struct {
	cap  int
	seen int
	buf  []data.Example
	rng  *rand.Rand
}

// NewReplay returns a reservoir holding up to capacity examples.
func NewReplay(capacity int, seed int64) *Replay {
	return &Replay{cap: capacity, rng: rand.New(rand.NewSource(seed))} // #nosec G404 -- seeded so that a run can be repeated, not security
}

// Len is the number of stored examples.
func (r *Replay) Len() int { return len(r.buf) }

// Add inserts with reservoir sampling: every example ever offered is equally
// likely to be in the buffer.
func (r *Replay) Add(ex data.Example) {
	r.seen++
	if len(r.buf) < r.cap {
		r.buf = append(r.buf, ex)
		return
	}
	if j := r.rng.Intn(r.seen); j < r.cap {
		r.buf[j] = ex
	}
}

// Sample draws n examples (with replacement across calls, without within one).
func (r *Replay) Sample(n int) []data.Example {
	if n > len(r.buf) {
		n = len(r.buf)
	}
	out := make([]data.Example, 0, n)
	for _, i := range r.rng.Perm(len(r.buf))[:n] {
		out = append(out, r.buf[i])
	}
	return out
}

// Gate decides whether an adapter update is kept.
type Gate struct {
	// Holdout is a fixed set of examples the adapter must not get worse on.
	Holdout []data.Example
	// MaxRegress is the largest holdout loss increase (nats/token) tolerated.
	MaxRegress float64
	// MinGain is the smallest loss drop required on the fresh examples; an
	// update that learns nothing is not worth the churn.
	MinGain float64
}

// OnlineConfig tunes the online learner.
type OnlineConfig struct {
	Steps       int     // optimizer steps per Learn call (default 8)
	ReplayRatio float64 // replay examples mixed in per fresh example (default 1)
	LR          float64 // constant learning rate (default 5e-4)
	ClipNorm    float64 // default 1
	MaxLen      int
	Checkpoint  bool
	// Budget stops taking steps once this much time has passed (at least one step is always taken;
	// the gate evaluation after it is not counted). Zero means no limit. It is what keeps an update
	// with long prompts, where one pass costs minutes, inside an idle window.
	Budget time.Duration
}

// Online turns feedback into gated, reversible adapter updates. It is built to
// run in idle windows: Learn is cancellable between examples, and a cancelled,
// failed or gated-out update leaves the adapter exactly as it was.
type Online struct {
	T       *Trainer
	Adapter *lora.Adapter
	Replay  *Replay
	Gate    Gate
	Cfg     OnlineConfig
	// Log, when set, receives a line per phase and step (progress of a long update).
	Log func(format string, args ...any)
}

// NewOnline wires an online learner around a trainer that updates the adapter's
// parameters.
func NewOnline(t *Trainer, ad *lora.Adapter, replay *Replay, gate Gate, cfg OnlineConfig) *Online {
	if cfg.Steps <= 0 {
		cfg.Steps = 8
	}
	if cfg.ReplayRatio == 0 {
		cfg.ReplayRatio = 1
	}
	if cfg.LR == 0 {
		cfg.LR = 5e-4
	}
	if cfg.ClipNorm == 0 {
		cfg.ClipNorm = 1
	}
	t.Cfg.Schedule = optim.Constant(cfg.LR)
	t.Cfg.ClipNorm = cfg.ClipNorm
	t.Cfg.MaxLen = cfg.MaxLen
	t.Cfg.Checkpoint = cfg.Checkpoint
	return &Online{T: t, Adapter: ad, Replay: replay, Gate: gate, Cfg: cfg}
}

// Learn trains on fresh examples mixed with replay, then keeps the result only
// if the gate passes.
func (o *Online) Learn(ctx context.Context, fresh []data.Example) (model.LearnReport, error) {
	var rep model.LearnReport
	if len(fresh) == 0 {
		rep.Reason = "no examples"
		return rep, nil
	}
	o.logf("online: evaluating holdout (%d) and fresh (%d) before", len(o.Gate.Holdout), len(fresh))
	hb, err := Evaluate(o.T.M, o.Gate.Holdout, o.Cfg.MaxLen)
	if err != nil && len(o.Gate.Holdout) > 0 {
		return rep, fmt.Errorf("online: holdout eval: %w", err)
	}
	fb, err := Evaluate(o.T.M, fresh, o.Cfg.MaxLen)
	if err != nil {
		return rep, fmt.Errorf("online: fresh eval: %w", err)
	}
	rep.HoldoutBefore, rep.FreshBefore = hb.Loss, fb.Loss

	o.logf("online: before: holdout %.4f fresh %.4f", hb.Loss, fb.Loss)
	snap, optSnap, stepsBefore := o.Adapter.Snapshot(), o.T.Opt.Snapshot(), o.T.step
	rollback := func(reason string) {
		_ = o.Adapter.Restore(snap)
		o.T.Opt.Restore(optSnap)
		o.T.step = stepsBefore
		o.T.Discard()
		rep.Accepted, rep.Reason = false, reason
	}

	started := time.Now()
	for s := 0; s < o.Cfg.Steps; s++ {
		if s > 0 && o.Cfg.Budget > 0 && time.Since(started) > o.Cfg.Budget {
			o.logf("online: time budget reached after %d steps", s)
			break
		}
		batch := append([]data.Example(nil), fresh...)
		if n := int(o.Cfg.ReplayRatio * float64(len(fresh))); n > 0 && o.Replay.Len() > 0 {
			batch = append(batch, o.Replay.Sample(n)...)
		}
		done := 0
		for _, ex := range batch {
			if err := ctx.Err(); err != nil {
				rollback("cancelled")
				return rep, err
			}
			if done > 0 && o.Cfg.Budget > 0 && time.Since(started) > o.Cfg.Budget {
				o.logf("online: time budget reached after %d of %d examples of step %d", done, len(batch), s)
				break
			}
			o.logf("online: step %d accumulate", s)
			if err := o.T.Accumulate(ex); err != nil {
				continue
			}
			done++
		}
		if _, ok, err := o.T.Apply(); err != nil {
			rollback("non-finite update: " + err.Error())
			return rep, nil
		} else if ok {
			rep.Steps++
		}
	}

	o.logf("online: evaluating after")
	ha, err := Evaluate(o.T.M, o.Gate.Holdout, o.Cfg.MaxLen)
	if err != nil && len(o.Gate.Holdout) > 0 {
		rollback("holdout eval failed")
		return rep, err
	}
	fa, err := Evaluate(o.T.M, fresh, o.Cfg.MaxLen)
	if err != nil {
		rollback("fresh eval failed")
		return rep, err
	}
	rep.HoldoutAfter, rep.FreshAfter = ha.Loss, fa.Loss

	switch {
	case !finite(fa.Loss) || len(o.Gate.Holdout) > 0 && !finite(ha.Loss): // no comparison below holds for NaN
		rollback(fmt.Sprintf("loss not finite: fresh %f, holdout %f", fa.Loss, ha.Loss))
	case len(o.Gate.Holdout) > 0 && ha.Loss > hb.Loss+o.Gate.MaxRegress:
		rollback(fmt.Sprintf("holdout regressed %.4f -> %.4f (limit +%.4f)", hb.Loss, ha.Loss, o.Gate.MaxRegress))
	case fb.Loss-fa.Loss < o.Gate.MinGain:
		rollback(fmt.Sprintf("learned too little: fresh loss %.4f -> %.4f (need gain >= %.4f)", fb.Loss, fa.Loss, o.Gate.MinGain))
	default:
		rep.Accepted, rep.Reason = true, "accepted"
		for _, ex := range fresh {
			o.Replay.Add(ex)
		}
	}
	return rep, nil
}

// Commit stores an accepted update as a checkpoint: the adapter, the scores the gate measured
// (holdout and fresh loss before and after, optimizer steps) and a note for the person who will
// read the checkpoint list. A rejected or cancelled update has nothing worth keeping and is an
// error, so a caller cannot checkpoint a rolled-back adapter by accident.
func (o *Online) Commit(st *adapter.Store, base string, rep model.LearnReport, note, source string) (adapter.Checkpoint, error) {
	if !rep.Accepted {
		return adapter.Checkpoint{}, fmt.Errorf("train: not committing a rejected update (%s)", rep.Reason)
	}
	return o.Adapter.Commit(st, adapter.Checkpoint{
		Base: base, Source: source, Note: note,
		Metrics: map[string]float64{
			"holdout_before": rep.HoldoutBefore, "holdout_after": rep.HoldoutAfter,
			"fresh_before": rep.FreshBefore, "fresh_after": rep.FreshAfter,
			"steps": float64(rep.Steps),
		},
	}, nil)
}

func (o *Online) logf(format string, args ...any) {
	if o.Log != nil {
		o.Log(format, args...)
	}
}
