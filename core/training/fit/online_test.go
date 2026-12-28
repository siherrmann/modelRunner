package fit_test

import (
	"context"
	"math"
	"strings"
	"testing"
	"time"

	"github.com/siherrmann/modelrunner/core/training/data"
	"github.com/siherrmann/modelrunner/core/training/fit"
	"github.com/siherrmann/modelrunner/core/training/lora"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// nanNorm is an optimizer that finds the gradient norm to be not finite.
type nanNorm struct{ ops.Optimizer }

func (nanNorm) ScaleClip([]*ops.Param, float32, float64) float64 { return math.NaN() }

// badExample has a token outside the vocabulary.
func badExample() data.Example {
	return data.Example{Tokens: []int32{1, 99}, Weights: []float32{1, 1}}
}

func newOnline(t *testing.T, gate fit.Gate, cfg fit.OnlineConfig) *fit.Online {
	t.Helper()
	m := build(t, 1, false)
	ad, err := lora.Apply(m, lora.Config{Rank: 4, Alpha: 8, Targets: []string{"all"}, Seed: 5})
	require.NoError(t, err)
	return fit.NewOnline(fit.New(m, ad.Params(), fit.Config{}), ad, fit.NewReplay(8, 1), gate, cfg)
}

func TestNewOnline(t *testing.T) {
	t.Run("fills in the defaults and hands them to the trainer", func(t *testing.T) {
		o := newOnline(t, fit.Gate{}, fit.OnlineConfig{MaxLen: 7, Checkpoint: true})
		assert.Equal(t, fit.OnlineConfig{Steps: 8, ReplayRatio: 1, LR: 5e-4, ClipNorm: 1, MaxLen: 7, Checkpoint: true}, o.Cfg)
		assert.Equal(t, 5e-4, o.T.Cfg.Schedule(100))
		assert.Equal(t, 1.0, o.T.Cfg.ClipNorm)
		assert.Equal(t, 7, o.T.Cfg.MaxLen)
		assert.True(t, o.T.Cfg.Checkpoint)
	})
}

func TestReplay_Sample(t *testing.T) {
	t.Run("draws no example twice and no more than there are", func(t *testing.T) {
		r := fit.NewReplay(4, 1)
		for i := int32(0); i < 3; i++ {
			r.Add(data.Example{Tokens: []int32{i}})
		}
		var got []int32
		for _, e := range r.Sample(10) {
			got = append(got, e.Tokens[0])
		}
		assert.ElementsMatch(t, []int32{0, 1, 2}, got)
		assert.Len(t, r.Sample(2), 2)
	})
}

func TestOnline_Learn(t *testing.T) {
	ctx := context.Background()
	fresh := seqs(32, 2, 8, spec().Vocab)
	// requireUntouched checks that a refused update left nothing behind.
	requireUntouched := func(t *testing.T, o *fit.Online, before lora.Snapshot) {
		t.Helper()
		require.Equal(t, before, o.Adapter.Snapshot())
		require.Zero(t, o.T.Steps())
		require.Zero(t, o.Replay.Len())
		loss, tokens := o.T.Accumulated()
		require.Zero(t, loss)
		require.Zero(t, tokens)
	}

	t.Run("without examples nothing happens", func(t *testing.T) {
		rep, err := newOnline(t, fit.Gate{}, fit.OnlineConfig{}).Learn(ctx, nil)
		require.NoError(t, err)
		assert.False(t, rep.Accepted)
		assert.Equal(t, "no examples", rep.Reason)
	})
	t.Run("an update that learns too little is undone", func(t *testing.T) {
		o := newOnline(t, fit.Gate{MinGain: 100}, fit.OnlineConfig{Steps: 2})
		before := o.Adapter.Snapshot()
		rep, err := o.Learn(ctx, fresh)
		require.NoError(t, err)
		assert.False(t, rep.Accepted)
		assert.Contains(t, rep.Reason, "learned too little")
		assert.Equal(t, 2, rep.Steps)
		requireUntouched(t, o, before)
	})
	t.Run("an update with a gradient that is not finite is undone", func(t *testing.T) {
		o := newOnline(t, fit.Gate{}, fit.OnlineConfig{Steps: 2})
		o.T.Opt = nanNorm{o.T.Opt}
		before := o.Adapter.Snapshot()
		rep, err := o.Learn(ctx, fresh)
		require.NoError(t, err)
		assert.False(t, rep.Accepted)
		assert.Contains(t, rep.Reason, "non-finite update")
		requireUntouched(t, o, before)
	})
	t.Run("an update that breaks the adapter is undone", func(t *testing.T) {
		o := newOnline(t, fit.Gate{Holdout: seqs(31, 1, 8, spec().Vocab), MaxRegress: 0.01, MinGain: 0.01}, fit.OnlineConfig{Steps: 1, LR: 1e30})
		before := o.Adapter.Snapshot()
		rep, err := o.Learn(ctx, fresh)
		require.NoError(t, err)
		assert.False(t, rep.Accepted)
		assert.Contains(t, rep.Reason, "loss not finite")
		requireUntouched(t, o, before)
	})
	t.Run("the time budget ends the update after one example of one step", func(t *testing.T) {
		o := newOnline(t, fit.Gate{MinGain: -100}, fit.OnlineConfig{Steps: 50, Budget: time.Nanosecond})
		var lines []string
		o.Log = func(format string, _ ...any) { lines = append(lines, format) }
		rep, err := o.Learn(ctx, fresh)
		require.NoError(t, err)
		assert.True(t, rep.Accepted, rep.Reason)
		assert.Equal(t, 1, rep.Steps)
		assert.Equal(t, 1, strings.Count(strings.Join(lines, "\n"), "accumulate"))
		assert.Contains(t, lines, "online: time budget reached after %d steps")
	})
	t.Run("names the set that cannot be scored", func(t *testing.T) {
		_, err := newOnline(t, fit.Gate{Holdout: []data.Example{badExample()}}, fit.OnlineConfig{}).Learn(ctx, fresh)
		assert.ErrorContains(t, err, "online: holdout eval: ")
		_, err = newOnline(t, fit.Gate{}, fit.OnlineConfig{}).Learn(ctx, []data.Example{badExample()})
		assert.ErrorContains(t, err, "online: fresh eval: ")
	})
	for name, breakSet := range map[string]func(holdout, fresh []data.Example){
		"holdout eval failed": func(holdout, _ []data.Example) { holdout[0] = badExample() },
		"fresh eval failed":   func(_, fresh []data.Example) { fresh[0] = badExample() },
	} {
		t.Run("undoes the update when the "+name+" after it", func(t *testing.T) {
			holdout, fresh := seqs(31, 1, 8, spec().Vocab), seqs(32, 1, 8, spec().Vocab)
			o := newOnline(t, fit.Gate{Holdout: holdout}, fit.OnlineConfig{Steps: 1})
			o.Log = func(format string, _ ...any) {
				if format == "online: evaluating after" {
					breakSet(holdout, fresh)
				}
			}
			before := o.Adapter.Snapshot()
			rep, err := o.Learn(ctx, fresh)
			require.Error(t, err)
			assert.False(t, rep.Accepted)
			assert.Equal(t, name, rep.Reason)
			requireUntouched(t, o, before)
		})
	}
}
