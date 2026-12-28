package fit_test

import (
	"context"
	"math"
	"math/rand"
	"path/filepath"
	"testing"

	"github.com/siherrmann/gpuer/core/learn/adapter"
	"github.com/siherrmann/modelrunner/core/training/arch"
	"github.com/siherrmann/modelrunner/core/training/autograd"
	"github.com/siherrmann/modelrunner/core/training/data"
	"github.com/siherrmann/modelrunner/core/training/fit"
	"github.com/siherrmann/modelrunner/core/training/lora"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/optim"
	"github.com/siherrmann/modelrunner/core/training/tensor"
	"github.com/siherrmann/modelrunner/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func spec() arch.Spec {
	return arch.Spec{
		Name: "toy", Vocab: 20, Hidden: 24, Layers: 2,
		NHeads: 2, NKV: 1, HeadDim: 12, FFN: 48, Eps: 1e-5,
		Norm: arch.NormRMS, Gated: true, Act: ops.ActSiLU, RopeTheta: 10000,
		QKNorm: true,
	}
}

func seqs(seed int64, n, length, vocab int) []data.Example {
	rng := rand.New(rand.NewSource(seed))
	out := make([]data.Example, n)
	for i := range out {
		e := data.Example{Tokens: make([]int32, length), Weights: make([]float32, length)}
		for j := range e.Tokens {
			e.Tokens[j] = int32(rng.Intn(vocab))
			e.Weights[j] = 1
		}
		out[i] = e
	}
	return out
}

func build(t *testing.T, seed int64, trainBase bool) *arch.Model {
	t.Helper()
	m, err := arch.Build(spec(), &arch.Random{Seed: seed, Std: 0.3, TrainBase: trainBase, Noise: 0.05})
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func freeze(m *arch.Model) {
	for _, p := range m.Graph.Params() {
		p.Trainable = false
		p.G = nil
	}
}

func runFit(t *testing.T, tr *fit.Trainer, ds []data.Example) model.TrainResult {
	t.Helper()
	res, err := tr.Fit(context.Background(), ds)
	if err != nil {
		t.Fatal(err)
	}
	return res
}

// TestOverfitToy is the go/no-go gate from the plan: a tiny transformer must
// drive a handful of random sequences to near-zero loss. If it cannot, a
// gradient is wrong, however clean the finite-difference checks looked.
func TestOverfitToy(t *testing.T) {
	m := build(t, 1, true)
	ds := seqs(7, 10, 8, m.Spec.Vocab)
	tr := fit.New(m, nil, fit.Config{
		Schedule: optim.Constant(5e-3), BatchExamples: len(ds), Epochs: 250, ClipNorm: 1,
	})
	before, _ := fit.Evaluate(m, ds, 0)
	res := runFit(t, tr, ds)
	after, _ := fit.Evaluate(m, ds, 0)
	t.Logf("loss %.3f -> %.4f, accuracy %.2f -> %.2f in %d steps", before.Loss, after.Loss, before.Accuracy, after.Accuracy, res.Steps)
	if after.Loss > 0.15 {
		t.Fatalf("toy model failed to overfit: loss %.4f", after.Loss)
	}
	if after.Accuracy < 0.95 {
		t.Fatalf("accuracy %.2f after overfitting", after.Accuracy)
	}
}

// TestLoRAOverfitFrozenBase: only the adapter trains; the quantized-in-spirit
// base must not move at all.
func TestLoRAOverfitFrozenBase(t *testing.T) {
	m := build(t, 2, false)
	baseBefore := map[string][]float32{}
	for _, p := range m.Graph.Params() {
		baseBefore[p.Name] = append([]float32(nil), p.W.Data...)
	}
	ad, err := lora.Apply(m, lora.Config{Rank: 8, Alpha: 16, Targets: []string{"all"}, Seed: 3})
	if err != nil {
		t.Fatal(err)
	}
	ds := seqs(8, 6, 8, m.Spec.Vocab)
	before, _ := fit.Evaluate(m, ds, 0)
	tr := fit.New(m, ad.Params(), fit.Config{Schedule: optim.Constant(1e-2), BatchExamples: len(ds), Epochs: 300, ClipNorm: 1})
	runFit(t, tr, ds)
	after, _ := fit.Evaluate(m, ds, 0)
	t.Logf("lora loss %.3f -> %.4f (%d adapter params)", before.Loss, after.Loss, ad.NumParams())
	if after.Loss > before.Loss*0.25 {
		t.Fatalf("adapter barely learned: %.3f -> %.3f", before.Loss, after.Loss)
	}
	for _, p := range m.Graph.Params() {
		if want, ok := baseBefore[p.Name]; ok {
			for i, v := range p.W.Data {
				if v != want[i] {
					t.Fatalf("frozen base weight %s[%d] changed", p.Name, i)
				}
			}
		}
	}
}

// TestAdapterOffRestoresBase: disabling the adapter returns the exact base model.
func TestAdapterOffRestoresBase(t *testing.T) {
	m := build(t, 4, false)
	ds := seqs(9, 4, 8, m.Spec.Vocab)
	base, _ := fit.Evaluate(m, ds, 0)
	ad, _ := lora.Apply(m, lora.Config{Rank: 4, Targets: []string{"attn_q", "attn_v"}, Seed: 1})
	fresh, _ := fit.Evaluate(m, ds, 0)
	if fresh.Loss != base.Loss {
		t.Fatalf("a fresh adapter must be a no-op: %v vs %v", fresh.Loss, base.Loss)
	}
	tr := fit.New(m, ad.Params(), fit.Config{Schedule: optim.Constant(1e-2), BatchExamples: 4, Epochs: 40})
	runFit(t, tr, ds)
	on, _ := fit.Evaluate(m, ds, 0)
	ad.SetEnabled(false)
	off, _ := fit.Evaluate(m, ds, 0)
	if off.Loss != base.Loss {
		t.Fatalf("adapter off must equal base: %v vs %v", off.Loss, base.Loss)
	}
	if on.Loss >= base.Loss {
		t.Fatalf("training did not help: %v vs %v", on.Loss, base.Loss)
	}
}

func TestAdapterSaveLoadRoundTrip(t *testing.T) {
	ds := seqs(11, 4, 8, spec().Vocab)
	m := build(t, 5, false)
	ad, _ := lora.Apply(m, lora.Config{Rank: 4, Alpha: 8, Targets: []string{"attn", "ffn"}, Seed: 2})
	tr := fit.New(m, ad.Params(), fit.Config{Schedule: optim.Constant(1e-2), BatchExamples: 4, Epochs: 30})
	runFit(t, tr, ds)
	want, _ := fit.Evaluate(m, ds, 0)

	path := filepath.Join(t.TempDir(), "a.safetensors")
	if err := ad.Save(path, lora.Meta{"base": "toy", "step": "30"}); err != nil {
		t.Fatal(err)
	}

	m2 := build(t, 5, false) // same base weights, no adapter
	if got, _ := fit.Evaluate(m2, ds, 0); got.Loss == want.Loss {
		t.Fatal("test is vacuous: base already equals trained model")
	}
	ad2, meta, err := lora.Load(m2, path)
	if err != nil {
		t.Fatal(err)
	}
	if meta["base"] != "toy" || ad2.NumParams() != ad.NumParams() {
		t.Fatalf("metadata/params lost: %v, %d vs %d", meta, ad2.NumParams(), ad.NumParams())
	}
	if got, _ := fit.Evaluate(m2, ds, 0); got.Loss != want.Loss {
		t.Fatalf("loaded adapter differs: %v vs %v", got.Loss, want.Loss)
	}

	// a different base architecture must be refused, not silently misapplied
	other := spec()
	other.Hidden, other.HeadDim, other.FFN = 32, 16, 64
	m3, _ := arch.Build(other, &arch.Random{Seed: 5})
	if _, _, err := lora.Load(m3, path); err == nil {
		t.Fatal("loading an adapter into a different-shaped model must fail")
	}
}

// TestGradientAccumulationIsTokenWeighted: splitting a batch across
// Accumulate calls must give the same step as it would in one go.
func TestAccumulationMatchesSingleExample(t *testing.T) {
	ds := seqs(12, 1, 10, spec().Vocab)
	run := func(split bool) []float32 {
		m := build(t, 6, false)
		ad, _ := lora.Apply(m, lora.Config{Rank: 4, Targets: []string{"all"}, Seed: 4})
		// make B non-zero so A has a gradient too
		for _, p := range ad.Pairs {
			for i := range p.Layer.B.W.Data {
				p.Layer.B.W.Data[i] = 0.01 * float32(i%7)
			}
		}
		tr := fit.New(m, ad.Params(), fit.Config{Schedule: optim.Constant(1e-2)})
		e := ds[0]
		if split {
			// same example twice: weight doubles, mean gradient must not change
			_ = tr.Accumulate(e)
			_ = tr.Accumulate(e)
		} else {
			_ = tr.Accumulate(e)
		}
		if _, _, err := tr.Apply(); err != nil {
			t.Fatal(err)
		}
		var w []float32
		for _, p := range ad.Params() {
			w = append(w, p.W.Data...)
		}
		return w
	}
	a, b := run(false), run(true)
	for i := range a {
		if d := a[i] - b[i]; d > 1e-5 || d < -1e-5 {
			t.Fatalf("param %d differs: %v vs %v", i, a[i], b[i])
		}
	}
}

func TestGreedyReproducesMemorizedSequence(t *testing.T) {
	m := build(t, 1, true)
	ds := seqs(21, 1, 9, m.Spec.Vocab)
	tr := fit.New(m, nil, fit.Config{Schedule: optim.Constant(5e-3), BatchExamples: 1, Epochs: 200, ClipNorm: 1})
	runFit(t, tr, ds)
	toks := ds[0].Tokens
	out, err := fit.Greedy(m, toks[:4], 5, nil)
	if err != nil {
		t.Fatal(err)
	}
	for i, tok := range out {
		if tok != toks[4+i] {
			t.Fatalf("greedy %v, want %v", out, toks[4:])
		}
	}
}

func TestSkipsMaskedAndBadExamples(t *testing.T) {
	m := build(t, 1, true)
	tr := fit.New(m, nil, fit.Config{})
	masked := data.Example{Tokens: []int32{1, 2, 3}, Weights: []float32{0, 0, 0}}
	if err := tr.Accumulate(masked); err != nil {
		t.Fatalf("fully masked example should be a no-op, got %v", err)
	}
	if _, ok, _ := tr.Apply(); ok {
		t.Fatal("nothing was accumulated, Apply must not step")
	}
	bad := data.Example{Tokens: []int32{1, 99}, Weights: []float32{1, 1}}
	if err := tr.Accumulate(bad); err == nil {
		t.Fatal("out-of-vocab token must be rejected")
	}
}

// pretrained returns a model fully trained on set A, then frozen.
func pretrained(t *testing.T) (*arch.Model, []data.Example) {
	m := build(t, 1, true)
	a := seqs(31, 8, 8, m.Spec.Vocab)
	tr := fit.New(m, nil, fit.Config{Schedule: optim.Constant(5e-3), BatchExamples: len(a), Epochs: 250, ClipNorm: 1})
	runFit(t, tr, a)
	if r, _ := fit.Evaluate(m, a, 0); r.Loss > 0.3 {
		t.Fatalf("setup: pretraining reached only %.3f", r.Loss)
	}
	freeze(m)
	return m, a
}

func TestOnlineLearnsNewWithoutForgetting(t *testing.T) {
	m, a := pretrained(t)
	ad, _ := lora.Apply(m, lora.Config{Rank: 8, Alpha: 16, Targets: []string{"all"}, Seed: 5})
	b := seqs(32, 2, 8, m.Spec.Vocab) // two new "facts"
	tr := fit.New(m, ad.Params(), fit.Config{})
	on := fit.NewOnline(tr, ad, fit.NewReplay(16, 1), fit.Gate{Holdout: a, MaxRegress: 0.35, MinGain: 0.5},
		fit.OnlineConfig{Steps: 40, LR: 5e-3, ReplayRatio: 2})
	// seed replay with the old knowledge, as a running system would have
	for _, ex := range a {
		on.Replay.Add(ex)
	}
	rep, err := on.Learn(context.Background(), b)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%+v", rep)
	if !rep.Accepted {
		t.Fatalf("update rejected: %s", rep.Reason)
	}
	if rep.FreshAfter > rep.FreshBefore*0.6 {
		t.Fatalf("new examples not learned: %.3f -> %.3f", rep.FreshBefore, rep.FreshAfter)
	}
	if rep.HoldoutAfter > rep.HoldoutBefore+0.35 {
		t.Fatalf("forgot old knowledge: %.3f -> %.3f", rep.HoldoutBefore, rep.HoldoutAfter)
	}
	if on.Replay.Len() != len(a)+len(b) {
		t.Fatalf("accepted examples must enter replay, have %d", on.Replay.Len())
	}
}

func TestOnlineRollsBackWhenGateFails(t *testing.T) {
	m, a := pretrained(t)
	ad, _ := lora.Apply(m, lora.Config{Rank: 8, Targets: []string{"all"}, Seed: 5})
	b := seqs(33, 2, 8, m.Spec.Vocab)
	tr := fit.New(m, ad.Params(), fit.Config{})
	// an unsatisfiable gate: the holdout may not regress at all and must improve
	on := fit.NewOnline(tr, ad, fit.NewReplay(8, 1), fit.Gate{Holdout: a, MaxRegress: -1, MinGain: 0}, fit.OnlineConfig{Steps: 20, LR: 1e-2})
	before := ad.Snapshot()
	stepsBefore := tr.Steps()
	rep, err := on.Learn(context.Background(), b)
	if err != nil {
		t.Fatal(err)
	}
	if rep.Accepted {
		t.Fatalf("gate should have rejected: %+v", rep)
	}
	after := ad.Snapshot()
	for i := range before {
		for j := range before[i] {
			if before[i][j] != after[i][j] {
				t.Fatal("rejected update left the adapter modified")
			}
		}
	}
	if tr.Steps() != stepsBefore || on.Replay.Len() != 0 {
		t.Fatal("rejected update must not advance step count or enter replay")
	}
}

func TestOnlineCancelRollsBack(t *testing.T) {
	m, a := pretrained(t)
	ad, _ := lora.Apply(m, lora.Config{Rank: 4, Targets: []string{"attn_q"}, Seed: 5})
	tr := fit.New(m, ad.Params(), fit.Config{})
	on := fit.NewOnline(tr, ad, fit.NewReplay(8, 1), fit.Gate{Holdout: a}, fit.OnlineConfig{Steps: 5})
	before := ad.Snapshot()
	ctx, cancel := context.WithCancel(context.Background())
	cancel() // the user started typing again
	rep, err := on.Learn(ctx, seqs(34, 2, 8, m.Spec.Vocab))
	if err == nil || rep.Accepted {
		t.Fatalf("cancelled update must report cancellation, got %+v err=%v", rep, err)
	}
	for i, s := range ad.Snapshot() {
		for j := range s {
			if s[j] != before[i][j] {
				t.Fatal("cancelled update modified the adapter")
			}
		}
	}
}

func TestReplayReservoir(t *testing.T) {
	r := fit.NewReplay(10, 1)
	for i := 0; i < 1000; i++ {
		r.Add(data.Example{Tokens: []int32{int32(i), 0}, Weights: []float32{1, 1}})
	}
	if r.Len() != 10 {
		t.Fatalf("len %d", r.Len())
	}
	var late int
	for _, e := range r.Sample(10) {
		if e.Tokens[0] >= 500 {
			late++
		}
	}
	if late == 0 || late == 10 {
		t.Fatalf("reservoir looks biased (%d of 10 from the second half)", late)
	}
}

func TestOnlineCommitsAcceptedUpdatesAsCheckpoints(t *testing.T) {
	m, a := pretrained(t)
	ad, _ := lora.Apply(m, lora.Config{Rank: 8, Alpha: 16, Targets: []string{"all"}, Seed: 5})
	b := seqs(32, 2, 8, m.Spec.Vocab)
	tr := fit.New(m, ad.Params(), fit.Config{})
	on := fit.NewOnline(tr, ad, fit.NewReplay(16, 1), fit.Gate{Holdout: a, MaxRegress: 0.35, MinGain: 0.5},
		fit.OnlineConfig{Steps: 40, LR: 5e-3, ReplayRatio: 2})
	for _, ex := range a {
		on.Replay.Add(ex)
	}
	st, err := adapter.Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	rep, err := on.Learn(context.Background(), b)
	if err != nil || !rep.Accepted {
		t.Fatalf("setup: %+v %v", rep, err)
	}
	cp, err := on.Commit(st, "toy", rep, "learned two new sequences", "online")
	if err != nil {
		t.Fatal(err)
	}
	if cp.Metrics["fresh_after"] >= cp.Metrics["fresh_before"] || cp.Rank != 8 {
		t.Fatalf("checkpoint does not carry the measured scores: %+v", cp)
	}
	// the stored file loads back into an identical model
	back, _, err := st.Open(cp.ID)
	if err != nil || len(back.Tensors) != 2*len(ad.Pairs) {
		t.Fatalf("stored adapter unreadable: %v", err)
	}

	// a rejected update must not be checkpointable
	if _, err := on.Commit(st, "toy", model.LearnReport{Accepted: false, Reason: "gate"}, "x", "online"); err == nil {
		t.Fatal("a rejected update was committed")
	}
}

// TestFrozenCacheDoesNotChangeTraining: an adapter on the last layer only, trained with and without
// the frozen-prefix cache, takes the same steps (the cache only skips work that cannot differ).
func TestFrozenCacheDoesNotChangeTraining(t *testing.T) {
	run := func(cache bool) (float64, []float32, int) {
		m := build(t, 5, false)
		if cache {
			m.EnableFrozenCache(8)
		}
		ad, err := lora.Apply(m, lora.Config{Rank: 4, Alpha: 8, Targets: []string{"all"}, MinLayer: m.Spec.Layers - 1, Seed: 3})
		if err != nil {
			t.Fatal(err)
		}
		ds := seqs(8, 5, 8, m.Spec.Vocab)
		tr := fit.New(m, ad.Params(), fit.Config{Schedule: optim.Constant(1e-2), BatchExamples: 2, Epochs: 20, ClipNorm: 1, Checkpoint: true})
		runFit(t, tr, ds)
		res, _ := fit.Evaluate(m, ds, 0)
		var w []float32
		for _, p := range ad.Params() {
			w = append(w, p.W.Data...)
		}
		hits := 0
		if m.Frozen != nil {
			hits, _ = m.Frozen.Stats()
		}
		return res.Loss, w, hits
	}
	wantLoss, wantW, _ := run(false)
	gotLoss, gotW, hits := run(true)
	if hits == 0 {
		t.Error("the cache was never hit")
	}
	if d := wantLoss - gotLoss; d > 1e-6 || d < -1e-6 {
		t.Errorf("final loss %.7f with the cache, %.7f without", gotLoss, wantLoss)
	}
	for i := range wantW {
		if d := wantW[i] - gotW[i]; d > 1e-6 || d < -1e-6 {
			t.Fatalf("adapter weight %d differs: %g vs %g", i, gotW[i], wantW[i])
		}
	}
}

// TestEvaluateEachMatchesEvaluate: the per-example teacher-forced scores (device cross-entropy and top-1 correctness) add up to the aggregate
// Evaluate result, and a trained example is reconstructed exactly (every trained token correct).
func TestEvaluateEachMatchesEvaluate(t *testing.T) {
	m := build(t, 1, true)
	ds := seqs(7, 6, 8, m.Spec.Vocab)
	tr := fit.New(m, nil, fit.Config{Schedule: optim.Constant(5e-3), BatchExamples: len(ds), Epochs: 200, ClipNorm: 1})
	_ = runFit(t, tr, ds)
	each, agg, err := fit.EvaluateEach(m, ds, 0)
	if err != nil {
		t.Fatal(err)
	}
	if len(each) != len(ds) {
		t.Fatalf("%d scores for %d examples", len(each), len(ds))
	}
	var loss, tok, cor float64
	exact := 0
	for _, s := range each {
		loss += s.Loss
		tok += s.Tokens
		cor += s.Correct
		if s.Tokens > 0 && s.Correct == s.Tokens {
			exact++
		}
	}
	if d := loss/tok - agg.Loss; d > 1e-6 || d < -1e-6 || cor/tok != agg.Accuracy || tok != agg.Tokens {
		t.Fatalf("per-example sums %.6f/%.3f/%.0f vs aggregate %+v", loss/tok, cor/tok, tok, agg)
	}
	if exact == 0 {
		t.Fatalf("a model that overfit its examples reconstructs none of them exactly: %+v", each)
	}
}

// optimizerDev is a device that brings its own optimizer.
type optimizerDev struct {
	ops.Dev
	opt   ops.Optimizer
	decay float64
}

func (d *optimizerDev) NewOptimizer(weightDecay float64) ops.Optimizer {
	d.decay = weightDecay
	return d.opt
}

func TestNew(t *testing.T) {
	t.Run("takes the optimizer of the device", func(t *testing.T) {
		m := build(t, 1, true)
		dev := &optimizerDev{opt: optim.NewAdamW(0)}
		m.Device = dev
		tr := fit.New(m, nil, fit.Config{WeightDecay: 0.25})
		assert.Same(t, dev.opt, tr.Opt)
		assert.Equal(t, 0.25, dev.decay)
		assert.Len(t, tr.Params, len(m.Graph.Trainable()))
	})
}

func TestTrainer_StepsFor(t *testing.T) {
	t.Run("is the number of steps that Fit takes", func(t *testing.T) {
		m := build(t, 1, true)
		tr := fit.New(m, nil, fit.Config{BatchExamples: 2, Epochs: 3})
		ds := seqs(2, 5, 6, m.Spec.Vocab)
		assert.Equal(t, 9, tr.StepsFor(len(ds)))
		assert.Equal(t, 9, runFit(t, tr, ds).Steps)
		assert.Equal(t, 9, tr.Steps())
	})
}

func TestTrainer_Accumulate(t *testing.T) {
	t.Run("trains on the end of an example that is too long", func(t *testing.T) {
		long := seqs(4, 1, 12, spec().Vocab)[0]
		grads := func(maxLen int, ex data.Example) (g []*tensor.T) {
			m := build(t, 1, true)
			require.NoError(t, fit.New(m, nil, fit.Config{MaxLen: maxLen}).Accumulate(ex))
			for _, p := range m.Graph.Trainable() {
				g = append(g, p.G)
			}
			return g
		}
		assert.Equal(t, grads(0, data.Example{Tokens: long.Tokens[7:], Weights: long.Weights[7:]}), grads(5, long))
	})
	t.Run("refuses a loss that is not finite and keeps the gradients clean", func(t *testing.T) {
		m := build(t, 1, true)
		tr := fit.New(m, nil, fit.Config{})
		for i := range tr.Params[0].W.Data {
			tr.Params[0].W.Data[i] = float32(math.NaN())
		}
		assert.ErrorContains(t, tr.Accumulate(seqs(4, 1, 6, m.Spec.Vocab)[0]), "loss is NaN")
		loss, tokens := tr.Accumulated()
		assert.Zero(t, loss)
		assert.Zero(t, tokens)
	})
	t.Run("reports a graph without a loss", func(t *testing.T) {
		m := build(t, 1, true)
		tr := fit.New(m, nil, fit.Config{})
		m.Graph = &autograd.Graph{}
		assert.ErrorContains(t, tr.Accumulate(seqs(4, 1, 6, m.Spec.Vocab)[0]), "unknown target")
	})
}

func TestTrainer_Accumulated(t *testing.T) {
	t.Run("sums loss and tokens until they are applied", func(t *testing.T) {
		m := build(t, 1, true)
		ds := seqs(4, 2, 6, m.Spec.Vocab)
		want, err := fit.Evaluate(m, ds, 0)
		require.NoError(t, err)
		tr := fit.New(m, nil, fit.Config{})
		for _, ex := range ds {
			require.NoError(t, tr.Accumulate(ex))
		}
		loss, tokens := tr.Accumulated()
		assert.Equal(t, 10.0, tokens, "five predictions of each example")
		assert.InDelta(t, want.Loss, loss/tokens, 1e-6)
		_, ok, err := tr.Apply()
		require.NoError(t, err)
		require.True(t, ok)
		loss, tokens = tr.Accumulated()
		assert.Zero(t, loss)
		assert.Zero(t, tokens)
	})
}

func TestTrainer_Apply(t *testing.T) {
	t.Run("skips a gradient that is not finite", func(t *testing.T) {
		m := build(t, 1, true)
		tr := fit.New(m, nil, fit.Config{})
		require.NoError(t, tr.Accumulate(seqs(4, 1, 6, m.Spec.Vocab)[0]))
		p := tr.Params[len(tr.Params)-1]
		before := append([]float32(nil), p.W.Data...)
		p.G.Data[0] = float32(math.Inf(1))
		_, ok, err := tr.Apply()
		assert.ErrorContains(t, err, "not finite")
		assert.False(t, ok)
		assert.Equal(t, before, p.W.Data)
		assert.Zero(t, tr.Steps())
		_, ok, err = tr.Apply()
		assert.NoError(t, err)
		assert.False(t, ok, "the gradient is gone")
	})
	t.Run("reports the step to the hook", func(t *testing.T) {
		m := build(t, 1, true)
		var seen []model.StepInfo
		tr := fit.New(m, nil, fit.Config{Schedule: optim.Constant(0.5), OnStep: func(i model.StepInfo) { seen = append(seen, i) }})
		require.NoError(t, tr.Accumulate(seqs(4, 1, 6, m.Spec.Vocab)[0]))
		info, ok, err := tr.Apply()
		require.NoError(t, err)
		require.True(t, ok)
		assert.Equal(t, []model.StepInfo{info}, seen)
		assert.Equal(t, 0.5, info.LR)
		assert.Equal(t, 5.0, info.Tokens)
	})
}

func TestTrainer_Fit(t *testing.T) {
	t.Run("continues behind the batches of an earlier run", func(t *testing.T) {
		m := build(t, 1, true)
		var batches, steps []int
		tr := fit.New(m, nil, fit.Config{BatchExamples: 2, Epochs: 2, SkipBatches: 3,
			OnBatch: func(done int) { batches = append(batches, done) }, OnStep: func(i model.StepInfo) { steps = append(steps, i.Step) }})
		res := runFit(t, tr, seqs(4, 5, 6, m.Spec.Vocab)) // 3 batches an epoch
		assert.Equal(t, []int{4, 5, 6}, batches)
		assert.Equal(t, []int{3, 4, 5}, steps)
		assert.Equal(t, 3, res.Steps)
	})
	t.Run("counts examples and updates it had to skip", func(t *testing.T) {
		m := build(t, 1, true)
		ds := append(seqs(4, 1, 6, m.Spec.Vocab), badExample())
		tr := fit.New(m, nil, fit.Config{BatchExamples: 2})
		tr.Opt = nanNorm{tr.Opt}
		res := runFit(t, tr, ds)
		assert.Equal(t, 2, res.Skipped, "the bad example and the update that is not finite")
		assert.Zero(t, res.Steps)
	})
	t.Run("a cancelled run keeps no gradients", func(t *testing.T) {
		m := build(t, 1, true)
		ctx, cancel := context.WithCancel(context.Background())
		tr := fit.New(m, nil, fit.Config{OnBatch: func(int) { cancel() }})
		res, err := tr.Fit(ctx, seqs(4, 3, 6, m.Spec.Vocab))
		assert.ErrorIs(t, err, context.Canceled)
		assert.Equal(t, 1, res.Steps)
		loss, tokens := tr.Accumulated()
		assert.Zero(t, loss)
		assert.Zero(t, tokens)
	})
}
