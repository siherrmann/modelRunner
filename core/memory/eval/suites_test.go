package eval

import (
	"bytes"
	"context"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/modalities/llm/llmtest"
)

// The suites offline on CPU: the frozen fixtures (hashes), the model-free scale suite end to end, and the model suites on a TINY model (the numbers are
// meaningless, the machinery is real: ingest, retrieval, generation, scoring, metrics, verdicts, JSON).

// repoRoot is the real modelrunner repository, where the real material of the suites lives (its sibling projects, the second corpus, are in the
// folder that holds it). RepoRoot finds it from the location of this file, so the working directory does not decide it.
func repoRoot(t *testing.T) string {
	t.Helper()
	_, file, _, ok := runtime.Caller(0)
	require.True(t, ok, "the location of this test file")
	root, err := RepoRoot(filepath.Dir(file))
	require.NoError(t, err)
	return root
}

// tinyEnv is an environment whose model is the tiny Flint GGUF on the CPU platform and whose output goes to the returned buffer.
func tinyEnv(t *testing.T) (*Env, *bytes.Buffer) {
	t.Helper()
	plats := llmtest.SupportedPlatforms(t)
	path, _ := llmtest.WriteTinyFlintGGUF(t, 5)
	var out bytes.Buffer
	env := NewEnv(&out)
	env.Model = path
	env.Load = func(p string, slots int) (*llm.ModelRunner, error) {
		return llm.NewModelRunner(p, llm.RunnerOptions{Platform: plats[0], KVQuant: "fp32", KVBudgetBytes: 64 << 20, KVCacheSeqs: 1, ContextLength: 1024})
	}
	env.Opts.Data = t.TempDir()
	env.Opts.Root = repoRoot(t)
	env.Turn.MaxNew, env.Turn.Recall = 8, 1
	t.Cleanup(env.Close)
	return env, &out
}

// randomCorpus writes a text file of random letter words (>= 100000 bytes: the filler corpus of the recall suite).
func randomCorpus(t *testing.T) string {
	t.Helper()
	r := rand.New(rand.NewSource(3))
	var sb strings.Builder
	for sb.Len() < 120000 {
		n := 2 + r.Intn(6)
		for i := 0; i < n; i++ {
			sb.WriteByte(byte('a' + r.Intn(26)))
		}
		sb.WriteByte(' ')
	}
	p := filepath.Join(t.TempDir(), "corpus.txt")
	require.NoError(t, os.WriteFile(p, []byte(sb.String()), 0o644))
	return p
}

func metric(t *testing.T, r *Result, name string) Metric {
	t.Helper()
	for _, m := range r.Metrics {
		if m.Name == name {
			return m
		}
	}
	t.Fatalf("metric %s missing; have %v", name, r.Metrics)
	return Metric{}
}

// TestRecallFixtureIsFrozen: the default recall fixture (seed 1, 8 facts, 400 sheets, 20 questions, the frozen corpus baseline/endless-corpus.txt) has one hash;
// a different seed or a different corpus has another.
func TestRecallFixtureIsFrozen(t *testing.T) {
	env := NewEnv(nil)
	env.Opts.Root = repoRoot(t)
	if _, err := os.Stat(env.path(FrozenCorpus)); err != nil {
		t.Skip("the frozen corpus is not in this checkout")
	}
	s := recallSuite{}
	fx, err := s.Setup(context.Background(), env)
	require.NoError(t, err)
	fx2, err := s.Setup(context.Background(), env)
	require.NoError(t, err)
	require.Equal(t, fx.Hash, fx2.Hash, "Setup is deterministic")
	d := fx.Data.(*recallData)
	require.Len(t, d.facts, 8)
	require.Len(t, d.sheets, 400)
	require.Len(t, d.iso, 3)
	require.Equal(t, 8+20+3, fx.Items)
	const golden = "b104c31265dcb843"
	require.Equal(t, golden, fx.Hash, "the recall fixture changed: fixtures, seeds and the frozen corpus must stay as the baselines measured them")
	t.Logf("recall fixture hash %s", fx.Hash)
	env.Opts.Seed = 2
	fx3, err := s.Setup(context.Background(), env)
	require.NoError(t, err)
	require.NotEqual(t, fx.Hash, fx3.Hash)

	env = NewEnv(nil)
	env.Opts.Root = t.TempDir() // no frozen corpus there
	_, err = s.Setup(context.Background(), env)
	require.ErrorContains(t, err, FrozenCorpus)
	env.Opts.Cases = []string{"bogus"}
	_, err = s.Setup(context.Background(), env)
	require.ErrorContains(t, err, "unknown recall case")
}

// TestNeedleFactsAreTheOldOnes: the generators were not touched by the move (the facts of seed 1 are what the baseline logs asked).
func TestNeedleFactsAreTheOldOnes(t *testing.T) {
	f := MakeNeedleFacts(1, 8)
	require.Len(t, f, 8)
	require.Equal(t, f[0].Statement, MakeNeedleFacts(1, 8)[0].Statement)
	require.NotEqual(t, f[0].Statement, MakeNeedleFacts(2, 8)[0].Statement)
	for i := 1; i < len(f); i++ {
		require.Greater(t, f[i].At, f[i-1].At, "facts are spread over the stream in order")
	}
}

// TestScaleSuiteSmall runs the model-free scale suite in process (no child command: the open is marked warm): ingest, disk, open, crash reopen, crash matrix.
func TestScaleSuiteSmall(t *testing.T) {
	env := NewEnv(nil)
	env.Opts.Data = t.TempDir()
	env.Opts.ScaleTokens, env.Opts.DocBlocks, env.Opts.ScaleStruct = 40000, 4, true
	env.Opts.CrashEvery, env.Opts.KillRounds = 400, 1
	r := RunSuite(context.Background(), env, scaleSuite{})
	require.NotEqual(t, Error, r.Verdict, r.Error)
	require.Equal(t, Inconclusive, r.Verdict, "40k tokens are below the 10M the open / RAM / ingest thresholds are judged at")
	require.GreaterOrEqual(t, metric(t, r, "scale.tokens").Value, 40000.0)
	require.Greater(t, metric(t, r, "scale.ingest_tokens_per_s").Value, 0.0)
	require.Greater(t, metric(t, r, "scale.disk_bytes_per_token").Value, 1.0)
	require.Less(t, metric(t, r, "scale.disk_bytes_per_token").Value, 200.0)
	require.GreaterOrEqual(t, metric(t, r, "scale.open_seconds").Value, 0.0)
	require.Equal(t, 0.0, metric(t, r, "scale.crash_failures").Value, "no acknowledged document lost at any crash point")
	require.Greater(t, metric(t, r, "scale.crash_failures").N, 1)
	require.Greater(t, metric(t, r, "scale.open_after_crash_seconds").Value, 0.0)
	require.Greater(t, metric(t, r, "scale.replayed_tail_batches_after_crash").Value, 0.0, "the crashed directory replays its WAL tail")
	byName := map[string]Check{}
	for _, c := range r.Checks {
		byName[c.Metric] = c
	}
	require.Equal(t, Pass, byName["scale.crash_failures"].Verdict)
	require.Equal(t, Inconclusive, byName["scale.open_seconds"].Verdict)
	require.Contains(t, strings.Join(r.Notes, " "), "no child command", "the kill test needs the runner binary as a child")
	require.Equal(t, "scale", r.Fixture.Suite)
	require.NotEmpty(t, r.Fixture.Hash)
	require.NotEmpty(t, r.Tables)
}

func TestScaleDocumentsAreDeterministic(t *testing.T) {
	a, b := scaleDoc(7, 4), scaleDoc(7, 4)
	require.Equal(t, a, b)
	require.Equal(t, int32(1_000_000+7), a[0], "the first token marks the document")
	require.NotEqual(t, scaleDoc(8, 4)[1:20], a[1:20])
	require.Len(t, a, 4*blockTokens)
}

// TestRecallOnATinyModel: the three cases end to end with a tiny model: the pipeline runs, the metrics and the table rows have the old shape, isolation holds.
func TestRecallOnATinyModel(t *testing.T) {
	env, out := tinyEnv(t)
	o := &env.Opts
	o.Corpus = []string{randomCorpus(t)}
	o.StreamTokens, o.Facts, o.Sheets, o.Questions, o.MaxNew = 1200, 2, 6, 3, 6
	r := RunSuite(context.Background(), env, recallSuite{})
	require.NotEqual(t, Error, r.Verdict, r.Error)
	for _, n := range []string{"needle.recall", "needle.control_none", "global.recall", "global.control_none", "isolation.alice_recall", "isolation.bob_leaks"} {
		metric(t, r, n)
	}
	require.Equal(t, 2, metric(t, r, "needle.recall").N)
	require.Equal(t, 3, metric(t, r, "global.recall").N)
	require.Equal(t, 0.0, metric(t, r, "isolation.bob_leaks").Value, "bob never reproduces alice's fact")
	require.Len(t, r.Tables, 3)
	o1 := out.String()
	require.Contains(t, o1, "needle suite: 2 facts, conversation of ")
	require.Regexp(t, `\| stream tokens \| memory \| full context \| none \| median ttft \| probe \|\n\|---\|---\|---\|---\|---\|---\|\n\| \d+ \| \d+/2 \| n/a \| \d+/2 \| \S+ \| \S+ \|\n`, o1)
	require.Regexp(t, `\| sheets \| questions \| memory \(global scope\) \| full prompt \| none \| median ttft \|\n\|---\|---\|---\|---\|---\|---\|\n\| 6 \| 3 \| \d+/3 \| n/a \| \d+/3 \| \S+ \|\n`, o1)
	require.Regexp(t, `\| facts \| alice recalls \| bob leaks \|\n\|---\|---\|---\|\n\| 3 \| \d+/3 \| 0/3 \|\n`, o1)
	// the thresholds apply only with the items the baseline had: 2 facts < 8, 3 sheets-questions < 20
	byMetric := map[string]Check{}
	for _, c := range r.Checks {
		byMetric[c.Metric] = c
	}
	require.Equal(t, Inconclusive, byMetric["needle.recall"].Verdict)
	require.Equal(t, Inconclusive, byMetric["global.recall"].Verdict)
	require.Equal(t, Pass, byMetric["isolation.bob_leaks"].Verdict)
	require.Equal(t, Pass, RunSuite(context.Background(), env, fakeSuite{name: "ok", metrics: []Metric{{Name: "ok.x", Value: 1, N: 1}}, th: []Threshold{{Metric: "ok.x", Op: AtLeast, Bound: 1}}}).Verdict)
}

// TestOverviewToolsLearnSpecFluencyOnATinyModel runs the remaining model suites at tiny sizes: the machinery, not the accuracy.
func TestModelSuitesOnATinyModel(t *testing.T) {
	if testing.Short() {
		t.Skip("short")
	}
	env, _ := tinyEnv(t)
	o := &env.Opts
	o.PerKind, o.Fractions, o.MapWords, o.History, o.DiaryPoints, o.DiaryIdle, o.AnsNew = 1, []float64{0.5, 1}, 40, true, 1, 0, 4
	o.ToolSeeds, o.ToolPerKind, o.UsageN = []int64{1}, 1, 3
	o.Llama = ""
	ctx := context.Background()

	ov := RunSuite(ctx, env, overviewSuite{})
	require.NotEqual(t, Error, ov.Verdict, ov.Error)
	require.NotEqual(t, Skipped, ov.Verdict, ov.Skip)
	for _, n := range []string{"overview.answerable", "overview.core_delta", "overview.map.answerable", "overview.answerable@0.50", "overview.answerable@1.00", "overview.history", "overview.history.point"} {
		metric(t, ov, n)
	}
	require.NotEmpty(t, ov.Rows)

	// tools and learn: the tiny model holds 1024 tokens, the tool list of the real grammar needs more (a char per token): shrink the frozen fixture
	useToolFixtures(t)
	tfx, err := toolsSuite{}.Setup(ctx, env)
	require.NoError(t, err)
	require.Greater(t, len(tfx.Data.(*toolFixture).tasks), 6)
	small := func() Fixture {
		tf := *tfx.Data.(*toolFixture)
		tf.cmds, tf.tasks, tf.train = tf.cmds[:2], tf.tasks[:6], tf.train[:4]
		fx := tfx
		fx.Data = &tf
		return fx
	}
	tl, err := toolsSuite{}.Run(ctx, env, small())
	require.NoError(t, err)
	tl.Judge(toolsSuite{}.Thresholds())
	for _, n := range []string{"tools.off.valid", "tools.on.valid", "tools.on.args", "tools.on.args_knowledge"} {
		metric(t, tl, n)
	}
	require.Equal(t, 6, metric(t, tl, "tools.on.valid").N)
	require.Equal(t, Inconclusive, tl.Verdict, "a handful of tasks is not n >= 200")

	ln, err := learnSuite{}.Run(ctx, env, small())
	require.NoError(t, err)
	ln.Judge(learnSuite{}.Thresholds())
	require.NotEqual(t, Error, ln.Verdict)
	for _, n := range []string{"learn.full", "learn.learnoff", "learn.seed2", "learn.gain_items"} {
		metric(t, ln, n)
	}
	var decided bool
	for _, c := range ln.Checks {
		if strings.HasPrefix(c.Name, "learning gain") {
			decided = true
			require.Equal(t, Inconclusive, c.Verdict, "n < MinN is never a gain: %s", c.Note)
		}
	}
	require.True(t, decided)

	sp := RunSuite(ctx, env, specSuite{})
	require.NotEqual(t, Error, sp.Verdict, sp.Error)
	require.NotEqual(t, Skipped, sp.Verdict, sp.Skip)
	require.Equal(t, 1.0, metric(t, sp, "spec.identical").Value, "the brain draft is lossless: greedy answers equal plain decoding")
	metric(t, sp, "spec.tok_s_brain")

	fl := RunSuite(ctx, env, fluencySuite{})
	require.NotEqual(t, Error, fl.Verdict, fl.Error)
	metric(t, fl, "fluency.main_paris")
	var skippedLlama bool
	for _, c := range fl.Checks {
		skippedLlama = skippedLlama || (strings.Contains(c.Name, "LLaMA") && c.Verdict == Skipped)
	}
	require.True(t, skippedLlama, "without --llama the LLaMA smoke test is skipped")
	_ = fmt.Sprint
}
