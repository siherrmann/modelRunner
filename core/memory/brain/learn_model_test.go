package brain

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/core/learn/adapter"
	"github.com/siherrmann/gpuer/core/learn/gate"
	"github.com/siherrmann/modelrunner/core/memory/worker"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/modalities/llm/llmtest"
	"github.com/siherrmann/modelrunner/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The model-bound side of a learning cycle on the tiny Flint file: the template information, the training examples of a training set and the process hook.
func TestLearnModelInfoTrainExamplesAndExecTrainer(t *testing.T) {
	path, _ := llmtest.WriteTinyFlintGGUF(t, 5)
	mi, err := OpenModelInfo(path)
	require.NoError(t, err)
	require.NotEmpty(t, mi.FP)
	require.NotEmpty(t, mi.Arch)
	require.Contains(t, mi.Render("hello there"), "hello there")
	dec, err := ModelDecoder(path)
	require.NoError(t, err)
	require.NotNil(t, dec)

	set := &worker.TrainingSet{Examples: []worker.TrainExample{
		{Kind: worker.ExTool, Prompt: "list the go files", Answer: " ls *.go \n"},
		{Kind: worker.ExNextText, Prefix: "NOTES", Answer: "the unit continues here"},
		{Kind: worker.ExCloze, Answer: "bare text"},
	}}
	exs := TrainExamples(set, mi)
	require.Len(t, exs, 3)
	chat := exs[0].Segments
	require.Len(t, chat, 2)
	require.False(t, chat[0].Train, "the prompt is read, not trained")
	require.Contains(t, chat[0].Text, "list the go files")
	require.True(t, chat[1].Train)
	require.True(t, strings.HasPrefix(chat[1].Text, "ls *.go"), "the answer is trimmed: %q", chat[1].Text)
	require.Equal(t, []model.TrainSegment{{Text: "NOTES\n\n"}, {Text: "the unit continues here", Train: true}}, exs[1].Segments)
	require.Equal(t, []model.TrainSegment{{Text: "bare text", Train: true}}, exs[2].Segments)

	// the cycle hook: a process that succeeds and one that fails
	exe, err := os.Executable()
	require.NoError(t, err)
	require.NoError(t, ExecTrainer{Name: exe, Args: []string{"-test.run=^$", "-test.count=1"}}.Train(context.Background(), "alice"))
	require.Error(t, ExecTrainer{Name: exe, Args: []string{"-no-such-flag-{user}"}}.Train(context.Background(), "alice"))
}

func TestOpenModelInfo(t *testing.T) {
	t.Run("a missing file is an error", func(t *testing.T) {
		mi, err := OpenModelInfo(filepath.Join(t.TempDir(), "none.gguf"))
		assert.ErrorIs(t, err, os.ErrNotExist)
		assert.Nil(t, mi)
	})
	t.Run("a chat template ends its turns with its own tag", func(t *testing.T) {
		mi, err := OpenModelInfo(llmtest.WriteTinyQwen35GGUF(t, 4, 3))
		require.NoError(t, err)
		assert.Equal(t, "<|im_end|>", mi.EndTag)
		assert.Empty(t, mi.Suffix)
	})
	t.Run("flint answers behind a closed reasoning block", func(t *testing.T) {
		path, _ := llmtest.WriteTinyFlintGGUF(t, 5)
		mi, err := OpenModelInfo(path)
		require.NoError(t, err)
		assert.True(t, strings.HasSuffix(mi.Render("q"), "<think>\n\n</think>\n\n"))
	})
}

func TestModelDecoder(t *testing.T) {
	t.Run("decodes what the tokenizer of the model encoded", func(t *testing.T) {
		mr := tinyFlint(t)
		path, _ := llmtest.WriteTinyFlintGGUF(t, 5)
		dec, err := ModelDecoder(path)
		require.NoError(t, err)
		ids, err := plainTok{mr}.Encode("hello")
		require.NoError(t, err)
		s, err := dec(ids)
		require.NoError(t, err)
		want, err := mr.Tokenizer.Decode(ids)
		require.NoError(t, err)
		assert.Equal(t, want, s)
		assert.Contains(t, s, "hello")
	})
	t.Run("a file that is no model is an error", func(t *testing.T) {
		dir := t.TempDir()
		writeText(t, dir, "x.gguf", "not a model")
		_, err := ModelDecoder(filepath.Join(dir, "x.gguf"))
		assert.Error(t, err)
	})
}

func TestExecTrainer_Train(t *testing.T) {
	t.Run("a failed command reports the end of its output", func(t *testing.T) {
		exe, err := os.Executable()
		require.NoError(t, err)
		err = ExecTrainer{Name: exe, Args: []string{"-no-such-flag-{user}"}}.Train(context.Background(), "alice")
		require.Error(t, err)
		assert.LessOrEqual(t, len(err.Error()), len(exe)+500)
	})
	t.Run("a command that does not exist is an error", func(t *testing.T) {
		assert.Error(t, ExecTrainer{Name: filepath.Join(t.TempDir(), "none")}.Train(context.Background(), "alice"))
	})
}

func TestFitter_defaults(t *testing.T) {
	t.Run("fills only what is unset", func(t *testing.T) {
		f := &Fitter{Rank: 3}
		f.defaults()
		assert.Equal(t, &Fitter{Rank: 3, Epochs: 2, Batch: 4, MaxLen: 512, LR: 1e-4, Targets: "attn_q,attn_k,attn_v,attn_output"}, f)
	})
}

// tinyFitter trains the toy model for the user alice.
func tinyFitter(t *testing.T) *Fitter {
	t.Helper()
	path, _ := llmtest.WriteTinyFlintGGUF(t, 5)
	mi, err := OpenModelInfo(path)
	require.NoError(t, err)
	return &Fitter{Info: mi, Platform: gpuer.PLATFORM_CPU, Reg: emptyRegistry(t), PID: "user:alice", Work: filepath.Join(t.TempDir(), "work"), Rank: 2, Epochs: 1, Batch: 2, MaxLen: 64, LR: 1e-2}
}

// tinySet is a sealed training set whose examples continue "abc" with "hello".
func tinySet() *worker.TrainingSet {
	set := &worker.TrainingSet{}
	for i := 0; i < 8; i++ {
		set.Examples = append(set.Examples, worker.TrainExample{Kind: worker.ExCloze, Prefix: "abc", Answer: "hello"})
	}
	set.Seal()
	return set
}

func Test_openFineTuner(t *testing.T) {
	path, _ := llmtest.WriteTinyFlintGGUF(t, 5)
	t.Run("a work path that is a file is an error", func(t *testing.T) {
		dir := t.TempDir()
		writeText(t, dir, "work", "")
		_, _, err := openFineTuner(path, gpuer.PLATFORM_CPU, filepath.Join(dir, "work"))
		assert.Error(t, err)
	})
	t.Run("a log that cannot be written is an error", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.Mkdir(filepath.Join(dir, "train.log"), 0o750))
		_, _, err := openFineTuner(path, gpuer.PLATFORM_CPU, dir)
		assert.Error(t, err)
	})
	t.Run("a missing model is an error", func(t *testing.T) {
		_, _, err := openFineTuner(filepath.Join(t.TempDir(), "none.gguf"), gpuer.PLATFORM_CPU, t.TempDir())
		assert.Error(t, err)
	})
}

func TestFitter_Fit(t *testing.T) {
	t.Run("commits a candidate with its provenance", func(t *testing.T) {
		f, set := tinyFitter(t), tinySet()
		ck, err := f.Fit(context.Background(), set, nil, 7)
		require.NoError(t, err)
		man, err := f.Reg.Manifest(adapter.PrincipalRole("user:alice"), ck.ID)
		require.NoError(t, err)
		assert.Equal(t, adapter.StatusCandidate, man.Status)
		assert.Equal(t, uint64(7), man.Epoch)
		assert.Equal(t, set.Hash, man.TrainDataHash)
		assert.Equal(t, f.Info.FP, man.ModelFingerprint)
		assert.Equal(t, map[string]int{string(worker.ExCloze): 8}, man.Kinds)
		assert.Equal(t, 8, man.Train.Examples)
		assert.Empty(t, man.Parent)
		assert.FileExists(t, filepath.Join(f.Work, "train.log"))
		_, _, active := f.Reg.Active(adapter.PrincipalRole("user:alice"))
		assert.False(t, active, "nothing is promoted before the gate passed")
	})
	t.Run("continues from the previous version when asked", func(t *testing.T) {
		f := tinyFitter(t)
		prev, err := f.Fit(context.Background(), tinySet(), nil, 1)
		require.NoError(t, err)
		require.NoError(t, f.Reg.ActivateCheckpoint(adapter.PrincipalRole("user:alice"), prev.ID, "test"))
		f.Continue = true
		ck, err := f.Fit(context.Background(), tinySet(), &prev, 2)
		require.NoError(t, err)
		man, err := f.Reg.Manifest(adapter.PrincipalRole("user:alice"), ck.ID)
		require.NoError(t, err)
		assert.Equal(t, prev.ID, man.Parent)
		assert.Equal(t, map[string]string{"principal": prev.ID}, man.ParentVersions)
	})
	t.Run("an empty training set fails and names the log", func(t *testing.T) {
		f := tinyFitter(t)
		set := &worker.TrainingSet{}
		set.Seal()
		_, err := f.Fit(context.Background(), set, nil, 1)
		assert.ErrorContains(t, err, "train.log")
	})
	t.Run("a cancelled training commits nothing", func(t *testing.T) {
		f := tinyFitter(t)
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		ck, err := f.Fit(ctx, tinySet(), nil, 1)
		assert.ErrorIs(t, err, context.Canceled)
		assert.Empty(t, ck.ID)
	})
	t.Run("a model that is gone is an error", func(t *testing.T) {
		f := tinyFitter(t)
		f.Info.Path = filepath.Join(t.TempDir(), "none.gguf")
		_, err := f.Fit(context.Background(), tinySet(), nil, 1)
		assert.Error(t, err)
	})
	t.Run("a principal the registry refuses is an error", func(t *testing.T) {
		f := tinyFitter(t)
		f.Reg.PrincipalRoot = func(string) string { return "" }
		_, err := f.Fit(context.Background(), tinySet(), nil, 1)
		assert.Error(t, err)
	})
}

// tinyMeasurer measures the versions f commits; opens records the adapter rank of every runner it loaded.
func tinyMeasurer(t *testing.T, f *Fitter) (m *RunnerMeasurer, opens *[]int) {
	t.Helper()
	opens = &[]int{}
	m = &RunnerMeasurer{Info: f.Info, Platform: f.Platform, Reg: f.Reg, PID: f.PID, Work: t.TempDir(), MaxNew: 3, Open: func(rank int, targets []string, minLayer int) (*llm.ModelRunner, error) {
		*opens = append(*opens, rank)
		return llm.NewModelRunner(f.Info.Path, llm.RunnerOptions{Platform: gpuer.PLATFORM_CPU, KVQuant: "fp32", KVBudgetBytes: 64 << 20, KVCacheSeqs: 1, ContextLength: 1024,
			LoRARank: rank, LoRATargets: targets, LoRAMinLayer: minLayer})
	}}
	t.Cleanup(m.Close)
	return m, opens
}

func TestRunnerMeasurer_Cloze(t *testing.T) {
	fz := &worker.FrozenSet{Items: []worker.ClozeItem{{Prefix: "abc\n\n", Target: "hello"}}}
	t.Run("a trained version predicts what it was trained on better than the base", func(t *testing.T) {
		f := tinyFitter(t)
		f.Epochs, f.LR = 10, 5e-2
		ck, err := f.Fit(context.Background(), tinySet(), nil, 1)
		require.NoError(t, err)
		m, opens := tinyMeasurer(t, f)
		base, err := m.Cloze(context.Background(), fz, worker.StackBase)
		require.NoError(t, err)
		trained, err := m.Cloze(context.Background(), fz, worker.StackRef{Name: "cand", Version: ck.ID})
		require.NoError(t, err)
		require.Len(t, base.Loss, 1)
		require.Len(t, trained.Loss, 1)
		assert.Equal(t, base.Tokens, trained.Tokens)
		assert.Less(t, trained.Loss[0], base.Loss[0])
		again, err := m.Cloze(context.Background(), fz, worker.StackBase)
		require.NoError(t, err)
		assert.Equal(t, base, again, "the version leaves nothing behind in the trainer")
		assert.Empty(t, *opens, "scores need no loaded runner")
	})
	t.Run("a cancelled call is an error", func(t *testing.T) {
		m, _ := tinyMeasurer(t, tinyFitter(t))
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := m.Cloze(ctx, fz, worker.StackBase)
		assert.ErrorIs(t, err, context.Canceled)
	})
	t.Run("an unknown version is an error", func(t *testing.T) {
		m, _ := tinyMeasurer(t, tinyFitter(t))
		_, err := m.Cloze(context.Background(), fz, worker.StackRef{Name: "cand", Version: "none-such"})
		assert.Error(t, err)
	})
	t.Run("a model that is gone is an error", func(t *testing.T) {
		m, _ := tinyMeasurer(t, tinyFitter(t))
		m.Info = &ModelInfo{Path: filepath.Join(t.TempDir(), "none.gguf")}
		_, err := m.Cloze(context.Background(), fz, worker.StackBase)
		assert.Error(t, err)
	})
}

func TestRunnerMeasurer_Answer(t *testing.T) {
	ps := []worker.Prompt{{Question: "abc"}, {Excerpts: []string{"the harbour"}, Question: "where"}}
	t.Run("one runner serves the base and the versions", func(t *testing.T) {
		f := tinyFitter(t)
		ck, err := f.Fit(context.Background(), tinySet(), nil, 1)
		require.NoError(t, err)
		m, opens := tinyMeasurer(t, f)
		base, err := m.Answer(context.Background(), worker.StackBase, ps)
		require.NoError(t, err)
		assert.Len(t, base, 2)
		_, err = m.Answer(context.Background(), worker.StackRef{Name: "cand", Version: ck.ID}, ps)
		require.NoError(t, err)
		assert.Equal(t, 2, m.pipe.LoRARank())
		again, err := m.Answer(context.Background(), worker.StackBase, ps)
		require.NoError(t, err)
		assert.Equal(t, base, again, "the base answers without the adapter of the version")
		assert.Equal(t, []int{0, 2}, *opens, "loaded again only for the adapter pool")
	})
	t.Run("an unknown version is an error", func(t *testing.T) {
		m, _ := tinyMeasurer(t, tinyFitter(t))
		_, err := m.Answer(context.Background(), worker.StackRef{Name: "cand", Version: "none-such"}, ps)
		assert.Error(t, err)
	})
	t.Run("a measurer that cannot load a model says so", func(t *testing.T) {
		m, _ := tinyMeasurer(t, tinyFitter(t))
		m.Open = nil
		_, err := m.Answer(context.Background(), worker.StackBase, ps)
		assert.ErrorContains(t, err, "no way to load the model")
	})
	t.Run("a load failure is passed on", func(t *testing.T) {
		m, _ := tinyMeasurer(t, tinyFitter(t))
		m.Open = func(int, []string, int) (*llm.ModelRunner, error) { return nil, assert.AnError }
		_, err := m.Answer(context.Background(), worker.StackBase, ps)
		assert.ErrorIs(t, err, assert.AnError)
	})
	t.Run("a cancelled call returns the answers so far", func(t *testing.T) {
		m, _ := tinyMeasurer(t, tinyFitter(t))
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		out, err := m.Answer(ctx, worker.StackBase, ps)
		assert.ErrorIs(t, err, context.Canceled)
		assert.Empty(t, out)
	})
}

func TestRunnerMeasurer_Close(t *testing.T) {
	t.Run("frees the runner and the trainer, and the next call loads again", func(t *testing.T) {
		m, opens := tinyMeasurer(t, tinyFitter(t))
		ps := []worker.Prompt{{Question: "abc"}}
		first, err := m.Answer(context.Background(), worker.StackBase, ps)
		require.NoError(t, err)
		m.Close()
		assert.Nil(t, m.pipe)
		assert.Nil(t, m.ft)
		m.Close()
		second, err := m.Answer(context.Background(), worker.StackBase, ps)
		require.NoError(t, err)
		assert.Equal(t, first, second)
		assert.Len(t, *opens, 2)
	})
}

func Test_toScores(t *testing.T) {
	t.Run("the loss is per token and exact means every token", func(t *testing.T) {
		got := toScores([]model.ExampleScore{{Loss: 6, Tokens: 3, Correct: 3}, {Loss: 1, Tokens: 2, Correct: 1}, {}})
		assert.Equal(t, gate.ClozeScores{Loss: []float64{2, 0.5, 0}, Tokens: []float64{3, 2, 0}, Exact: []bool{true, false, false}}, got)
	})
}
