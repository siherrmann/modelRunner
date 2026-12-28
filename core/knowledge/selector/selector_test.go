package selector

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

func TestOpen(t *testing.T) {
	t.Run("NeedsModel", func(t *testing.T) {
		_, err := Open(Options{})
		require.Error(t, err)
	})
	t.Run("WithoutConfigNamesWhatToProvide", func(t *testing.T) {
		dir := t.TempDir()
		model := filepath.Join(dir, "m.gguf")
		require.NoError(t, os.WriteFile(model, []byte("x"), 0o644))
		_, err := Open(Options{Model: model})
		require.Error(t, err)
		assert.True(t, strings.Contains(err.Error(), "m.gguf.attn.json") && strings.Contains(err.Error(), "rheads.json"), err.Error())
	})
	t.Run("WithoutAnyConfigurationIsNotCalibrated", func(t *testing.T) {
		model := filepath.Join(t.TempDir(), "m.gguf")
		require.NoError(t, os.WriteFile(model, []byte("model"), 0o644))
		_, err := Open(Options{Model: model})
		require.Error(t, err)
		assert.True(t, errors.Is(err, ErrNotCalibrated))
		assert.Contains(t, err.Error(), ".attn.json")
		assert.Contains(t, err.Error(), ".rheads.json")
	})
	t.Run("SignatureOfMissingModel", func(t *testing.T) {
		c := cfg()
		c.Signature = "x"
		_, err := Open(Options{Model: filepath.Join(t.TempDir(), "missing.gguf"), Config: c})
		assert.ErrorIs(t, err, os.ErrNotExist)
	})
	t.Run("ConfigOfAnotherModel", func(t *testing.T) {
		model := filepath.Join(t.TempDir(), "m.gguf")
		require.NoError(t, os.WriteFile(model, []byte("model"), 0o644))
		c := cfg()
		c.Signature = "another"
		_, err := Open(Options{Model: model, Config: c})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "belongs to another model file")
	})
	t.Run("UnknownPlatform", func(t *testing.T) {
		_, err := Open(Options{Model: tinyModel(t), Platform: "no-such-platform", Config: tinyConfig()})
		require.Error(t, err)
	})
	t.Run("OwnRunnerWithoutBOS", func(t *testing.T) {
		s, err := Open(Options{Model: tinyModel(t), Platform: "cpu", KVBudgetBytes: 64 << 20, Config: tinyConfig()})
		require.NoError(t, err)
		assert.Empty(t, s.b.bos, "the toy tokenizer has no BOS token")
		assert.NoError(t, s.Close())
	})
	t.Run("BorrowedRunnerWithSignature", func(t *testing.T) {
		model := tinyModel(t)
		sig, err := llm.ModelFileSignature(model)
		require.NoError(t, err)
		c := tinyConfig()
		c.Signature = sig
		s, err := Open(Options{Model: model, Runner: tinyRunner(t, model), Config: c})
		require.NoError(t, err)
		assert.Equal(t, "Options.Config", s.ConfigFrom)
		assert.Same(t, c, s.Config())
		assert.NoError(t, s.Close())
	})
	t.Run("BorrowedRunnerWithoutBOSStaysOpen", func(t *testing.T) {
		model := tinyModel(t)
		mr := tinyRunner(t, model)
		mr.Tokenizer.SetBOS(-1)
		s, err := Open(Options{Model: model, Runner: mr, Config: tinyConfig()})
		require.NoError(t, err)
		assert.Empty(t, s.b.bos)
		require.NoError(t, s.Close())
		assert.NotNil(t, mr.Gpuer, "the runner belongs to the caller")
		_, err = mr.Tokenizer.Encode("abc", true, false)
		assert.NoError(t, err)
	})
}

func Test_newSelector(t *testing.T) {
	t.Run("Defaults", func(t *testing.T) {
		s, err := newSelector(fakeTok{}, &fakeDev{}, cfg(), Options{})
		require.NoError(t, err)
		assert.Equal(t, DefaultMaxCandidates, s.maxCands)
		assert.Equal(t, DefaultAtomCapTokens, s.b.capTokens)
	})
	t.Run("Given", func(t *testing.T) {
		s, err := newSelector(fakeTok{}, &fakeDev{}, cfg(), Options{MaxCandidates: 3, AtomCapTokens: 5})
		require.NoError(t, err)
		assert.Equal(t, 3, s.maxCands)
		assert.Equal(t, 5, s.b.capTokens)
	})
	t.Run("TokenizerError", func(t *testing.T) {
		_, err := newSelector(failTok{fail: "", failBOS: true}, &fakeDev{}, cfg(), Options{})
		assert.ErrorIs(t, err, errBoom)
	})
}

func TestSelector_Config(t *testing.T) {
	t.Run("TheConfigInUse", func(t *testing.T) {
		c := cfg()
		s, err := newSelector(fakeTok{}, &fakeDev{}, c, Options{})
		require.NoError(t, err)
		assert.Same(t, c, s.Config())
	})
}

func TestSelector_Close(t *testing.T) {
	t.Run("ClosesTheDevice", func(t *testing.T) {
		dev := &fakeDev{}
		s, err := newSelector(fakeTok{}, dev, cfg(), Options{})
		require.NoError(t, err)
		require.NoError(t, s.Close())
		assert.Equal(t, 1, dev.closed)
	})
}

func TestSelector_Select(t *testing.T) {
	t.Run("RanksAndKeepsTies", func(t *testing.T) {
		dev := &fakeDev{scores: []float32{0.1, 0.5, 0.5, 0.2}}
		s, err := newSelector(fakeTok{}, dev, cfg(), Options{})
		require.NoError(t, err)
		cands := []Candidate{{"a", "t1"}, {"b", "t2"}, {"c", "t3"}, {"d", "t4"}}
		res, err := s.Select(context.Background(), "question", cands, 3)
		require.NoError(t, err)
		require.Len(t, res, 3)
		assert.Equal(t, []string{"b", "c", "d"}, []string{res[0].ID, res[1].ID, res[2].ID}, "ties in input order")
		assert.Equal(t, []int{1, 2, 3}, []int{res[0].Index, res[1].Index, res[2].Index})
		assert.Equal(t, []int{1, 2, 3}, []int{res[0].Rank, res[1].Rank, res[2].Rank})
		assert.InDelta(t, 0.5, res[0].Weight, 1e-6)
		all, err := s.Select(context.Background(), "question", cands, 0)
		require.NoError(t, err)
		assert.Len(t, all, 4)
		all, err = s.Select(context.Background(), "question", cands, 9)
		require.NoError(t, err)
		assert.Len(t, all, 4, "k above the pool is the pool")
	})
	t.Run("PoolIsCut", func(t *testing.T) {
		dev := &fakeDev{scores: make([]float32, 2)}
		s, err := newSelector(fakeTok{}, dev, cfg(), Options{MaxCandidates: 2})
		require.NoError(t, err)
		res, err := s.Select(context.Background(), "q", []Candidate{{"a", "x"}, {"b", "y"}, {"c", "z"}}, 0)
		require.NoError(t, err)
		assert.Len(t, res, 2, "only the first MaxCandidates are measured and returned")
		assert.Equal(t, 2, dev.last.nBlocks)
	})
	t.Run("Errors", func(t *testing.T) {
		s, err := newSelector(fakeTok{}, &fakeDev{scores: []float32{1}}, cfg(), Options{})
		require.NoError(t, err)
		_, err = s.Select(context.Background(), "", []Candidate{{"a", "x"}}, 1)
		require.Error(t, err)
		_, err = s.Select(context.Background(), "q", nil, 1)
		require.Error(t, err)
		s2, err := newSelector(fakeTok{}, &fakeDev{scores: []float32{1}}, cfg(), Options{})
		require.NoError(t, err)
		_, err = s2.Select(context.Background(), "q", []Candidate{{"a", "x"}, {"b", "y"}}, 1)
		require.Error(t, err, "fewer scores than candidates")
	})
	t.Run("LayoutError", func(t *testing.T) {
		s, err := newSelector(fakeTok{}, &fakeDev{scores: []float32{1}}, cfg(), Options{})
		require.NoError(t, err)
		_, err = s.Select(context.Background(), "q", []Candidate{{"a", ""}}, 1)
		require.Error(t, err)
	})
	t.Run("DeviceError", func(t *testing.T) {
		s, err := newSelector(fakeTok{}, &fakeDev{err: errBoom}, cfg(), Options{})
		require.NoError(t, err)
		_, err = s.Select(context.Background(), "q", []Candidate{{"a", "x"}}, 1)
		assert.ErrorIs(t, err, errBoom)
	})
	t.Run("TinyModel", func(t *testing.T) {
		model := tinyModel(t)
		s, err := Open(Options{Model: model, Runner: tinyRunner(t, model), Config: tinyConfig()})
		require.NoError(t, err)
		defer s.Close()
		res, err := s.Select(context.Background(), "abc def", tinyCandidates, 0)
		require.NoError(t, err)
		require.Len(t, res, 2)
		assert.ElementsMatch(t, []string{"1", "2"}, []string{res[0].ID, res[1].ID})
		assert.Equal(t, 1, res[0].Rank)
		assert.GreaterOrEqual(t, res[0].Weight, res[1].Weight)
		again, err := s.Select(context.Background(), "abc def", tinyCandidates, 0)
		require.NoError(t, err)
		require.Len(t, again, 2)
		for i := range res {
			assert.Equal(t, res[i].ID, again[i].ID, "the same order again")
			assert.InDelta(t, res[i].Weight, again[i].Weight, 1e-4)
		}
	})
}

func Test_runnerDevice_Close(t *testing.T) {
	t.Run("BorrowedIsNotClosed", func(t *testing.T) {
		mr := tinyRunner(t, tinyModel(t))
		require.NoError(t, runnerDevice{mr: mr}.Close())
		_, err := mr.Tokenizer.Encode("abc", true, false)
		assert.NoError(t, err)
	})
	t.Run("OwnIsClosed", func(t *testing.T) {
		mr, err := llm.NewModelRunner(tinyModel(t), llm.RunnerOptions{KVBudgetBytes: 64 << 20})
		require.NoError(t, err)
		assert.NoError(t, runnerDevice{mr: mr, own: true}.Close())
	})
}

func Test_runnerDevice_measure(t *testing.T) {
	model := tinyModel(t)
	mr := tinyRunner(t, model)
	b, err := newBuilder(mr.Tokenizer, DefaultAtomCapTokens)
	require.NoError(t, err)
	l, err := b.layout("abc def", tinyCandidates)
	require.NoError(t, err)
	dev := runnerDevice{mr: mr}
	t.Run("ScoresPerBlock", func(t *testing.T) {
		red, err := dev.measure(context.Background(), l, tinyConfig())
		require.NoError(t, err)
		require.GreaterOrEqual(t, len(red), 2)
	})
	t.Run("LastRowsGroup", func(t *testing.T) {
		c := tinyConfig()
		c.Group, c.NLast, c.Renorm = 1, 2, true
		red, err := dev.measure(context.Background(), l, c)
		require.NoError(t, err)
		require.GreaterOrEqual(t, len(red), 2)
	})
	t.Run("ConfigOfAnotherModel", func(t *testing.T) {
		_, err := dev.measure(context.Background(), l, cfg())
		require.Error(t, err)
		assert.Contains(t, err.Error(), "config of another model")
	})
	t.Run("RowsOutsideThePrefill", func(t *testing.T) {
		bad := *l
		bad.qEnd = len(l.tokens) + 5
		_, err := dev.measure(context.Background(), &bad, tinyConfig())
		require.Error(t, err)
	})
}
