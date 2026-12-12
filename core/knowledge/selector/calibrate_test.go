package selector

import (
	"context"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// smallCalibration is a calibration that fits the toy checkpoint: few probes of few short blocks.
var smallCalibration = CalibrateOptions{Probes: 4, Validate: 1, Blocks: 3, AtomCapTokens: 16}

func TestNewCalibrator(t *testing.T) {
	t.Run("NeedsRunner", func(t *testing.T) {
		_, err := NewCalibrator(nil, "m.gguf", testSamples(10), CalibrateOptions{})
		require.Error(t, err)
	})
	t.Run("TinyModel", func(t *testing.T) {
		model := tinyModel(t)
		c, err := NewCalibrator(tinyRunner(t, model), model, testSamples(10), smallCalibration)
		require.NoError(t, err)
		assert.Equal(t, 4, c.Total())
		assert.Equal(t, 3, c.nTrain)
	})
}

func Test_newCalibrator(t *testing.T) {
	t.Run("Defaults", func(t *testing.T) {
		c, err := newCalibrator(fakeTok{}, &oracleDev{}, &fakeProfiler{}, "m.gguf", testSamples(30), CalibrateOptions{})
		require.NoError(t, err)
		assert.Equal(t, DefaultProbes, c.Total())
		assert.Equal(t, DefaultBlocks, c.opt.Blocks)
		assert.Equal(t, DefaultValidate, c.opt.Validate)
		assert.Equal(t, defaultKinds, c.opt.Kinds)
		assert.Equal(t, int64(1), c.opt.Seed)
		assert.Equal(t, DefaultAtomCapTokens, c.b.capTokens)
	})
	t.Run("NoValidation", func(t *testing.T) {
		c, err := newCalibrator(fakeTok{}, &oracleDev{}, &fakeProfiler{}, "m.gguf", testSamples(30), CalibrateOptions{Probes: 4, Validate: -1, Blocks: 3})
		require.NoError(t, err)
		assert.Equal(t, 4, c.nTrain)
	})
	t.Run("TooManyValidationProbes", func(t *testing.T) {
		_, err := newCalibrator(fakeTok{}, &oracleDev{}, &fakeProfiler{}, "m.gguf", testSamples(30), CalibrateOptions{Probes: 4, Validate: 4})
		require.Error(t, err)
	})
	t.Run("UnknownKind", func(t *testing.T) {
		_, err := newCalibrator(fakeTok{}, &oracleDev{}, &fakeProfiler{}, "m.gguf", testSamples(30), CalibrateOptions{Kinds: []string{"guess"}})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "guess")
	})
	t.Run("TokenizerError", func(t *testing.T) {
		_, err := newCalibrator(failTok{fail: "", failBOS: true}, &oracleDev{}, &fakeProfiler{}, "m.gguf", testSamples(30), CalibrateOptions{})
		assert.ErrorIs(t, err, errBoom)
	})
	t.Run("TooFewSamples", func(t *testing.T) {
		_, err := newCalibrator(fakeTok{}, &oracleDev{}, &fakeProfiler{}, "m.gguf", testSamples(2), CalibrateOptions{})
		assert.ErrorIs(t, err, ErrTooFewSamples)
	})
}

func TestCalibrator_Total(t *testing.T) {
	t.Run("Probes", func(t *testing.T) {
		c, err := newCalibrator(fakeTok{}, &oracleDev{}, &fakeProfiler{}, "m.gguf", testSamples(30), CalibrateOptions{Probes: 12, Blocks: 6})
		require.NoError(t, err)
		assert.Equal(t, 12, c.Total())
	})
}

func TestCalibrator_Done(t *testing.T) {
	t.Run("CountsSteps", func(t *testing.T) {
		c, err := newCalibrator(fakeTok{}, &oracleDev{}, &fakeProfiler{}, "m.gguf", testSamples(30), CalibrateOptions{Probes: 4, Blocks: 3})
		require.NoError(t, err)
		assert.Equal(t, 0, c.Done())
		_, err = c.Step(context.Background())
		require.NoError(t, err)
		assert.Equal(t, 1, c.Done())
	})
}

func TestCalibrator_Step(t *testing.T) {
	t.Run("ChoosesHeadsOnTrainingProbesAndChecksOnTheRest", func(t *testing.T) {
		dir := t.TempDir()
		model := filepath.Join(dir, "m.gguf")
		require.NoError(t, os.WriteFile(model, []byte("model"), 0o644))
		fp, dev := &fakeProfiler{}, &oracleDev{}
		c, err := newCalibrator(fakeTok{}, dev, fp, model, testSamples(30), CalibrateOptions{Probes: 12, Validate: 4, Blocks: 6, TopK: 1})
		require.NoError(t, err)
		assert.Equal(t, 12, c.Total())
		var done bool
		for !done {
			done, err = c.Step(context.Background())
			require.NoError(t, err)
		}
		assert.Len(t, fp.probes, 8, "the first Probes-Validate probes choose the heads")
		assert.Equal(t, 4, dev.calls, "the last ones run the production selection")
		for _, p := range fp.probes {
			assert.Equal(t, 6, p.NBlocks)
			assert.Less(t, p.Target, 6)
			assert.Less(t, p.QStart, p.QEnd)
		}
		p, cfg, err := c.Finish()
		require.NoError(t, err)
		require.NotNil(t, p.Validation)
		assert.Equal(t, 4, p.Validation.Probes)
		assert.Equal(t, 6, p.Validation.Blocks)
		assert.Contains(t, p.Source, "8 for the heads, 4 to check")
		assert.Equal(t, float32(1), cfg.Weight[0][2], "the single best head is the only one of the four kept at TopK 1")
	})
	t.Run("AfterTheEnd", func(t *testing.T) {
		c, err := newCalibrator(fakeTok{}, &oracleDev{}, &fakeProfiler{}, "m.gguf", testSamples(30), CalibrateOptions{Probes: 4, Validate: -1, Blocks: 3})
		require.NoError(t, err)
		c.step = c.Total()
		done, err := c.Step(context.Background())
		require.NoError(t, err)
		assert.True(t, done)
	})
	t.Run("LogsProgress", func(t *testing.T) {
		var lines []string
		o := CalibrateOptions{Probes: 10, Validate: -1, Blocks: 3, Logf: func(f string, a ...any) { lines = append(lines, f) }}
		c, err := newCalibrator(fakeTok{}, &oracleDev{}, &fakeProfiler{}, "m.gguf", testSamples(30), o)
		require.NoError(t, err)
		for done := false; !done; {
			done, err = c.Step(context.Background())
			require.NoError(t, err)
		}
		assert.Len(t, lines, 1)
	})
	t.Run("LayoutError", func(t *testing.T) {
		c, err := newCalibrator(fakeTok{}, &oracleDev{}, &fakeProfiler{}, "m.gguf", testSamples(30), CalibrateOptions{Probes: 4, Blocks: 3})
		require.NoError(t, err)
		c.plans[0].cands[0].Text = ""
		_, err = c.Step(context.Background())
		require.Error(t, err)
	})
	t.Run("ProfilerError", func(t *testing.T) {
		c, err := newCalibrator(fakeTok{}, &oracleDev{}, &fakeProfiler{addErr: errBoom}, "m.gguf", testSamples(30), CalibrateOptions{Probes: 4, Blocks: 3})
		require.NoError(t, err)
		_, err = c.Step(context.Background())
		assert.ErrorIs(t, err, errBoom)
	})
	t.Run("ChooseHeadsError", func(t *testing.T) {
		c, err := newCalibrator(fakeTok{}, &oracleDev{}, &fakeProfiler{profErr: errBoom}, "m.gguf", testSamples(30), CalibrateOptions{Probes: 2, Validate: 1, Blocks: 3})
		require.NoError(t, err)
		_, err = c.Step(context.Background())
		require.NoError(t, err)
		_, err = c.Step(context.Background())
		assert.ErrorIs(t, err, errBoom)
	})
	t.Run("DeviceError", func(t *testing.T) {
		c, err := newCalibrator(fakeTok{}, &oracleDev{err: errBoom}, &fakeProfiler{}, "m.gguf", testSamples(30), CalibrateOptions{Probes: 2, Validate: 1, Blocks: 3})
		require.NoError(t, err)
		_, err = c.Step(context.Background())
		require.NoError(t, err)
		_, err = c.Step(context.Background())
		assert.ErrorIs(t, err, errBoom)
		assert.Contains(t, err.Error(), "validation probe 0")
	})
	t.Run("TooFewScores", func(t *testing.T) {
		c, err := newCalibrator(fakeTok{}, &oracleDev{short: true}, &fakeProfiler{}, "m.gguf", testSamples(30), CalibrateOptions{Probes: 2, Validate: 1, Blocks: 3})
		require.NoError(t, err)
		_, err = c.Step(context.Background())
		require.NoError(t, err)
		_, err = c.Step(context.Background())
		require.Error(t, err)
		assert.Contains(t, err.Error(), "block scores")
	})
}

func TestCalibrator_selectOptions(t *testing.T) {
	t.Run("Defaults", func(t *testing.T) {
		assert.Equal(t, ProfileSelectOptions, (&Calibrator{}).selectOptions())
	})
	t.Run("Given", func(t *testing.T) {
		so := (&Calibrator{opt: CalibrateOptions{TopK: 3, PerLayer: true}}).selectOptions()
		assert.Equal(t, 3, so.TopK)
		assert.True(t, so.PerLayer)
	})
}

func TestCalibrator_chooseHeads(t *testing.T) {
	t.Run("ProfileAndConfig", func(t *testing.T) {
		c := &Calibrator{prof: &fakeProfiler{}}
		require.NoError(t, c.chooseHeads())
		assert.NotNil(t, c.profile)
		assert.NotNil(t, c.cfg)
	})
	t.Run("ProfileError", func(t *testing.T) {
		assert.ErrorIs(t, (&Calibrator{prof: &fakeProfiler{profErr: errBoom}}).chooseHeads(), errBoom)
	})
	t.Run("NoHead", func(t *testing.T) {
		require.Error(t, (&Calibrator{prof: &fakeProfiler{unsupported: true}}).chooseHeads())
	})
}

func TestCalibrator_Finish(t *testing.T) {
	t.Run("BeforeTheEndIsAnError", func(t *testing.T) {
		c, err := newCalibrator(fakeTok{}, &oracleDev{}, &fakeProfiler{}, "m.gguf", testSamples(30), CalibrateOptions{Probes: 8, Blocks: 6})
		require.NoError(t, err)
		_, _, err = c.Finish()
		assert.Error(t, err)
	})
	t.Run("WithoutValidation", func(t *testing.T) {
		c, err := newCalibrator(fakeTok{}, &oracleDev{}, &fakeProfiler{}, "m.gguf", testSamples(30), CalibrateOptions{Probes: 3, Validate: -1, Blocks: 3})
		require.NoError(t, err)
		for done := false; !done; {
			done, err = c.Step(context.Background())
			require.NoError(t, err)
		}
		p, cfg, err := c.Finish()
		require.NoError(t, err)
		assert.Nil(t, p.Validation)
		assert.NotNil(t, cfg)
	})
	t.Run("ChooseHeadsError", func(t *testing.T) {
		c, err := newCalibrator(fakeTok{}, &oracleDev{}, &fakeProfiler{profErr: errBoom}, "m.gguf", testSamples(30), CalibrateOptions{Probes: 3, Validate: -1, Blocks: 3})
		require.NoError(t, err)
		c.step = c.Total()
		_, _, err = c.Finish()
		assert.ErrorIs(t, err, errBoom)
	})
}

func TestStoreProfile(t *testing.T) {
	t.Run("NextToTheModel", func(t *testing.T) {
		model := modelFile(t)
		writeProfile(t, model, &fakeProfiler{})
		p, err := llm.LoadHeadProfile(model, nil)
		require.NoError(t, err)
		assert.Equal(t, 4, p.NLast)
	})
	t.Run("MissingDirectory", func(t *testing.T) {
		p, err := (&fakeProfiler{}).Profile()
		require.NoError(t, err)
		require.Error(t, StoreProfile(filepath.Join(t.TempDir(), "no", "m.gguf"), p))
	})
}

func TestCalibrate(t *testing.T) {
	t.Run("NeedsRunner", func(t *testing.T) {
		_, err := Calibrate(context.Background(), nil, "m.gguf", testSamples(10), CalibrateOptions{})
		require.Error(t, err)
	})
	t.Run("TinyModelThenOpen", func(t *testing.T) {
		model := tinyModel(t)
		mr := tinyRunner(t, model)
		p, err := Calibrate(context.Background(), mr, model, testSamples(10), smallCalibration)
		require.NoError(t, err)
		require.NotNil(t, p.Validation)
		assert.Equal(t, 1, p.Validation.Probes)
		_, err = os.Stat(llm.HeadProfilePath(model))
		require.NoError(t, err, "the profile is stored next to the model")
		s, err := Open(Options{Model: model, Runner: mr})
		require.NoError(t, err, "the stored profile gives the selection")
		defer s.Close()
		assert.Equal(t, llm.HeadProfilePath(model), s.ConfigFrom)
		res, err := s.Select(context.Background(), "abc def", tinyCandidates, 1)
		require.NoError(t, err)
		assert.Len(t, res, 1)
	})
	t.Run("StepError", func(t *testing.T) {
		model := tinyModel(t)
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := Calibrate(ctx, tinyRunner(t, model), model, testSamples(10), smallCalibration)
		require.Error(t, err)
	})
	t.Run("StoreError", func(t *testing.T) {
		model := tinyModel(t)
		mr := tinyRunner(t, model)
		require.NoError(t, os.MkdirAll(llm.HeadProfilePath(model)+".tmp", 0o755))
		_, err := Calibrate(context.Background(), mr, model, testSamples(10), smallCalibration)
		require.Error(t, err)
	})
}

func TestConfigFromProfile(t *testing.T) {
	t.Run("WeightsTheBestHeads", func(t *testing.T) {
		p, _ := (&fakeProfiler{}).Profile()
		cfg, err := ConfigFromProfile(p, llm.SelectOptions{TopK: 2})
		require.NoError(t, err)
		assert.Equal(t, []float32{0, 0.5, 0.5, 0}, cfg.Weight[0], "heads 2 (MRR 0.9) and 1 (0.3) carry the weight")
		assert.Equal(t, 1, cfg.Group)
		assert.Equal(t, 4, cfg.NLast)
	})
	t.Run("NoHead", func(t *testing.T) {
		p, _ := (&fakeProfiler{unsupported: true}).Profile()
		_, err := ConfigFromProfile(p, llm.SelectOptions{})
		require.Error(t, err)
	})
}

func Test_planProbes(t *testing.T) {
	t.Run("IsDeterministicAndHasEveryKind", func(t *testing.T) {
		o := CalibrateOptions{Probes: 12, Blocks: 6, Kinds: []string{KindCopy, KindTitle, KindHidden}, Seed: 7}
		a, err := planProbes(testSamples(30), o)
		require.NoError(t, err)
		b, err := planProbes(testSamples(30), o)
		require.NoError(t, err)
		require.Len(t, a, 12)
		assert.Equal(t, a, b, "same samples and seed, same probes")
		kinds := map[string]int{}
		for _, p := range a {
			kinds[p.kind]++
			require.Len(t, p.cands, 6)
			target := p.cands[p.target].Text
			switch p.kind {
			case KindCopy:
				assert.Contains(t, target, p.query, "a copy question is a verbatim run of the target")
				assert.Len(t, strings.Fields(p.query), copyWords)
			case KindTitle:
				assert.Contains(t, target, p.query, "the heading stands in the label line")
			case KindHidden:
				assert.NotContains(t, target, p.query, "the hidden target does not contain its heading")
			}
			for j, c := range p.cands {
				if j != p.target {
					assert.NotContains(t, strings.ToLower(c.Text), strings.ToLower(p.query), "no other block contains the question")
				}
			}
		}
		assert.Equal(t, map[string]int{KindCopy: 4, KindTitle: 4, KindHidden: 4}, kinds)
		c, err := planProbes(testSamples(30), CalibrateOptions{Probes: 12, Blocks: 6, Seed: 8})
		require.NoError(t, err)
		assert.NotEqual(t, a, c, "another seed, other probes")
	})
	t.Run("NeedsEnoughDistinctPassages", func(t *testing.T) {
		s := testSamples(5)
		s = append(s, s...) // duplicates do not count twice
		s = append(s, Sample{Text: "short"})
		_, err := planProbes(s, CalibrateOptions{Probes: 6, Blocks: 6})
		assert.ErrorIs(t, err, ErrTooFewSamples)
	})
	t.Run("HeadinglessPassagesGiveCopyProbesOnly", func(t *testing.T) {
		s := testSamples(20)
		for i := range s {
			s[i].Heading, s[i].Label = "", ""
		}
		ps, err := planProbes(s, CalibrateOptions{Probes: 9, Blocks: 5})
		require.NoError(t, err)
		for _, p := range ps {
			assert.Equal(t, KindCopy, p.kind)
		}
	})
	t.Run("DefaultKindsAndSeed", func(t *testing.T) {
		a, err := planProbes(testSamples(30), CalibrateOptions{Probes: 3, Blocks: 4})
		require.NoError(t, err)
		b, err := planProbes(testSamples(30), CalibrateOptions{Probes: 3, Blocks: 4, Seed: 1, Kinds: defaultKinds})
		require.NoError(t, err)
		assert.Equal(t, a, b)
	})
	t.Run("AmbiguousQuestionsAreSkipped", func(t *testing.T) {
		s := testSamples(6)
		shared := strings.Repeat("common words of two passages ", 13)
		s[0].Text, s[1].Text = shared+"one", shared+"two"
		ps, err := planProbes(s, CalibrateOptions{Probes: 24, Blocks: 6, Kinds: []string{KindCopy}})
		require.NoError(t, err)
		for _, p := range ps {
			for j, c := range p.cands {
				if j != p.target {
					assert.NotContains(t, c.Text, p.query, "no other block contains the question")
				}
			}
		}
	})
	t.Run("NoQuestionCanBeMade", func(t *testing.T) {
		s := make([]Sample, 6)
		for i := range s {
			s[i] = Sample{Text: strings.Repeat(string(rune('a'+i)), 50)} // long enough, but one word and no heading
		}
		_, err := planProbes(s, CalibrateOptions{Probes: 2, Blocks: 3})
		assert.ErrorIs(t, err, ErrTooFewSamples)
	})
	t.Run("HiddenSkipsPassagesThatRestateTheirHeading", func(t *testing.T) {
		s := testSamples(10)
		for i := range s {
			s[i].Heading = "alpha" + string(rune('0'+i)) // every text contains its heading
		}
		_, err := planProbes(s, CalibrateOptions{Probes: 2, Blocks: 3, Kinds: []string{KindHidden}})
		assert.ErrorIs(t, err, ErrTooFewSamples)
	})
}

func Test_copySpan(t *testing.T) {
	t.Run("TooShort", func(t *testing.T) {
		assert.Equal(t, "", copySpan("a b c", rand.New(rand.NewSource(1))))
	})
	t.Run("ExactlyOneRun", func(t *testing.T) {
		words := strings.Fields("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12")
		assert.Equal(t, strings.Join(words, " "), copySpan(strings.Join(words, "  "), rand.New(rand.NewSource(1))))
	})
	t.Run("RunFromTheWindow", func(t *testing.T) {
		var words []string
		for i := 0; i < 100; i++ {
			words = append(words, "w"+strings.Repeat("x", i%5))
		}
		got := copySpan(strings.Join(words, " "), rand.New(rand.NewSource(3)))
		assert.Len(t, strings.Fields(got), copyWords)
		assert.Contains(t, strings.Join(words[:copyWindow], " "), got)
	})
}

func Test_headingInText(t *testing.T) {
	t.Run("CaseInsensitive", func(t *testing.T) {
		assert.True(t, headingInText("Title", "the title is here"))
	})
	t.Run("NotContained", func(t *testing.T) {
		assert.False(t, headingInText("Title", "nothing"))
	})
	t.Run("EmptyHeading", func(t *testing.T) {
		assert.False(t, headingInText("", "text"))
	})
}
