package entities

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/siherrmann/modelrunner/core/modalities/extract"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// fakeMany answers every text with the word spans it has for it; err, when set, is returned by every call, short drops the last result, closed counts Close, wait is the time a call takes.
type fakeMany struct {
	words  map[string][]extract.EntitySpan
	err    error
	short  bool
	calls  *int
	closed *int
	wait   time.Duration
}

func (f fakeMany) CreateExtraction(_ context.Context, in extract.ExtractInput) ([]extract.ExtractResult, error) {
	if f.calls != nil {
		*f.calls++
	}
	time.Sleep(f.wait)
	if f.err != nil {
		return nil, f.err
	}
	out := make([]extract.ExtractResult, len(in.Texts))
	for i, t := range in.Texts {
		out[i].Entities = f.words[t]
	}
	if f.short && len(out) > 0 {
		out = out[:len(out)-1]
	}
	return out, nil
}
func (f fakeMany) Close() error {
	if f.closed != nil {
		*f.closed++
	}
	return nil
}

// wordIndex is the index of the first word of text that starts with w.
func wordIndex(t *testing.T, text, w string) int {
	t.Helper()
	words, _ := extract.WordOffsets(text)
	for i, x := range words {
		if strings.HasPrefix(x, w) {
			return i
		}
	}
	require.Failf(t, "no word", "%q in %v", w, words)
	return -1
}

func TestOpen(t *testing.T) {
	t.Run("NeedsDir", func(t *testing.T) {
		_, err := Open(Options{})
		require.Error(t, err)
	})
	t.Run("UnknownPlatform", func(t *testing.T) {
		_, err := Open(Options{Dir: "m", Platform: "no-such-platform"})
		require.Error(t, err)
	})
	t.Run("LoadsNothing", func(t *testing.T) {
		m, err := Open(Options{Dir: filepath.Join(t.TempDir(), "gliner-x-base"), Platform: "cpu"})
		require.NoError(t, err)
		assert.Contains(t, m.Sig(), "gliner:gliner-x-base|")
		assert.NoError(t, m.Close())
	})
	t.Run("AutoPlatform", func(t *testing.T) {
		m, err := Open(Options{Dir: "m"})
		require.NoError(t, err)
		assert.NoError(t, m.Close())
	})
}

func Test_newModel(t *testing.T) {
	t.Run("Defaults", func(t *testing.T) {
		m := newModel(fakeMany{}, Options{Dir: "/m/gliner-x-base"})
		assert.Equal(t, DefaultLabels, m.labels)
		assert.Equal(t, DefaultThreshold, m.threshold)
		assert.Equal(t, "/m/gliner-x-base", m.dir)
	})
	t.Run("Given", func(t *testing.T) {
		m := newModel(fakeMany{}, Options{Dir: "d", Labels: []string{"person"}, Threshold: 0.7})
		assert.Equal(t, []string{"person"}, m.labels)
		assert.Equal(t, float32(0.7), m.threshold)
	})
}

func TestModel_load(t *testing.T) {
	t.Run("OnceAndTimed", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) { // its clock moves only while the fake sleeps
			calls := 0
			m := newModel(fakeMany{calls: &calls, wait: time.Second}, Options{Dir: "d"})
			require.NoError(t, m.load())
			require.NoError(t, m.load())
			assert.Equal(t, 1, calls, "the warm-up runs once")
			assert.Equal(t, time.Second, m.LoadDur)
		})
	})
	t.Run("ErrorIsKept", func(t *testing.T) {
		boom := errors.New("boom")
		calls := 0
		m := newModel(fakeMany{err: boom, calls: &calls}, Options{Dir: "d"})
		assert.ErrorIs(t, m.load(), boom)
		assert.ErrorIs(t, m.load(), boom)
		assert.Equal(t, 1, calls)
	})
}

func TestModel_Sig(t *testing.T) {
	t.Run("ModelThresholdAndLabels", func(t *testing.T) {
		a := newModel(fakeMany{}, Options{Dir: "/m/gliner-x-base"})
		assert.Contains(t, a.Sig(), "gliner:gliner-x-base|t0.45|")
		b := newModel(fakeMany{}, Options{Dir: "/m/gliner-x-base", Labels: []string{"person"}})
		assert.NotEqual(t, a.Sig(), b.Sig())
		c := newModel(fakeMany{}, Options{Dir: "/m/gliner-x-base", Threshold: 0.6})
		assert.NotEqual(t, a.Sig(), c.Sig())
	})
}

func TestModel_Close(t *testing.T) {
	t.Run("ClosesThePipeline", func(t *testing.T) {
		closed := 0
		require.NoError(t, newModel(fakeMany{closed: &closed}, Options{Dir: "d"}).Close())
		assert.Equal(t, 1, closed)
	})
}

func TestModel_Extract(t *testing.T) {
	t.Run("LoadsThenExtracts", func(t *testing.T) {
		text := "Äpfel aus Köln."
		calls := 0
		m := newModel(fakeMany{calls: &calls, words: map[string][]extract.EntitySpan{text: {
			{Start: wordIndex(t, text, "Köln"), End: wordIndex(t, text, "Köln"), Label: "location", Score: 0.9},
		}}}, Options{Dir: "d"})
		res, err := m.Extract(context.Background(), []string{text})
		require.NoError(t, err)
		require.Len(t, res, 1)
		require.Len(t, res[0], 1)
		assert.Equal(t, "Köln", text[res[0][0].Start:res[0][0].End])
		assert.Equal(t, 2, calls, "warm-up and the call")
	})
	t.Run("LoadError", func(t *testing.T) {
		boom := errors.New("boom")
		m := newModel(fakeMany{err: boom}, Options{Dir: "d"})
		_, err := m.Extract(context.Background(), []string{"x"})
		assert.ErrorIs(t, err, boom)
		assert.Contains(t, err.Error(), "entities: load d")
	})
	t.Run("RealPipelineWithoutCheckpoint", func(t *testing.T) {
		dir := filepath.Join(t.TempDir(), "missing")
		m, err := Open(Options{Dir: dir, Platform: "cpu"})
		require.NoError(t, err)
		defer m.Close()
		_, err = m.Extract(context.Background(), []string{"x"})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "entities: load")
	})
}

func TestModel_extract(t *testing.T) {
	t.Run("SpansAreByteOffsets", func(t *testing.T) {
		text := "Äpfel aus Köln, Öl in Berlin."
		m := newModel(fakeMany{words: map[string][]extract.EntitySpan{text: {
			{Start: wordIndex(t, text, "Köln"), End: wordIndex(t, text, "Köln"), Label: "location", Score: 0.9},
			{Start: wordIndex(t, text, "Berlin"), End: wordIndex(t, text, "Berlin"), Label: "location", Score: 0.8},
		}}}, Options{Dir: "x/gliner-x-base"})
		res, err := m.extract(context.Background(), []string{text, "nothing"})
		require.NoError(t, err)
		require.Len(t, res, 2)
		require.Len(t, res[0], 2)
		assert.Empty(t, res[1])
		assert.Equal(t, "Köln", text[res[0][0].Start:res[0][0].End])
		assert.Contains(t, text[res[0][1].Start:res[0][1].End], "Berlin")
	})
	t.Run("OutOfRangeWordsAreAnError", func(t *testing.T) {
		m := newModel(fakeMany{words: map[string][]extract.EntitySpan{"a b": {{Start: 0, End: 9, Label: "x"}}}}, Options{Dir: "d"})
		_, err := m.extract(context.Background(), []string{"a b"})
		require.Error(t, err)
	})
	t.Run("PipelineError", func(t *testing.T) {
		boom := errors.New("boom")
		m := newModel(fakeMany{err: boom}, Options{Dir: "d"})
		_, err := m.extract(context.Background(), []string{"a"})
		assert.ErrorIs(t, err, boom)
	})
	t.Run("WrongResultCount", func(t *testing.T) {
		m := newModel(fakeMany{short: true}, Options{Dir: "d"})
		_, err := m.extract(context.Background(), []string{"a", "b"})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "1 results for 2 texts")
	})
}

func Test_spansOf(t *testing.T) {
	t.Run("ByteOffsets", func(t *testing.T) {
		text := "Öl in Köln"
		spans, err := spansOf(text, []extract.EntitySpan{{Start: 2, End: 2, Label: "location", Score: 0.5}})
		require.NoError(t, err)
		require.Len(t, spans, 1)
		assert.Equal(t, "Köln", text[spans[0].Start:spans[0].End])
		assert.Equal(t, "location", spans[0].Label)
		assert.Equal(t, float32(0.5), spans[0].Score)
	})
	t.Run("NegativeStart", func(t *testing.T) {
		_, err := spansOf("a b", []extract.EntitySpan{{Start: -1, End: 0}})
		require.Error(t, err)
	})
	t.Run("StartAfterEnd", func(t *testing.T) {
		_, err := spansOf("a b", []extract.EntitySpan{{Start: 1, End: 0}})
		require.Error(t, err)
	})
	t.Run("NoEntities", func(t *testing.T) {
		spans, err := spansOf("a b", nil)
		require.NoError(t, err)
		assert.Empty(t, spans)
	})
}

func Test_runeToByte(t *testing.T) {
	t.Run("MultiByte", func(t *testing.T) {
		assert.Equal(t, []int{0, 2, 3}, runeToByte("Äa"))
	})
	t.Run("Empty", func(t *testing.T) {
		assert.Equal(t, []int{0}, runeToByte(""))
	})
}

// Runs the gliner-x-base folder of the repo cache on the CPU platform (CODER_E2E=1).
func TestRealSpansAreByteOffsets(t *testing.T) {
	if os.Getenv("CODER_E2E") != "1" {
		t.Skip("real checkpoint: set CODER_E2E=1")
	}
	dir := filepath.Join("..", "..", "..", ".cache", "grapher-models", "gliner-x-base")
	if fi, err := os.Stat(dir); err != nil || !fi.IsDir() {
		t.Skipf("%s not in .cache", dir)
	}
	m, err := Open(Options{Platform: "cpu", Dir: dir})
	require.NoError(t, err)
	defer m.Close()
	texts := []string{
		"Der Vermieter Hans Müller kündigt das Mietverhältnis nach § 573 BGB in Berlin.",
		"The Federal Court of Justice in Karlsruhe decided on 5 May 2020 that the landlord owes damages.",
		"Äpfel, Öl und Übung: Straße 12.",
	}
	res, err := m.Extract(context.Background(), texts)
	require.NoError(t, err)
	require.Len(t, res, len(texts))
	found := 0
	var all []string
	for i, spans := range res {
		for _, s := range spans {
			require.GreaterOrEqual(t, s.Start, 0)
			require.LessOrEqual(t, s.End, len(texts[i]))
			require.Less(t, s.Start, s.End)
			assert.Greater(t, s.Score, float32(0.45))
			found++
			all = append(all, strings.ToLower(texts[i][s.Start:s.End]))
			t.Logf("%q (%s %.2f)", texts[i][s.Start:s.End], s.Label, s.Score)
		}
	}
	assert.Greater(t, found, 3)
	joined := strings.Join(all, "|")
	assert.True(t, strings.Contains(joined, "berlin") || strings.Contains(joined, "karlsruhe"), joined)
}
