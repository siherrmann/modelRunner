package selector

import (
	"errors"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// writeProfile stores the profile of fakeProfiler (signed for model) next to model.
func writeProfile(t *testing.T, model string, f *fakeProfiler) {
	t.Helper()
	p, err := f.Profile()
	require.NoError(t, err)
	p.Signature, err = llm.HeadSignature(model, p.Layers)
	require.NoError(t, err)
	require.NoError(t, StoreProfile(model, p))
}

// modelFile writes a small stand-in model file and returns its path.
func modelFile(t *testing.T) string {
	t.Helper()
	model := filepath.Join(t.TempDir(), "m.gguf")
	require.NoError(t, os.WriteFile(model, []byte("model"), 0o644))
	return model
}

func TestConfigPathFor(t *testing.T) {
	t.Run("NextToTheModel", func(t *testing.T) {
		assert.Equal(t, "/m/x.gguf.attn.json", ConfigPathFor("/m/x.gguf"))
	})
}

func TestLoadConfig(t *testing.T) {
	t.Run("AcceptsChosenJSON", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "c.json")
		// the extra fields of chosen.json ("cap", "set", "layers") are ignored
		require.NoError(t, os.WriteFile(p, []byte(`{"name":"x","cap":128,"set":"t128","weight":[[0,0.5],[0.5,0]],"group":1,"renorm":false,"len_exp":0,"orders":["orig"],"n_last":4,"layers":[{"Slot":0}]}`), 0o644))
		c, err := LoadConfig(p)
		require.NoError(t, err)
		assert.Equal(t, 4, c.NLast)
		assert.Equal(t, 1, c.Group)
		assert.Len(t, c.Weight, 2)
	})
	t.Run("MissingFile", func(t *testing.T) {
		_, err := LoadConfig(filepath.Join(t.TempDir(), "missing.json"))
		assert.ErrorIs(t, err, os.ErrNotExist)
	})
	t.Run("BrokenJSON", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "c.json")
		require.NoError(t, os.WriteFile(p, []byte("{"), 0o644))
		_, err := LoadConfig(p)
		require.Error(t, err)
		assert.Contains(t, err.Error(), p)
	})
	t.Run("Invalid", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "c.json")
		require.NoError(t, os.WriteFile(p, []byte(`{"weight":[[0,0]]}`), 0o644))
		_, err := LoadConfig(p)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "weights no")
	})
}

func TestConfig_Save(t *testing.T) {
	t.Run("RoundTrip", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "c.json")
		require.NoError(t, cfg().Save(p))
		c, err := LoadConfig(p)
		require.NoError(t, err)
		assert.Equal(t, cfg(), c)
	})
	t.Run("NotEncodable", func(t *testing.T) {
		c := cfg()
		c.LenExp = float32(math.NaN())
		require.Error(t, c.Save(filepath.Join(t.TempDir(), "c.json")))
	})
	t.Run("MissingDirectory", func(t *testing.T) {
		require.Error(t, cfg().Save(filepath.Join(t.TempDir(), "no", "c.json")))
	})
}

func TestConfig_Validate(t *testing.T) {
	t.Run("Valid", func(t *testing.T) {
		require.NoError(t, cfg().Validate())
		c := cfg()
		c.Orders = nil
		require.NoError(t, c.Validate())
	})
	t.Run("TwoArrangements", func(t *testing.T) {
		bad := cfg()
		bad.Orders = []string{"orig", "rev"}
		require.Error(t, bad.Validate(), "two arrangements are not one prefill")
	})
	t.Run("OtherArrangement", func(t *testing.T) {
		bad := cfg()
		bad.Orders = []string{"rev"}
		require.Error(t, bad.Validate())
	})
	t.Run("Group", func(t *testing.T) {
		bad := cfg()
		bad.Group = 2
		require.Error(t, bad.Validate())
	})
	t.Run("NoWeightedHead", func(t *testing.T) {
		require.Error(t, (&Config{Weight: [][]float32{{0, 0}}}).Validate(), "no weighted head")
	})
}

func Test_resolveConfig(t *testing.T) {
	t.Run("OptionsConfigWinsOverFiles", func(t *testing.T) {
		model := modelFile(t)
		require.NoError(t, (&Config{Weight: [][]float32{{1}}}).Save(ConfigPathFor(model)))
		got, from, err := resolveConfig(Options{Model: model, Config: cfg()})
		require.NoError(t, err)
		assert.Equal(t, "Options.Config", from)
		assert.Equal(t, cfg(), got)
	})
	t.Run("InvalidOptionsConfig", func(t *testing.T) {
		_, _, err := resolveConfig(Options{Model: "m", Config: &Config{}})
		require.Error(t, err)
	})
	t.Run("ConfigPath", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "c.json")
		require.NoError(t, cfg().Save(p))
		got, from, err := resolveConfig(Options{Model: modelFile(t), ConfigPath: p})
		require.NoError(t, err)
		assert.Equal(t, p, from)
		assert.Equal(t, cfg(), got)
	})
	t.Run("NextToTheModel", func(t *testing.T) {
		model := modelFile(t)
		require.NoError(t, cfg().Save(ConfigPathFor(model)))
		got, from, err := resolveConfig(Options{Model: model})
		require.NoError(t, err)
		assert.Equal(t, ConfigPathFor(model), from)
		assert.Equal(t, cfg(), got)
	})
	t.Run("BrokenFileNextToTheModel", func(t *testing.T) {
		model := modelFile(t)
		require.NoError(t, os.WriteFile(ConfigPathFor(model), []byte("{"), 0o644))
		_, _, err := resolveConfig(Options{Model: model})
		require.Error(t, err)
		assert.False(t, errors.Is(err, ErrNotCalibrated))
	})
	t.Run("HeadProfile", func(t *testing.T) {
		model := modelFile(t)
		writeProfile(t, model, &fakeProfiler{})
		got, from, err := resolveConfig(Options{Model: model})
		require.NoError(t, err)
		assert.Equal(t, llm.HeadProfilePath(model), from)
		assert.Equal(t, 1, got.Group)
		assert.Greater(t, got.Weight[0][2], float32(0))
	})
	t.Run("HeadProfileWithoutHeads", func(t *testing.T) {
		model := modelFile(t)
		writeProfile(t, model, &fakeProfiler{unsupported: true})
		_, _, err := resolveConfig(Options{Model: model})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "selects no head")
	})
	t.Run("HeadProfileOfAnotherModel", func(t *testing.T) {
		model := modelFile(t)
		writeProfile(t, model, &fakeProfiler{})
		require.NoError(t, os.WriteFile(model, []byte("another model"), 0o644))
		_, _, err := resolveConfig(Options{Model: model})
		assert.ErrorIs(t, err, ErrNotCalibrated)
	})
	t.Run("NothingNamesWhatToProvide", func(t *testing.T) {
		model := modelFile(t)
		_, _, err := resolveConfig(Options{Model: model})
		assert.ErrorIs(t, err, ErrNotCalibrated)
		assert.Contains(t, err.Error(), "m.gguf.attn.json")
		assert.Contains(t, err.Error(), "rheads.json")
	})
}

func TestConfig_OrderOfScores(t *testing.T) {
	t.Run("FuseWithInputRank", func(t *testing.T) {
		c := &Config{FuseR0: true}
		// input order 0,1,2; scores prefer 2, then 1, then 0: the fused RRF scores of 0 and 2 are equal and the tie goes to the input order
		ord := c.OrderOfScores([]float64{0.1, 0.2, 0.9})
		assert.Equal(t, 3, len(ord))
		assert.Equal(t, []int{0, 2, 1}, ord)
	})
	t.Run("Plain", func(t *testing.T) {
		plain := (&Config{}).OrderOfScores([]float64{0.1, 0.2, 0.9})
		assert.Equal(t, []int{2, 1, 0}, plain)
	})
}

func Test_rankOrder(t *testing.T) {
	t.Run("BestFirstTiesInInputOrder", func(t *testing.T) {
		assert.Equal(t, []int{1, 2, 0}, rankOrder([]float64{0.1, 0.5, 0.5}))
	})
	t.Run("Empty", func(t *testing.T) {
		assert.Empty(t, rankOrder(nil))
	})
}
