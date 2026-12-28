package modelmanager

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/model"
)

func Test_kvBudgetBytes(t *testing.T) {
	t.Run("zero and negative fall back to 2.5 GB", func(t *testing.T) {
		assert.EqualValues(t, 2560<<20, kvBudgetBytes(0))
		assert.EqualValues(t, 2560<<20, kvBudgetBytes(-5))
	})
	t.Run("megabytes are converted", func(t *testing.T) {
		assert.EqualValues(t, 1<<20, kvBudgetBytes(1))
		assert.EqualValues(t, 4096<<20, kvBudgetBytes(4096))
	})
}

func Test_buildModels(t *testing.T) {
	t.Run("json keys of coder.json: sampling and addendum", func(t *testing.T) {
		var cfg Config
		raw := `{"models":[{"id":"m","path":"p.gguf"},{"id":"n","path":"q.gguf","sampling":{"temperature":0.7,"topP":0.8,"topK":40,"repetitionPenalty":1.0},"promptAddendum":["one","two"]}],"defaultModel":"n"}`
		require.NoError(t, json.Unmarshal([]byte(raw), &cfg))
		models, order, def, err := buildModels(cfg)
		require.NoError(t, err)
		assert.Equal(t, []string{"m", "n"}, order)
		assert.Equal(t, "n", def)
		assert.Equal(t, DefaultSampling, *models["m"].Sampling)
		assert.Equal(t, "", models["m"].PromptAddendum)
		n := models["n"]
		assert.EqualValues(t, float32(0.7), n.Sampling.Temperature)
		assert.EqualValues(t, 40, n.Sampling.TopK)
		assert.EqualValues(t, 1.0, n.Sampling.RepetitionPenalty)
		assert.Equal(t, "one\ntwo", n.PromptAddendum)
	})
	t.Run("defaults for kv quant and budget, order preserved", func(t *testing.T) {
		models, order, _, err := buildModels(Config{Models: []ModelConfig{
			{ID: "b", Path: "b.gguf"},
			{ID: "a", Path: "a.gguf", KVQuant: "f16", KVBudgetMB: 100, MaxBatch: 2, ContextLength: 4096, WeightQuant: "q4_k", PinnedRatio: 0.5},
		}})
		require.NoError(t, err)
		assert.Equal(t, []string{"b", "a"}, order)
		assert.Equal(t, "q8_0", models["b"].KVQuant)
		assert.EqualValues(t, 2560<<20, models["b"].KVBudgetBytes)
		a := models["a"]
		assert.Equal(t, "f16", a.KVQuant)
		assert.EqualValues(t, 100<<20, a.KVBudgetBytes)
		assert.Equal(t, 2, a.MaxBatch)
		assert.Equal(t, 4096, a.ContextLength)
		assert.Equal(t, "q4_k", a.WeightQuant)
		assert.Equal(t, 0.5, a.PinnedRatio)
	})
	t.Run("default model: named one wins, unknown falls back to first", func(t *testing.T) {
		ms := []ModelConfig{{ID: "x", Path: "x"}, {ID: "y", Path: "y"}}
		models, _, def, err := buildModels(Config{Models: ms, DefaultModel: "y"})
		require.NoError(t, err)
		assert.Equal(t, "y", def)
		assert.True(t, models["y"].Default)
		assert.False(t, models["x"].Default)
		_, _, def, err = buildModels(Config{Models: ms, DefaultModel: "zzz"})
		require.NoError(t, err)
		assert.Equal(t, "x", def)
	})
	t.Run("missing id or path is an error", func(t *testing.T) {
		_, _, _, err := buildModels(Config{Models: []ModelConfig{{ID: "", Path: "p"}}})
		assert.ErrorContains(t, err, "needs an id and a path")
		_, _, _, err = buildModels(Config{Models: []ModelConfig{{ID: "i", Path: ""}}})
		assert.ErrorContains(t, err, "needs an id and a path")
	})
	t.Run("duplicate id is an error", func(t *testing.T) {
		_, _, _, err := buildModels(Config{Models: []ModelConfig{{ID: "d", Path: "1"}, {ID: "d", Path: "2"}}})
		assert.ErrorContains(t, err, "duplicate model id")
	})
	t.Run("empty model list returns an error instead of panicking", func(t *testing.T) {
		_, _, _, err := buildModels(Config{})
		assert.ErrorContains(t, err, "at least one model")
	})
	t.Run("where the kv cache lives and the format of the experts", func(t *testing.T) {
		models, _, _, err := buildModels(Config{Models: []ModelConfig{{ID: "m", Path: "p.gguf", KVOffload: "ram", WeightQuant: "q4_1"}}})
		require.NoError(t, err)
		assert.Equal(t, "ram", models["m"].KVOffload)
		assert.Equal(t, "q4_1", models["m"].WeightQuant)
	})
	t.Run("an unknown kv offload is an error", func(t *testing.T) {
		_, _, _, err := buildModels(Config{Models: []ModelConfig{{ID: "m", Path: "p.gguf", KVOffload: "tape"}}})
		assert.ErrorContains(t, err, `model "m"`)
	})
}

func TestSamplingConfig(t *testing.T) {
	t.Run("carries every setting the sampler has", func(t *testing.T) {
		got := SamplingConfig(model.Sampling{Temperature: 0.5, TopK: 3, TopP: 0.8, MinP: 0.1, RepetitionPenalty: 1.2, FrequencyPenalty: 0.3, PresencePenalty: 0.4, Seed: 9})
		assert.Equal(t, text.SamplingConfig{Temperature: 0.5, TopK: 3, TopP: 0.8, MinP: 0.1, RepetitionPenalty: 1.2, FrequencyPenalty: 0.3, PresencePenalty: 0.4, Seed: 9}, got)
	})
}
