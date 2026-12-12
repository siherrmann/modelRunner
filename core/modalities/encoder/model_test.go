package encoder

import (
	"bufio"
	"encoding/json"
	"errors"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/graph/prog"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/formats/mocks"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
	"github.com/siherrmann/modelrunner/core/media/text"
)

// Real-checkpoint oracles (MiniLM, DeBERTa-v3) skip unless the checkpoint
// directory is available: ENCODER_TEST_CHECKPOINT_DIR / DEBERTA_TEST_CHECKPOINT_DIR.

type referenceOutput struct {
	Sentence             string    `json:"sentence"`
	InputIDs             []int     `json:"input_ids"`
	AttentionMask        []int     `json:"attention_mask"`
	LastHiddenStateRow0  []float64 `json:"last_hidden_state_row0"`
	LastHiddenStateShape []int     `json:"last_hidden_state_shape"`
	MeanPooled           []float64 `json:"mean_pooled"`
	L2Normalized         []float64 `json:"l2_normalized"`
}

type debertaForwardRef struct {
	Sentence        string      `json:"sentence"`
	InputIDs        []int       `json:"input_ids"`
	LastHiddenState [][]float32 `json:"last_hidden_state"`
}

func loadVocab(t *testing.T, path string) []string {
	t.Helper()
	f, err := os.Open(path)
	require.NoError(t, err)
	defer f.Close()

	var vocab []string
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	for sc.Scan() {
		vocab = append(vocab, strings.TrimRight(sc.Text(), "\n"))
	}
	require.NoError(t, sc.Err())
	return vocab
}

// requireCheckpointDir returns the checkpoint folder name in the repository's .cache/grapher-models. It skips the
// calling test unless CODER_E2E=1 (a real checkpoint is loaded) and when the checkpoint is missing.
func requireCheckpointDir(t *testing.T, name string) string {
	t.Helper()
	if os.Getenv("CODER_E2E") != "1" {
		t.Skip("real checkpoint: set CODER_E2E=1")
	}
	dir := "../../../.cache/grapher-models/" + name
	if _, err := os.Stat(dir + "/model.safetensors"); err != nil {
		t.Skipf("no checkpoint at %s: %v", dir, err)
	}
	return dir
}
func maxAbsDiff(a, b []float32) float32 {
	var m float32
	for i := range a {
		d := a[i] - b[i]
		if d < 0 {
			d = -d
		}
		if d > m {
			m = d
		}
	}
	return m
}

func allFinite(vals []float32) bool {
	for _, v := range vals {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return false
		}
	}
	return true
}

func readDevice(t *testing.T, m *LoadedModel, p backend.DevicePtr, n int) []float32 {
	t.Helper()
	b := make([]byte, n*4)
	require.NoError(t, m.driver.MemcpyD2H(b, p))
	return bytesToF32Slice(b)
}

// relativeAttentionOverrides adds a DeBERTa-style shared relative position
// table (+ its LayerNorm) to the synthetic checkpoint.
func relativeAttentionOverrides(buckets int) map[string]synthTensor {
	const h = SYNTH_HIDDEN_DIM
	return map[string]synthTensor{
		"bert.encoder.rel_embeddings.weight": {Dtype: "F32", Shape: []uint64{uint64(2 * buckets), h}, Raw: pseudoRandomF32(2*buckets*h, 41)},
		"bert.encoder.LayerNorm.weight":      {Dtype: "F32", Shape: []uint64{h}, Raw: f32SliceToBytes([]float32{1, 1, 1, 1, 1, 1, 1, 1})},
		"bert.encoder.LayerNorm.bias":        {Dtype: "F32", Shape: []uint64{h}, Raw: pseudoRandomF32(h, 42)},
	}
}

func relativeAttentionCfg(c *formats.ModelConfig) {
	c.Architecture = "deberta"
	c.RelativeAttention = true
	c.ShareAttKey = true
	c.PositionBuckets = 4
	c.PosAttTypeC2P = true
	c.PosAttTypeP2C = true
	c.NormRelEmbeddings = true
}

func TestLoad(t *testing.T) {
	t.Run("uploads the embedding table and every layer", func(t *testing.T) {
		m := loadSynthModel(t, nil, nil)
		assert.NotNil(t, m.dEmb)
		require.Len(t, m.dLayers, 1)
		require.Len(t, m.layerLayouts, 1)
		assert.Nil(t, m.dRelEmbeddingsNormed, "non-relative checkpoints have no relative table")
		assert.False(t, m.dRelEmbeddingsOwned)
	})

	t.Run("relative attention LayerNorms the shared relative table into its own buffer", func(t *testing.T) {
		m := loadSynthModel(t, relativeAttentionOverrides(4), relativeAttentionCfg)
		assert.NotNil(t, m.dRelEmbeddingsNormed)
		assert.True(t, m.dRelEmbeddingsOwned)
		assert.Equal(t, 4, m.relEbdSize)
		assert.Equal(t, SYNTH_MAX_POS, m.maxRelativePositions)
		normed := readDevice(t, m, m.dRelEmbeddingsNormed, 8*SYNTH_HIDDEN_DIM)
		assert.True(t, allFinite(normed))
	})

	t.Run("relative attention without a norm uses a view of the embedding buffer", func(t *testing.T) {
		m := loadSynthModel(t, relativeAttentionOverrides(4), func(c *formats.ModelConfig) {
			relativeAttentionCfg(c)
			c.NormRelEmbeddings = false
		})
		assert.NotNil(t, m.dRelEmbeddingsNormed)
		assert.False(t, m.dRelEmbeddingsOwned)
	})

	t.Run("a nil driver errors", func(t *testing.T) {
		_, err := Load(backend.DriverContext{}, nil, nil, nil)
		assert.ErrorContains(t, err, "nil driver")
	})

	t.Run("relative attention without share_att_key is rejected", func(t *testing.T) {
		ctx, eng, _ := cpuTestEngine(t)
		ext := mocks.NewMockLayerWeightExtractor(t)
		ext.EXPECT().GetModelConfig().Return(formats.ModelConfig{RelativeAttention: true})
		_, err := Load(ctx, eng, ext, &fakeTokenizer{})
		assert.ErrorContains(t, err, "share_att_key=false")
	})

	t.Run("an incomplete embedding shape is reported as an embedding layout error", func(t *testing.T) {
		ctx, eng, _ := cpuTestEngine(t)
		ext := mocks.NewMockLayerWeightExtractor(t)
		ext.EXPECT().GetModelConfig().Return(formats.ModelConfig{})
		_, err := Load(ctx, eng, ext, &fakeTokenizer{})
		assert.ErrorContains(t, err, "embedding layout")
	})

	t.Run("a block count beyond the checkpoint fails on the missing layer", func(t *testing.T) {
		ext, tok := synthExtractor(t, nil)
		cfg := ext.GetModelConfig()
		cfg.BlockCount = 3
		ctx, eng, _ := cpuTestEngine(t)
		_, err := Load(ctx, eng, cfgOverrideExtractor{LayerWeightExtractor: ext, cfg: cfg}, tok)
		assert.ErrorContains(t, err, "layer 1 layout")
	})

	t.Run("relative attention without a rel_embeddings tensor fails to pack", func(t *testing.T) {
		ext, tok := synthExtractor(t, nil)
		cfg := ext.GetModelConfig()
		relativeAttentionCfg(&cfg)
		ctx, eng, _ := cpuTestEngine(t)
		_, err := Load(ctx, eng, cfgOverrideExtractor{LayerWeightExtractor: ext, cfg: cfg}, tok)
		assert.ErrorContains(t, err, "pack embedding data")
	})
}

func Test_i32ToBytes(t *testing.T) {
	t.Run("little-endian layout", func(t *testing.T) {
		assert.Equal(t, []byte{1, 0, 0, 0, 0x78, 0x56, 0x34, 0x12}, i32ToBytes([]int32{1, 0x12345678}))
	})
	t.Run("negative values use twos complement", func(t *testing.T) {
		assert.Equal(t, []byte{0xff, 0xff, 0xff, 0xff}, i32ToBytes([]int32{-1}))
	})
	t.Run("empty input", func(t *testing.T) {
		assert.Empty(t, i32ToBytes(nil))
	})
}

func Test_f32SliceToBytes(t *testing.T) {
	t.Run("1.0 is 0x3f800000 little-endian", func(t *testing.T) {
		assert.Equal(t, []byte{0, 0, 0x80, 0x3f}, f32SliceToBytes([]float32{1}))
	})
	t.Run("matches the unsafe reinterpretation", func(t *testing.T) {
		in := []float32{0, -2.5, 3.25, 1e-7}
		assert.Equal(t, f32ToBytes(in), f32SliceToBytes(in))
	})
	t.Run("empty input", func(t *testing.T) {
		assert.Empty(t, f32SliceToBytes(nil))
	})
}

func Test_bytesToF32Slice(t *testing.T) {
	t.Run("round-trips with f32SliceToBytes", func(t *testing.T) {
		in := []float32{0, -2.5, 3.25, float32(math.Inf(1))}
		assert.Equal(t, in, bytesToF32Slice(f32SliceToBytes(in)))
	})
	t.Run("a trailing partial float is dropped", func(t *testing.T) {
		assert.Equal(t, []float32{1}, bytesToF32Slice([]byte{0, 0, 0x80, 0x3f, 9, 9}))
	})
	t.Run("empty input", func(t *testing.T) {
		assert.Empty(t, bytesToF32Slice(nil))
	})
}

func TestLoadedModel_HiddenDim(t *testing.T) {
	assert.Equal(t, SYNTH_HIDDEN_DIM, loadSynthModel(t, nil, nil).HiddenDim())
}

func TestLoadedModel_MaxPositionEmbeddings(t *testing.T) {
	assert.Equal(t, SYNTH_MAX_POS, loadSynthModel(t, nil, nil).MaxPositionEmbeddings())
}

func TestLoadedModel_MaxSeqLen(t *testing.T) {
	t.Run("a checkpoint without position offset takes its whole position table", func(t *testing.T) {
		assert.Equal(t, SYNTH_MAX_POS, loadSynthModel(t, nil, nil).MaxSeqLen())
	})

	t.Run("a position offset takes the rows it skips off the limit", func(t *testing.T) {
		m := loadSynthModel(t, nil, func(c *formats.ModelConfig) { c.PositionIDOffset = 2 })
		assert.Equal(t, SYNTH_MAX_POS-2, m.MaxSeqLen())
	})
}

func TestLoadedModel_TokenizeRaw(t *testing.T) {
	m := loadSynthModel(t, nil, nil)

	t.Run("adds no special tokens", func(t *testing.T) {
		ids, err := m.TokenizeRaw("hello world")
		require.NoError(t, err)
		assert.Equal(t, []int32{5, 6}, ids)
	})

	t.Run("unknown words map to UNK", func(t *testing.T) {
		ids, err := m.TokenizeRaw("zzzz")
		require.NoError(t, err)
		assert.Equal(t, []int32{1}, ids)
	})

	t.Run("empty text gives no tokens", func(t *testing.T) {
		ids, err := m.TokenizeRaw("")
		require.NoError(t, err)
		assert.Empty(t, ids)
	})

	t.Run("tokenizer errors are propagated", func(t *testing.T) {
		m2 := &LoadedModel{tok: &fakeTokenizer{err: errors.New("boom")}}
		_, err := m2.TokenizeRaw("x")
		assert.ErrorContains(t, err, "boom")
	})
}

func TestLoadedModel_ClsID(t *testing.T) {
	t.Run("real WordPiece tokenizer", func(t *testing.T) {
		assert.Equal(t, int32(2), loadSynthModel(t, nil, nil).ClsID())
	})
	t.Run("delegates to the tokenizer", func(t *testing.T) {
		assert.Equal(t, int32(77), (&LoadedModel{tok: &fakeTokenizer{cls: 77}}).ClsID())
	})
}

func TestLoadedModel_SepID(t *testing.T) {
	t.Run("real WordPiece tokenizer", func(t *testing.T) {
		assert.Equal(t, int32(3), loadSynthModel(t, nil, nil).SepID())
	})
	t.Run("delegates to the tokenizer", func(t *testing.T) {
		assert.Equal(t, int32(88), (&LoadedModel{tok: &fakeTokenizer{sep: 88}}).SepID())
	})
}

func TestLoadedModel_EncodePairIDs(t *testing.T) {
	t.Run("real tokenizer marks the second segment with type 1", func(t *testing.T) {
		m := loadSynthModel(t, nil, nil)
		ids, types, err := m.EncodePairIDs("hello", "world")
		require.NoError(t, err)
		assert.Equal(t, []int32{2, 5, 3, 6, 3}, ids)
		assert.Equal(t, []int32{0, 0, 0, 1, 1}, types)
	})

	t.Run("tokenizer errors are propagated", func(t *testing.T) {
		m := &LoadedModel{tok: &fakeTokenizer{err: errors.New("boom")}}
		_, _, err := m.EncodePairIDs("a", "b")
		assert.ErrorContains(t, err, "boom")
	})

	t.Run("an empty encoding errors", func(t *testing.T) {
		m := &LoadedModel{tok: &fakeTokenizer{}}
		_, _, err := m.EncodePairIDs("a", "b")
		assert.ErrorContains(t, err, "empty token sequence")
	})
}

func TestLoadedModel_EncodeSingleIDs(t *testing.T) {
	t.Run("wraps in CLS/SEP with all-zero token types", func(t *testing.T) {
		m := loadSynthModel(t, nil, nil)
		ids, types, err := m.EncodeSingleIDs("hello world")
		require.NoError(t, err)
		assert.Equal(t, []int32{2, 5, 6, 3}, ids)
		assert.Equal(t, make([]int32, 4), types)
	})

	t.Run("tokenizer errors are propagated", func(t *testing.T) {
		m := &LoadedModel{tok: &fakeTokenizer{err: errors.New("boom")}}
		_, _, err := m.EncodeSingleIDs("a")
		assert.ErrorContains(t, err, "boom")
	})

	t.Run("an empty encoding errors", func(t *testing.T) {
		m := &LoadedModel{tok: &fakeTokenizer{}}
		_, _, err := m.EncodeSingleIDs("a")
		assert.ErrorContains(t, err, "empty token sequence")
	})
}

func TestLoadedModel_Driver(t *testing.T) {
	m := loadSynthModel(t, nil, nil)
	require.NotNil(t, m.Driver())
	assert.Same(t, m.driver, m.Driver())
}

func TestLoadedModel_Engine(t *testing.T) {
	m := loadSynthModel(t, nil, nil)
	require.NotNil(t, m.Engine())
	assert.Same(t, m.eng, m.Engine())
}

func TestLoadedModel_Ctx(t *testing.T) {
	m := loadSynthModel(t, nil, nil)
	assert.Same(t, m.driver, m.Ctx().Driver)
}

func TestLoadedModel_Embed(t *testing.T) {
	m := loadSynthModel(t, nil, nil)

	t.Run("returns a finite hiddenDim-sized vector", func(t *testing.T) {
		vec, err := m.Embed("hello world")
		require.NoError(t, err)
		require.Len(t, vec, SYNTH_HIDDEN_DIM)
		assert.True(t, allFinite(vec))
	})

	t.Run("equals the mean of the final hidden states over all tokens", func(t *testing.T) {
		ids, types, err := m.EncodeSingleIDs("hello world")
		require.NoError(t, err)
		hidden, seqLen, err := m.ForwardHidden(ids, types)
		require.NoError(t, err)

		want := make([]float32, SYNTH_HIDDEN_DIM)
		for r := 0; r < seqLen; r++ {
			for c := range want {
				want[c] += hidden[r*SYNTH_HIDDEN_DIM+c] / float32(seqLen)
			}
		}
		got, err := m.Embed("hello world")
		require.NoError(t, err)
		assert.InDeltaSlice(t, want, got, 1e-5)
	})

	t.Run("is deterministic", func(t *testing.T) {
		a, err := m.Embed("hello world")
		require.NoError(t, err)
		b, err := m.Embed("hello world")
		require.NoError(t, err)
		assert.Equal(t, a, b)
	})

	t.Run("different sentences give different embeddings", func(t *testing.T) {
		a, err := m.Embed("hello world")
		require.NoError(t, err)
		b, err := m.Embed("foo bar the")
		require.NoError(t, err)
		assert.Greater(t, maxAbsDiff(a, b), float32(1e-4))
	})

	t.Run("empty text still embeds the CLS/SEP pair", func(t *testing.T) {
		vec, err := m.Embed("")
		require.NoError(t, err)
		assert.Len(t, vec, SYNTH_HIDDEN_DIM)
		assert.True(t, allFinite(vec))
	})

	t.Run("tokenizer errors are wrapped", func(t *testing.T) {
		m2 := &LoadedModel{tok: &fakeTokenizer{err: errors.New("boom")}}
		_, err := m2.Embed("x")
		assert.ErrorContains(t, err, "tokenize")
		assert.ErrorContains(t, err, "boom")
	})

	t.Run("an empty token sequence errors", func(t *testing.T) {
		m2 := &LoadedModel{tok: &fakeTokenizer{}}
		_, err := m2.Embed("x")
		assert.ErrorContains(t, err, "empty token sequence")
	})

	t.Run("matches the PyTorch reference on a real MiniLM checkpoint", func(t *testing.T) {
		dir := requireCheckpointDir(t, "all-MiniLM-L6-v2")
		refBytes, err := os.ReadFile(dir + "/reference_output.json")
		require.NoError(t, err)
		var ref referenceOutput
		require.NoError(t, json.Unmarshal(refBytes, &ref))

		reader, err := safetensors.ParseFile(dir + "/model.safetensors")
		require.NoError(t, err)
		defer reader.Close()
		extractor := safetensors.NewSafetensorsExtractor(reader)
		cfg := extractor.GetModelConfig()
		require.Equal(t, "bert", cfg.Architecture)
		require.EqualValues(t, 384, cfg.EmbeddingDim)

		ctx, eng, _ := cpuTestEngine(t)
		tok := &text.WordPieceTokenizer{}
		require.NoError(t, tok.InitFromVocab(loadVocab(t, dir+"/vocab.txt"), true))
		model, err := Load(ctx, eng, extractor, tok)
		require.NoError(t, err)
		defer model.Close()

		ids, err := model.tok.Encode(ref.Sentence, true, true)
		require.NoError(t, err)
		got := make([]int, len(ids))
		for i, v := range ids {
			got[i] = int(v)
		}
		assert.Equal(t, ref.InputIDs, got, "tokenization matches the real BertTokenizer")

		vec, err := model.Embed(ref.Sentence)
		require.NoError(t, err)
		require.Equal(t, len(ref.MeanPooled), len(vec))
		want := make([]float32, len(ref.MeanPooled))
		for i, v := range ref.MeanPooled {
			want[i] = float32(v)
		}
		assert.InDeltaSlice(t, want, vec, 1e-4, "pooled embedding should match the real PyTorch forward pass")
	})
}

func TestLoadedModel_ForwardHidden(t *testing.T) {
	m := loadSynthModel(t, nil, nil)
	ids := []int32{2, 5, 6, 3}
	types := make([]int32, len(ids))

	t.Run("returns seqLen x hiddenDim finite values", func(t *testing.T) {
		hidden, seqLen, err := m.ForwardHidden(ids, types)
		require.NoError(t, err)
		assert.Equal(t, 4, seqLen)
		require.Len(t, hidden, 4*SYNTH_HIDDEN_DIM)
		assert.True(t, allFinite(hidden))
	})

	t.Run("is deterministic", func(t *testing.T) {
		a, _, err := m.ForwardHidden(ids, types)
		require.NoError(t, err)
		b, _, err := m.ForwardHidden(ids, types)
		require.NoError(t, err)
		assert.Equal(t, a, b)
	})

	t.Run("token type ids change the output", func(t *testing.T) {
		a, _, err := m.ForwardHidden(ids, types)
		require.NoError(t, err)
		b, _, err := m.ForwardHidden(ids, []int32{0, 0, 1, 1})
		require.NoError(t, err)
		assert.Greater(t, maxAbsDiff(a, b), float32(1e-4))
	})

	t.Run("encoder is bidirectional: row 0 depends on later tokens", func(t *testing.T) {
		a, _, err := m.ForwardHidden([]int32{2, 5, 6, 3}, types)
		require.NoError(t, err)
		b, _, err := m.ForwardHidden([]int32{2, 5, 8, 3}, types)
		require.NoError(t, err)
		assert.Greater(t, maxAbsDiff(a[:SYNTH_HIDDEN_DIM], b[:SYNTH_HIDDEN_DIM]), float32(1e-6))
	})

	t.Run("a nonzero PositionIDOffset shifts the position embeddings", func(t *testing.T) {
		shifted := loadSynthModel(t, nil, func(c *formats.ModelConfig) { c.PositionIDOffset = 2 })
		a, _, err := m.ForwardHidden(ids, types)
		require.NoError(t, err)
		b, _, err := shifted.ForwardHidden(ids, types)
		require.NoError(t, err)
		assert.Greater(t, maxAbsDiff(a, b), float32(1e-4))
	})

	t.Run("lookahead mask: lookahead 0 makes row 0 independent of later tokens", func(t *testing.T) {
		causal := loadSynthModel(t, nil, func(c *formats.ModelConfig) { c.HasLookaheadMask = true; c.EffectiveLookahead = 0 })
		a, _, err := causal.ForwardHidden([]int32{2, 5, 6, 3}, types)
		require.NoError(t, err)
		b, _, err := causal.ForwardHidden([]int32{2, 7, 8, 3}, types)
		require.NoError(t, err)
		assert.InDeltaSlice(t, a[:SYNTH_HIDDEN_DIM], b[:SYNTH_HIDDEN_DIM], 1e-5)
		assert.Greater(t, maxAbsDiff(a[SYNTH_HIDDEN_DIM:], b[SYNTH_HIDDEN_DIM:]), float32(1e-4))
	})

	t.Run("lookahead mask: a lookahead covering the sequence equals plain attention", func(t *testing.T) {
		wide := loadSynthModel(t, nil, func(c *formats.ModelConfig) { c.HasLookaheadMask = true; c.EffectiveLookahead = 16 })
		a, _, err := m.ForwardHidden(ids, types)
		require.NoError(t, err)
		b, _, err := wide.ForwardHidden(ids, types)
		require.NoError(t, err)
		assert.InDeltaSlice(t, a, b, 1e-4)
	})

	t.Run("relative attention (DeBERTa style) runs and differs from absolute attention", func(t *testing.T) {
		rel := loadSynthModel(t, relativeAttentionOverrides(4), relativeAttentionCfg)
		a, _, err := m.ForwardHidden(ids, types)
		require.NoError(t, err)
		b, seqLen, err := rel.ForwardHidden(ids, types)
		require.NoError(t, err)
		assert.Equal(t, 4, seqLen)
		assert.True(t, allFinite(b))
		assert.Greater(t, maxAbsDiff(a, b), float32(1e-4))
	})

	t.Run("empty input errors", func(t *testing.T) {
		_, _, err := m.ForwardHidden(nil, nil)
		assert.ErrorContains(t, err, "empty token sequence")
	})

	t.Run("mismatched token and type lengths error", func(t *testing.T) {
		_, _, err := m.ForwardHidden(ids, []int32{0})
		assert.ErrorContains(t, err, "length mismatch")
	})

	t.Run("matches the real DebertaV2Model on a real checkpoint", func(t *testing.T) {
		dir := requireCheckpointDir(t, "deberta-v3-small")
		refBytes, err := os.ReadFile(dir + "/deberta_forward_reference.json")
		require.NoError(t, err)
		var ref debertaForwardRef
		require.NoError(t, json.Unmarshal(refBytes, &ref))

		reader, err := safetensors.ParseFile(dir + "/model.safetensors")
		require.NoError(t, err)
		defer reader.Close()
		extractor := safetensors.NewSafetensorsExtractor(reader)
		require.Equal(t, "deberta", extractor.GetModelConfig().Architecture)

		ctx, eng, _ := cpuTestEngine(t)
		tok, err := loadTokenizerForDirectory(dir, nil)
		require.NoError(t, err)
		model, err := Load(ctx, eng, extractor, tok)
		require.NoError(t, err)
		defer model.Close()

		tokIDs, err := model.tok.Encode(ref.Sentence, true, true)
		require.NoError(t, err)
		gotIDs := make([]int, len(tokIDs))
		for i, v := range tokIDs {
			gotIDs[i] = int(v)
		}
		assert.Equal(t, ref.InputIDs, gotIDs, "tokenization matches the real spm tokenizer")

		got, n, err := model.ForwardHidden(tokIDs, make([]int32, len(tokIDs)))
		require.NoError(t, err)
		require.Equal(t, len(ref.LastHiddenState), n)
		var want []float32
		for _, row := range ref.LastHiddenState {
			want = append(want, row...)
		}
		require.Equal(t, len(want), len(got))
		assert.InDeltaSlice(t, want, got, 1e-3)
	})
}

func TestLoadedModel_ForwardHiddenDevice(t *testing.T) {
	m := loadSynthModel(t, nil, nil)
	ids := []int32{2, 5, 6, 3}
	types := make([]int32, len(ids))

	t.Run("device buffer holds the same values as ForwardHidden", func(t *testing.T) {
		want, _, err := m.ForwardHidden(ids, types)
		require.NoError(t, err)
		d, seqLen, err := m.ForwardHiddenDevice(ids, types)
		require.NoError(t, err)
		defer m.driver.Free(d)
		assert.Equal(t, 4, seqLen)
		assert.Equal(t, want, readDevice(t, m, d, seqLen*SYNTH_HIDDEN_DIM))
	})

	t.Run("errors are wrapped with the method name", func(t *testing.T) {
		_, _, err := m.ForwardHiddenDevice(nil, nil)
		assert.ErrorContains(t, err, "ForwardHiddenDevice")
	})
}

func TestLoadedModel_CLSHidden(t *testing.T) {
	m := loadSynthModel(t, nil, nil)
	ids := []int32{2, 5, 6, 3}
	types := make([]int32, len(ids))

	t.Run("equals the first row of ForwardHidden", func(t *testing.T) {
		hidden, _, err := m.ForwardHidden(ids, types)
		require.NoError(t, err)
		cls, err := m.CLSHidden(ids, types)
		require.NoError(t, err)
		assert.Equal(t, hidden[:SYNTH_HIDDEN_DIM], cls)
	})

	t.Run("errors on empty input", func(t *testing.T) {
		_, err := m.CLSHidden(nil, nil)
		assert.Error(t, err)
	})
}

func TestLoadedModel_CLSHiddenDevice(t *testing.T) {
	m := loadSynthModel(t, nil, nil)
	ids := []int32{2, 5, 6, 3}
	types := make([]int32, len(ids))

	t.Run("device buffer holds the CLS row", func(t *testing.T) {
		hidden, _, err := m.ForwardHidden(ids, types)
		require.NoError(t, err)
		d, err := m.CLSHiddenDevice(ids, types)
		require.NoError(t, err)
		defer m.driver.Free(d)
		assert.Equal(t, hidden[:SYNTH_HIDDEN_DIM], readDevice(t, m, d, SYNTH_HIDDEN_DIM))
	})

	t.Run("errors are wrapped with the method name", func(t *testing.T) {
		_, err := m.CLSHiddenDevice(nil, nil)
		assert.ErrorContains(t, err, "CLSHiddenDevice")
	})
}

func TestLoadedModel_PoolerDevice(t *testing.T) {
	const h = SYNTH_HIDDEN_DIM
	cls := []float32{0.5, -0.25, 1, 0, -1, 0.75, 0.1, -0.6}

	t.Run("without pooler tensors the CLS buffer is returned unchanged", func(t *testing.T) {
		m := loadSynthModel(t, nil, nil)
		dCLS, err := backend.AllocSlice(m.driver, cls)
		require.NoError(t, err)
		defer m.driver.Free(dCLS)
		out, err := m.PoolerDevice(dCLS)
		require.NoError(t, err)
		assert.Equal(t, dCLS, out)
	})

	t.Run("with pooler tensors computes tanh(W cls + b)", func(t *testing.T) {
		wRaw := pseudoRandomF32(h*h, 51)
		bRaw := pseudoRandomF32(h, 52)
		m := loadSynthModel(t, map[string]synthTensor{
			"bert.pooler.dense.weight": {Dtype: "F32", Shape: []uint64{h, h}, Raw: wRaw},
			"bert.pooler.dense.bias":   {Dtype: "F32", Shape: []uint64{h}, Raw: bRaw},
		}, nil)
		w, b := bytesToF32Slice(wRaw), bytesToF32Slice(bRaw)
		want := make([]float32, h)
		for j := 0; j < h; j++ {
			acc := float64(b[j])
			for k := 0; k < h; k++ {
				acc += float64(w[j*h+k]) * float64(cls[k])
			}
			want[j] = float32(math.Tanh(acc))
		}

		dCLS, err := backend.AllocSlice(m.driver, cls)
		require.NoError(t, err)
		out, err := m.PoolerDevice(dCLS)
		require.NoError(t, err)
		defer m.driver.Free(out)
		assert.InDeltaSlice(t, want, readDevice(t, m, out, h), 1e-4)
	})

	t.Run("without a pooler bias only the dense weight is applied", func(t *testing.T) {
		wRaw := pseudoRandomF32(h*h, 53)
		m := loadSynthModel(t, map[string]synthTensor{
			"bert.pooler.dense.weight": {Dtype: "F32", Shape: []uint64{h, h}, Raw: wRaw},
		}, nil)
		w := bytesToF32Slice(wRaw)
		want := make([]float32, h)
		for j := 0; j < h; j++ {
			var acc float64
			for k := 0; k < h; k++ {
				acc += float64(w[j*h+k]) * float64(cls[k])
			}
			want[j] = float32(math.Tanh(acc))
		}

		dCLS, err := backend.AllocSlice(m.driver, cls)
		require.NoError(t, err)
		out, err := m.PoolerDevice(dCLS)
		require.NoError(t, err)
		defer m.driver.Free(out)
		assert.InDeltaSlice(t, want, readDevice(t, m, out, h), 1e-4)
	})
}

func TestLoadedModel_runForward(t *testing.T) {
	m := loadSynthModel(t, nil, nil)
	ids := []int32{2, 5, 6, 3}
	types := make([]int32, len(ids))

	t.Run("returns the final hidden states on device", func(t *testing.T) {
		d, seqLen, err := m.runForward(ids, types)
		require.NoError(t, err)
		defer m.driver.Free(d)
		assert.Equal(t, 4, seqLen)
		got := readDevice(t, m, d, seqLen*SYNTH_HIDDEN_DIM)
		assert.True(t, allFinite(got))
		want, _, err := m.ForwardHidden(ids, types)
		require.NoError(t, err)
		assert.Equal(t, want, got)
	})
	t.Run("sequence longer than the position table errors", func(t *testing.T) {
		long := make([]int32, SYNTH_MAX_POS+1)
		for i := range long {
			long[i] = 5
		}
		_, _, err := m.runForward(long, make([]int32, len(long)))
		assert.ErrorContains(t, err, "exceeds the position embedding table")
	})

	t.Run("empty input errors", func(t *testing.T) {
		_, _, err := m.runForward(nil, nil)
		assert.ErrorContains(t, err, "empty token sequence")
	})

	t.Run("mismatched lengths error", func(t *testing.T) {
		_, _, err := m.runForward(ids, types[:2])
		assert.ErrorContains(t, err, "length mismatch")
	})

	t.Run("DeBERTa without position-biased input skips the position table", func(t *testing.T) {
		noPos := loadSynthModel(t, nil, func(c *formats.ModelConfig) { c.Architecture = "deberta"; c.PositionBiasedInput = false })
		withPos := loadSynthModel(t, nil, func(c *formats.ModelConfig) { c.Architecture = "deberta"; c.PositionBiasedInput = true })
		a, _, err := noPos.ForwardHidden(ids, types)
		require.NoError(t, err)
		b, _, err := withPos.ForwardHidden(ids, types)
		require.NoError(t, err)
		ref, _, err := m.ForwardHidden(ids, types)
		require.NoError(t, err)
		assert.InDeltaSlice(t, ref, b, 1e-5, "position-biased DeBERTa adds the table exactly like BERT")
		assert.Greater(t, maxAbsDiff(a, b), float32(1e-4))
	})
}

func TestLoadedModel_runLayer(t *testing.T) {
	m := loadSynthModel(t, nil, nil)
	const seqLen = 3
	inVals := bytesToF32Slice(pseudoRandomF32(seqLen*SYNTH_HIDDEN_DIM, 61))

	run := func(t *testing.T, mask backend.DevicePtr) []float32 {
		t.Helper()
		bytes := int64(len(inVals)) * 4
		p := prog.NewPlan(m.eng, m.ctx)
		in, out := p.Input(bytes), p.Input(bytes)
		_, err := m.recordLayer(p, in, m.dLayers[0], m.layerLayouts[0], seqLen, mask, out)
		require.NoError(t, err)
		c, err := p.Build()
		require.NoError(t, err)
		defer c.Release()
		require.NoError(t, m.driver.MemcpyH2D(c.Ptr(in), f32SliceToBytes(inVals)))
		require.NoError(t, c.Run())
		assert.Equal(t, inVals, readDevice(t, m, c.Ptr(in), len(inVals)), "input must not be modified")
		return readDevice(t, m, c.Ptr(out), seqLen*SYNTH_HIDDEN_DIM)
	}

	t.Run("produces finite seqLen x hiddenDim output and keeps the input intact", func(t *testing.T) {
		got := run(t, nil)
		assert.Len(t, got, seqLen*SYNTH_HIDDEN_DIM)
		assert.True(t, allFinite(got))
		assert.Greater(t, maxAbsDiff(got, inVals), float32(1e-3))
	})

	t.Run("a mask that hides nothing equals unmasked attention", func(t *testing.T) {
		mask, err := BuildLookaheadMaskBias(m.driver, seqLen, 10)
		require.NoError(t, err)
		defer m.driver.Free(mask)
		assert.InDeltaSlice(t, run(t, nil), run(t, mask), 1e-4)
	})

	t.Run("a causal mask changes the output", func(t *testing.T) {
		mask, err := BuildLookaheadMaskBias(m.driver, seqLen, 0)
		require.NoError(t, err)
		defer m.driver.Free(mask)
		assert.Greater(t, maxAbsDiff(run(t, nil), run(t, mask)), float32(1e-5))
	})
}

func TestLoadedModel_Close(t *testing.T) {
	t.Run("frees a loaded model without panicking", func(t *testing.T) {
		m := loadSynthModel(t, relativeAttentionOverrides(4), relativeAttentionCfg)
		assert.NotPanics(t, m.Close)
		// Drop the handles so the registered cleanup does not free twice.
		m.dEmb, m.dLayers, m.dRelEmbeddingsNormed = nil, nil, nil
	})

	t.Run("a model with no buffers is a no-op", func(t *testing.T) {
		_, _, drv := newTestGPU(t)
		assert.NotPanics(t, (&LoadedModel{driver: drv}).Close)
	})
}
