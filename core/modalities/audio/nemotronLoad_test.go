package audio

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"

	"github.com/siherrmann/modelrunner/model"
)

func TestPeekAudioSpec(t *testing.T) {
	t.Run("empty path gives the nemotron speech preset", func(t *testing.T) {
		spec := PeekAudioSpec("")
		require.NotNil(t, spec)
		assert.Equal(t, "nemotron_speech", spec.Architecture)
	})

	t.Run("unreadable path gives the preset", func(t *testing.T) {
		spec := PeekAudioSpec("does_not_exist.gguf")
		require.NotNil(t, spec)
		assert.Equal(t, "nemotron_speech", spec.Architecture)
	})

	t.Run("rnnt checkpoint is detected from metadata", func(t *testing.T) {
		path := writeTestGGUF(t, map[string]any{"asr.head_type": "rnnt"}, []testGGUFTensor{
			{Name: "x", Dims: []uint64{1}, Data: []float32{1}},
		})
		spec := PeekAudioSpec(path)
		require.NotNil(t, spec)
		require.NotNil(t, spec.Audio)
		assert.Equal(t, "rnnt", spec.Audio.HeadType)
		assert.Equal(t, 128, spec.Audio.NMels)
	})
}

func TestPeekMelFilterbank(t *testing.T) {
	const nMels, numBins = 3, 5
	flat := make([]float32, nMels*numBins)
	for i := range flat {
		flat[i] = float32(i)
	}
	path := writeTestGGUF(t, map[string]any{}, []testGGUFTensor{
		{Name: "preprocessor.fb", Dims: []uint64{numBins, nMels}, Data: flat},
	})

	t.Run("rows are sliced out of the flat tensor", func(t *testing.T) {
		fb := PeekMelFilterbank(path, nMels, numBins)
		require.Len(t, fb, nMels)
		assert.Equal(t, flat[0:5], fb[0])
		assert.Equal(t, flat[5:10], fb[1])
		assert.Equal(t, flat[10:15], fb[2])
	})

	t.Run("a size mismatch gives nil", func(t *testing.T) {
		assert.Nil(t, PeekMelFilterbank(path, nMels, numBins+1))
	})

	t.Run("invalid arguments give nil", func(t *testing.T) {
		assert.Nil(t, PeekMelFilterbank("", nMels, numBins))
		assert.Nil(t, PeekMelFilterbank(path, 0, numBins))
		assert.Nil(t, PeekMelFilterbank(path, nMels, 0))
		assert.Nil(t, PeekMelFilterbank("does_not_exist.gguf", nMels, numBins))
	})

	t.Run("a checkpoint without the tensor gives nil", func(t *testing.T) {
		other := writeTestGGUF(t, map[string]any{}, []testGGUFTensor{
			{Name: "other", Dims: []uint64{1}, Data: []float32{1}},
		})
		assert.Nil(t, PeekMelFilterbank(other, nMels, numBins))
	})
}

func TestPeekMelWindow(t *testing.T) {
	win := []float32{0.1, 0.2, 0.3, 0.4}
	path := writeTestGGUF(t, map[string]any{}, []testGGUFTensor{
		{Name: "preprocessor.window", Dims: []uint64{4}, Data: win},
	})

	t.Run("returns the window tensor", func(t *testing.T) {
		assert.Equal(t, win, PeekMelWindow(path, 4))
	})

	t.Run("a length mismatch gives nil", func(t *testing.T) {
		assert.Nil(t, PeekMelWindow(path, 5))
	})

	t.Run("invalid arguments give nil", func(t *testing.T) {
		assert.Nil(t, PeekMelWindow("", 4))
		assert.Nil(t, PeekMelWindow(path, 0))
		assert.Nil(t, PeekMelWindow("does_not_exist.gguf", 4))
	})
}

func TestPeekPreprocessor(t *testing.T) {
	nemo := Preprocessor{Normalize: true, Preemphasis: 0.97}
	with := func(meta map[string]any) string {
		return writeTestGGUF(t, meta, []testGGUFTensor{{Name: "x", Dims: []uint64{1}, Data: []float32{1}}})
	}

	t.Run("NeMo's defaults without a path or file", func(t *testing.T) {
		assert.Equal(t, nemo, PeekPreprocessor(""))
		assert.Equal(t, nemo, PeekPreprocessor("does_not_exist.gguf"))
	})

	t.Run("NeMo's defaults when the keys are absent", func(t *testing.T) {
		assert.Equal(t, nemo, PeekPreprocessor(with(map[string]any{})))
	})

	t.Run("NA disables normalisation, case and whitespace insensitively", func(t *testing.T) {
		assert.False(t, PeekPreprocessor(with(map[string]any{"asr.preprocessor.normalize": "NA"})).Normalize)
		assert.False(t, PeekPreprocessor(with(map[string]any{"asr.preprocessor.normalize": " na "})).Normalize)
	})

	t.Run("per_feature keeps normalisation", func(t *testing.T) {
		assert.True(t, PeekPreprocessor(with(map[string]any{"asr.preprocessor.normalize": "per_feature"})).Normalize)
	})

	t.Run("pre-emphasis and the window flag are read", func(t *testing.T) {
		got := PeekPreprocessor(with(map[string]any{"asr.preprocessor.preemph": float32(0.5), "asr.preprocessor.hann_periodic": true}))
		assert.Equal(t, Preprocessor{Normalize: true, Preemphasis: 0.5, WindowPeriodic: true}, got)
	})
}

func Test_detectAudioSpec(t *testing.T) {
	t.Run("nil reader gives the preset", func(t *testing.T) {
		spec := detectAudioSpec(nil)
		require.NotNil(t, spec)
		assert.Equal(t, "nemotron_speech", spec.Architecture)
	})

	tests := []struct {
		name string
		meta map[string]any
		arch string
	}{
		{"rnnt head type", map[string]any{"asr.head_type": "rnnt"}, "nemotron3_5_asr"},
		{"streaming architecture", map[string]any{"general.architecture": "nemotron_streaming"}, "nemotron3_5_asr"},
		{"parakeet architecture", map[string]any{"general.architecture": "parakeet"}, "nemotron_speech"},
		{"generic architecture key", map[string]any{"architecture": "fastconformer"}, "nemotron_speech"},
		{"name containing nemotron-3.5-asr", map[string]any{"general.name": "Nemotron-3.5-ASR"}, "nemotron3_5_asr"},
		{"unknown architecture falls back to the speech preset", map[string]any{"general.architecture": "zzz"}, "nemotron_speech"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			reader := parseTestGGUF(t, tc.meta, nil)
			spec := detectAudioSpec(reader)
			require.NotNil(t, spec)
			assert.Equal(t, tc.arch, spec.Architecture)
		})
	}
}

func Test_parsePromptDictionary(t *testing.T) {
	t.Run("absent key gives nil", func(t *testing.T) {
		reader := parseTestGGUF(t, map[string]any{}, nil)
		assert.Nil(t, parsePromptDictionary(reader))
	})

	t.Run("locale:id entries are parsed", func(t *testing.T) {
		reader := parseTestGGUF(t, map[string]any{
			"asr.rnnt.prompt_dictionary": []string{"en-US:101", "fr:7", "auto:0"},
		}, nil)
		assert.Equal(t, map[string]int{"en-US": 101, "fr": 7, "auto": 0}, parsePromptDictionary(reader))
	})

	t.Run("malformed entries are skipped", func(t *testing.T) {
		reader := parseTestGGUF(t, map[string]any{
			"asr.rnnt.prompt_dictionary": []string{"nocolon", "bad:xx", "ok:3"},
		}, nil)
		assert.Equal(t, map[string]int{"ok": 3}, parsePromptDictionary(reader))
	})

	t.Run("a colon inside the id half only splits at the first colon", func(t *testing.T) {
		reader := parseTestGGUF(t, map[string]any{
			"asr.rnnt.prompt_dictionary": []string{"a:1:2"},
		}, nil)
		assert.Empty(t, parsePromptDictionary(reader))
	})
}

func TestAudioModelRunner_loadRNNTWeights(t *testing.T) {
	g, err := gpuer.New(gpuer.PLATFORM_CPU)
	require.NoError(t, err)
	t.Cleanup(func() { _ = g.Close() })

	newRunner := func(layers int) *AudioModelRunner {
		spec := model.PresetNemotron35ASRStreaming()
		spec.Audio.EncoderLayers = layers
		return &AudioModelRunner{Driver: g.Driver, Engine: g.Engine, Spec: spec}
	}

	t.Run("an empty checkpoint yields a weight set with nil pointers", func(t *testing.T) {
		reader := parseTestGGUF(t, map[string]any{}, nil)
		r := newRunner(2)
		require.NoError(t, r.loadRNNTWeights(reader))
		require.NotNil(t, r.RNNT)
		assert.Len(t, r.RNNT.Layers, 2)
		assert.Nil(t, r.RNNT.PosEncPE)
		assert.Nil(t, r.RNNT.Predictor.EmbedW)
		assert.Nil(t, r.PromptDictionary)
	})

	t.Run("a non-positive layer count defaults to 24", func(t *testing.T) {
		reader := parseTestGGUF(t, map[string]any{}, nil)
		r := newRunner(0)
		require.NoError(t, r.loadRNNTWeights(reader))
		assert.Len(t, r.RNNT.Layers, 24)
	})

	t.Run("vocab and prompt dictionary are read from metadata", func(t *testing.T) {
		reader := parseTestGGUF(t, map[string]any{
			"asr.tokenizer.vocab":        []string{"a", "b", "c"},
			"asr.rnnt.prompt_dictionary": []string{"en:5"},
		}, nil)
		r := newRunner(1)
		require.NoError(t, r.loadRNNTWeights(reader))
		assert.Equal(t, []string{"a", "b", "c"}, r.Vocab)
		assert.Equal(t, 4, r.Spec.Audio.VocabSize, "vocab plus the blank")
		assert.Equal(t, 3, r.Spec.Audio.BlankID, "blank follows the last token")
		assert.Equal(t, map[string]int{"en": 5}, r.PromptDictionary)
	})

	t.Run("tensors are mapped onto their weight slots", func(t *testing.T) {
		one := func(n int) []float32 { return make([]float32, n) }
		reader := parseTestGGUF(t, map[string]any{}, []testGGUFTensor{
			{Name: "encoder.pre_encode.conv.0.weight", Dims: []uint64{4}, Data: one(4)},
			{Name: "encoder.pre_encode.conv.0.bias", Dims: []uint64{2}, Data: one(2)},
			{Name: "encoder.pre_encode.out.weight", Dims: []uint64{4}, Data: one(4)},
			{Name: "encoder.pos_enc.pe", Dims: []uint64{4}, Data: one(4)},
			{Name: "preprocessor.fb", Dims: []uint64{4}, Data: one(4)},
			{Name: "encoder.layers.0.norm_feed_forward1.weight", Dims: []uint64{2}, Data: one(2)},
			{Name: "encoder.layers.0.self_attn.linear_q.weight", Dims: []uint64{2}, Data: one(2)},
			{Name: "encoder.layers.0.self_attn.linear_pos.weight", Dims: []uint64{2}, Data: one(2)},
			{Name: "encoder.layers.0.self_attn.pos_bias_u", Dims: []uint64{2}, Data: one(2)},
			{Name: "encoder.layers.0.conv.depthwise_conv.weight", Dims: []uint64{2}, Data: one(2)},
			{Name: "encoder.layers.0.conv.batch_norm.weight", Dims: []uint64{2}, Data: one(2)},
			{Name: "prompt_kernel.0.weight", Dims: []uint64{2}, Data: one(2)},
			{Name: "prompt_kernel.2.bias", Dims: []uint64{2}, Data: one(2)},
			{Name: "decoder.prediction.embed.weight", Dims: []uint64{2}, Data: one(2)},
			{Name: "decoder.prediction.dec_rnn.lstm.ih_l1.weight", Dims: []uint64{2}, Data: one(2)},
			{Name: "decoder.prediction.dec_rnn.lstm.hh_l0.bias", Dims: []uint64{2}, Data: one(2)},
			{Name: "joint.enc.weight", Dims: []uint64{2}, Data: one(2)},
			{Name: "joint.pred.bias", Dims: []uint64{2}, Data: one(2)},
			{Name: "joint.joint_net.2.weight", Dims: []uint64{2}, Data: one(2)},
		})
		r := newRunner(1)
		require.NoError(t, r.loadRNNTWeights(reader))
		w := r.RNNT
		require.NotNil(t, w)

		assert.NotNil(t, w.Subsampling.Conv0W)
		assert.NotNil(t, w.Subsampling.Conv0B)
		assert.NotNil(t, w.Subsampling.OutW)
		assert.Nil(t, w.Subsampling.Conv2W)
		assert.NotNil(t, w.PosEncPE)
		assert.NotNil(t, w.MelFilterbank)

		require.Len(t, w.Layers, 1)
		l := w.Layers[0]
		assert.NotNil(t, l.FFN1NormW)
		assert.NotNil(t, l.Wq)
		assert.NotNil(t, l.LinearPosW)
		assert.NotNil(t, l.PosBiasU)
		assert.NotNil(t, l.ConvDepthW)
		assert.NotNil(t, l.ConvBNW)
		assert.Nil(t, l.Wk)
		assert.Nil(t, l.PosBiasV)

		assert.NotNil(t, w.Prompt.Kernel0W)
		assert.NotNil(t, w.Prompt.Kernel2B)
		assert.NotNil(t, w.Predictor.EmbedW)
		assert.NotNil(t, w.Predictor.IHWeight[1])
		assert.Nil(t, w.Predictor.IHWeight[0])
		assert.NotNil(t, w.Predictor.HHBias[0])
		assert.NotNil(t, w.Joint.EncW)
		assert.NotNil(t, w.Joint.PredB)
		assert.NotNil(t, w.Joint.OutW)
	})
}
