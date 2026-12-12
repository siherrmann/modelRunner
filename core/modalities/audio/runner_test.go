package audio

import (
	"context"
	"reflect"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/model"
)

func newCPURunnerParts(t *testing.T) *gpuer.Gpuer {
	t.Helper()
	g, err := gpuer.New(gpuer.PLATFORM_CPU)
	require.NoError(t, err)
	t.Cleanup(func() { _ = g.Close() })
	return g
}

// ctcCheckpointTensors builds a tiny CTC-style tensor set: three subsampling
// stems, two encoder layers and a decoder head.
func ctcCheckpointTensors(encDim, vocab int) []testGGUFTensor {
	f := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(i%5) * 0.01
		}
		return out
	}
	return []testGGUFTensor{
		{Name: "encoder.pre.conv.0.weight", Dims: []uint64{3, 3, 1, 4}, Data: f(36)},
		{Name: "encoder.pre.conv.0.bias", Dims: []uint64{4}, Data: f(4)},
		{Name: "encoder.pre.conv.2.weight", Dims: []uint64{3, 3, 1, 4}, Data: f(36)},
		{Name: "encoder.pre.conv.2.bias", Dims: []uint64{4}, Data: f(4)},
		{Name: "encoder.pre.conv.5.weight", Dims: []uint64{3, 3, 1, 4}, Data: f(36)},
		{Name: "encoder.layers.0.ff1.linear1.weight", Dims: []uint64{uint64(encDim), uint64(encDim)}, Data: f(encDim * encDim)},
		{Name: "encoder.layers.0.ff1.linear1.bias", Dims: []uint64{uint64(encDim)}, Data: f(encDim)},
		{Name: "encoder.layers.0.norm_attn.weight", Dims: []uint64{uint64(encDim)}, Data: f(encDim)},
		{Name: "encoder.layers.1.attn.q.weight", Dims: []uint64{uint64(encDim), uint64(encDim)}, Data: f(encDim * encDim)},
		{Name: "ctc.weight", Dims: []uint64{uint64(encDim), uint64(vocab)}, Data: f(encDim * vocab)},
		{Name: "ctc.bias", Dims: []uint64{uint64(vocab)}, Data: f(vocab)},
	}
}

func TestNewAudioModelRunner(t *testing.T) {
	g := newCPURunnerParts(t)

	t.Run("without a spec the preset is used and the default vocab is built", func(t *testing.T) {
		r := NewAudioModelRunner(g.Driver, g.Engine, nil, nil, "")
		require.NotNil(t, r)
		require.NotNil(t, r.Spec)
		assert.Equal(t, 80, r.Spec.Audio.NMels)
		assert.Len(t, r.Vocab, r.Spec.Audio.VocabSize)
		assert.Nil(t, r.RNNT)
		assert.Nil(t, r.SubsamplingW1)
	})

	t.Run("an explicit spec is kept", func(t *testing.T) {
		spec := model.PresetNemotronSpeech()
		spec.Audio.VocabSize = 40
		spec.Audio.BlankID = 39
		r := NewAudioModelRunner(g.Driver, g.Engine, nil, spec, "")
		assert.Same(t, spec, r.Spec)
		assert.Len(t, r.Vocab, 40)
		assert.Equal(t, "<blank>", r.Vocab[39])
	})

	t.Run("a nil driver skips weight loading even for a valid checkpoint", func(t *testing.T) {
		path := writeTestGGUF(t, map[string]any{"general.architecture": "fastconformer"}, ctcCheckpointTensors(4, 6))
		r := NewAudioModelRunner(nil, nil, nil, nil, path)
		require.NotNil(t, r)
		assert.Nil(t, r.SubsamplingW1)
		assert.Nil(t, r.CTCDecoderW)
		assert.Empty(t, r.Blocks)
	})

	t.Run("an unreadable model path behaves like no checkpoint", func(t *testing.T) {
		r := NewAudioModelRunner(g.Driver, g.Engine, nil, nil, "does_not_exist.gguf")
		require.NotNil(t, r)
		assert.Nil(t, r.CTCDecoderW)
	})

	t.Run("a valid ctc checkpoint loads its weights", func(t *testing.T) {
		path := writeTestGGUF(t, map[string]any{"general.architecture": "fastconformer"}, ctcCheckpointTensors(4, 6))
		r := NewAudioModelRunner(g.Driver, g.Engine, nil, nil, path)
		require.NotNil(t, r)
		assert.NotNil(t, r.SubsamplingW1)
		assert.NotNil(t, r.CTCDecoderW)
		assert.Len(t, r.Blocks, 2)
	})
}

func TestAudioModelRunner_loadModelWeights(t *testing.T) {
	g := newCPURunnerParts(t)

	newRunner := func() *AudioModelRunner {
		spec := model.PresetNemotronSpeech()
		return &AudioModelRunner{Driver: g.Driver, Engine: g.Engine, Spec: spec, Vocab: make([]string, spec.Audio.VocabSize)}
	}

	t.Run("a nil reader is a no-op", func(t *testing.T) {
		r := newRunner()
		r.loadModelWeights(nil)
		assert.Nil(t, r.SubsamplingW1)
		assert.Empty(t, r.Blocks)
	})

	t.Run("ctc head: tensors are located and dimensions are read from the decoder", func(t *testing.T) {
		reader := parseTestGGUF(t, map[string]any{
			"tokenizer.ggml.tokens": []string{"a", "b", "c", "d", "e", "f"},
		}, ctcCheckpointTensors(4, 6))
		r := newRunner()
		r.loadModelWeights(reader)

		assert.NotNil(t, r.SubsamplingW1)
		assert.NotNil(t, r.SubsamplingB1)
		assert.NotNil(t, r.SubsamplingW2)
		assert.NotNil(t, r.SubsamplingDwB2)
		assert.NotNil(t, r.SubsamplingW3)
		assert.Nil(t, r.SubsamplingPW2, "absent tensors stay nil")
		assert.NotNil(t, r.CTCDecoderW)
		assert.NotNil(t, r.CTCDecoderB)

		assert.Equal(t, 4, r.Spec.Audio.EncoderDim)
		assert.Equal(t, 6, r.Spec.Audio.VocabSize)
		assert.Equal(t, 5, r.Spec.Audio.BlankID)
		assert.Equal(t, 2, r.Spec.Audio.EncoderLayers, "layer count is the highest encoder.layers index plus one")
		assert.Equal(t, []string{"a", "b", "c", "d", "e", "f"}, r.Vocab)

		require.Len(t, r.Blocks, 2)
		assert.NotNil(t, r.Blocks[0].FFN1W1)
		assert.NotNil(t, r.Blocks[0].FFN1B1)
		assert.NotNil(t, r.Blocks[0].AttnNormGamma, "norm_attn is the fallback name for norm_self_attn")
		assert.Nil(t, r.Blocks[0].Wq)
		assert.NotNil(t, r.Blocks[1].Wq)
	})

	t.Run("a vocab shorter than the decoder width is padded with placeholders and a blank", func(t *testing.T) {
		reader := parseTestGGUF(t, map[string]any{
			"canary_ctc.vocab": []string{"a", "b"},
		}, ctcCheckpointTensors(4, 6))
		r := newRunner()
		r.loadModelWeights(reader)
		require.Len(t, r.Vocab, 6)
		assert.Equal(t, "a", r.Vocab[0])
		assert.Equal(t, "<tok_2>", r.Vocab[2])
		assert.Equal(t, "<blank>", r.Vocab[5])
	})

	t.Run("a checkpoint without encoder layers defaults to 24 blocks", func(t *testing.T) {
		reader := parseTestGGUF(t, map[string]any{}, []testGGUFTensor{
			{Name: "encoder.pre.conv.0.weight", Dims: []uint64{3, 3, 1, 4}, Data: make([]float32, 36)},
		})
		r := newRunner()
		r.loadModelWeights(reader)
		assert.Len(t, r.Blocks, 24)
		assert.Equal(t, 24, r.Spec.Audio.EncoderLayers)
	})

	t.Run("rnnt head dispatches to the rnnt loader", func(t *testing.T) {
		reader := parseTestGGUF(t, map[string]any{
			"asr.tokenizer.vocab": []string{"a", "b", "c"},
		}, []testGGUFTensor{
			{Name: "joint.enc.weight", Dims: []uint64{2, 2}, Data: []float32{1, 2, 3, 4}},
		})
		r := &AudioModelRunner{Driver: g.Driver, Engine: g.Engine, Spec: model.PresetNemotron35ASRStreaming()}
		r.Spec.Audio.EncoderLayers = 1
		r.loadModelWeights(reader)
		require.NotNil(t, r.RNNT)
		assert.NotNil(t, r.RNNT.Joint.EncW)
		assert.Len(t, r.RNNT.Layers, 1)
		assert.Equal(t, 4, r.Spec.Audio.VocabSize)
		assert.Equal(t, 3, r.Spec.Audio.BlankID)
	})
}

func TestAudioModelRunner_initDefaultVocab(t *testing.T) {
	t.Run("nil spec or audio spec is a no-op", func(t *testing.T) {
		r := &AudioModelRunner{}
		r.initDefaultVocab()
		assert.Nil(t, r.Vocab)

		r = &AudioModelRunner{Spec: &model.ModelSpec{}}
		r.initDefaultVocab()
		assert.Nil(t, r.Vocab)
	})

	t.Run("characters first, then numbered placeholders, blank at its id", func(t *testing.T) {
		spec := model.PresetNemotronSpeech()
		spec.Audio.VocabSize = 40
		spec.Audio.BlankID = 39
		r := &AudioModelRunner{Spec: spec}
		r.initDefaultVocab()
		require.Len(t, r.Vocab, 40)
		assert.Equal(t, " ", r.Vocab[0])
		assert.Equal(t, "a", r.Vocab[1])
		assert.Equal(t, "z", r.Vocab[26])
		assert.Equal(t, "<tok_35>", r.Vocab[35])
		assert.Equal(t, "<blank>", r.Vocab[39])
	})

	t.Run("a vocab of the right size is kept in place", func(t *testing.T) {
		spec := model.PresetNemotronSpeech()
		spec.Audio.VocabSize = 3
		spec.Audio.BlankID = 2
		r := &AudioModelRunner{Spec: spec, Vocab: []string{"x", "y", "z"}}
		r.initDefaultVocab()
		assert.Equal(t, []string{" ", "a", "b"}, r.Vocab)
	})

	t.Run("a vocab of the wrong size is reallocated", func(t *testing.T) {
		spec := model.PresetNemotronSpeech()
		spec.Audio.VocabSize = 4
		spec.Audio.BlankID = 3
		r := &AudioModelRunner{Spec: spec, Vocab: []string{"only"}}
		r.initDefaultVocab()
		assert.Len(t, r.Vocab, 4)
	})
}

func TestAudioModelRunner_Run(t *testing.T) {
	g := newCPURunnerParts(t)
	spec := model.PresetNemotronSpeech()
	spec.Audio.EncoderLayers = 1
	runner := NewAudioModelRunner(g.Driver, g.Engine, nil, spec, "")
	require.NotNil(t, runner)

	t.Run("empty spectrogram", func(t *testing.T) {
		_, err := runner.Run(context.Background(), [][]float32{})
		assert.ErrorContains(t, err, "empty melFeatures")
	})

	t.Run("spectrogram with empty rows", func(t *testing.T) {
		_, err := runner.Run(context.Background(), [][]float32{{}})
		assert.ErrorContains(t, err, "empty melFeatures")
	})

	t.Run("without stem weights the subsampling stage reports the missing tensor", func(t *testing.T) {
		shortMel := make([][]float32, 80)
		for i := range shortMel {
			shortMel[i] = make([]float32, 32)
		}
		_, err := runner.Run(context.Background(), shortMel)
		require.Error(t, err)
		assert.ErrorContains(t, err, "subsampling stem failed")
	})

	t.Run("rnnt head without loaded weights", func(t *testing.T) {
		r := &AudioModelRunner{Driver: g.Driver, Engine: g.Engine, Spec: model.PresetNemotron35ASRStreaming()}
		_, err := r.Run(context.Background(), [][]float32{{0.1, 0.2}}, "en")
		assert.ErrorContains(t, err, "rnnt weights not loaded")
	})

	t.Run("without a driver no transcript may be fabricated", func(t *testing.T) {
		r := &AudioModelRunner{Spec: spec}
		text, err := r.Run(context.Background(), [][]float32{{0.1, 0.2}})
		assert.Error(t, err)
		assert.Empty(t, text)
	})

	t.Run("an all-blank ctc result must not be replaced by canned text", func(t *testing.T) {
		const d, vocab, ch, kernel = 4, 3, 2, 9
		tensor := func(name string, n int, dims ...uint64) testGGUFTensor {
			return testGGUFTensor{Name: name, Dims: dims, Data: make([]float32, n)}
		}
		u := func(v ...uint64) []uint64 { return v }
		tensors := []testGGUFTensor{
			tensor("encoder.pre.conv.0.weight", ch*9, u(3, 3, 1, ch)...),
			tensor("encoder.pre.conv.0.bias", ch, ch),
			tensor("encoder.pre.conv.2.weight", ch*9, u(3, 3, 1, ch)...),
			tensor("encoder.pre.conv.3.weight", ch*ch, u(1, 1, ch, ch)...),
			tensor("encoder.pre.conv.5.weight", ch*9, u(3, 3, 1, ch)...),
			tensor("encoder.pre.conv.6.weight", ch*ch, u(1, 1, ch, ch)...),
			tensor("encoder.pre.out.weight", d*ch, u(ch, d)...),
			tensor("ctc.weight", d*vocab, u(d, vocab)...),
			{Name: "ctc.bias", Dims: u(vocab), Data: []float32{0, 0, 50}},
		}
		for _, n := range []string{"norm_ff1", "norm_attn", "norm_conv", "norm_ff2", "norm_out"} {
			tensors = append(tensors, tensor("encoder.layers.0."+n+".weight", d, d), tensor("encoder.layers.0."+n+".bias", d, d))
		}
		for _, n := range []string{"ff1.linear1", "ff2.linear1"} {
			tensors = append(tensors, tensor("encoder.layers.0."+n+".weight", 4*d*d, u(d, 4*d)...))
		}
		for _, n := range []string{"ff1.linear2", "ff2.linear2"} {
			tensors = append(tensors, tensor("encoder.layers.0."+n+".weight", 4*d*d, u(4*d, d)...))
		}
		for _, n := range []string{"attn.q", "attn.k", "attn.v", "attn.out", "conv.pw2"} {
			tensors = append(tensors, tensor("encoder.layers.0."+n+".weight", d*d, u(d, d)...))
		}
		tensors = append(tensors,
			tensor("encoder.layers.0.conv.pw1.weight", 2*d*d, u(d, 2*d)...),
			tensor("encoder.layers.0.conv.dw.weight", d*kernel, u(kernel, 1, d)...),
		)
		for _, n := range []string{"weight", "bias", "running_mean", "running_var"} {
			tensors = append(tensors, tensor("encoder.layers.0.conv.bn."+n, d, d))
		}
		path := writeTestGGUF(t, map[string]any{"general.architecture": "fastconformer"}, tensors)
		s := model.PresetNemotronSpeech()
		s.Audio.EncoderDim = d
		s.Audio.NumHeads = 2
		s.Audio.ConvKernelSize = kernel
		r := NewAudioModelRunner(g.Driver, g.Engine, nil, s, path)
		require.Len(t, r.Blocks, 1)
		mel := make([][]float32, 8)
		for i := range mel {
			mel[i] = make([]float32, 32)
		}
		text, err := r.Run(context.Background(), mel)
		require.NoError(t, err)
		assert.Empty(t, text)
	})

	t.Run("a full ctc forward pass on a tiny synthetic checkpoint", func(t *testing.T) {
		path := writeTestGGUF(t, map[string]any{"general.architecture": "fastconformer"}, ctcCheckpointTensors(4, 6))
		s := model.PresetNemotronSpeech()
		s.Audio.EncoderDim = 4
		s.Audio.NumHeads = 2
		s.Audio.VocabSize = 6
		s.Audio.BlankID = 5
		r := NewAudioModelRunner(g.Driver, g.Engine, nil, s, path)
		require.NotNil(t, r.SubsamplingW1)
		mel := make([][]float32, 8)
		for i := range mel {
			mel[i] = make([]float32, 16)
		}
		// The synthetic stem lacks the pointwise convs, so the forward pass is
		// expected to stop at the first missing tensor rather than panic.
		_, err := r.Run(context.Background(), mel)
		assert.Error(t, err)
	})
}

func TestAudioModelRunner_Close(t *testing.T) {
	t.Run("nil driver", func(t *testing.T) {
		assert.NoError(t, (&AudioModelRunner{}).Close())
	})

	t.Run("frees the allocated stem and decoder buffers", func(t *testing.T) {
		g := newCPURunnerParts(t)
		runner := NewAudioModelRunner(g.Driver, g.Engine, nil, model.PresetNemotronSpeech(), "")
		var err error
		runner.SubsamplingW1, err = g.Driver.Alloc(64)
		require.NoError(t, err)
		runner.SubsamplingW2, err = g.Driver.Alloc(64)
		require.NoError(t, err)
		runner.SubsamplingDwB2, err = g.Driver.Alloc(64)
		require.NoError(t, err)
		runner.SubsamplingW3, err = g.Driver.Alloc(64)
		require.NoError(t, err)
		runner.SubsamplingDwB3, err = g.Driver.Alloc(64)
		require.NoError(t, err)
		runner.CTCDecoderW, err = g.Driver.Alloc(64)
		require.NoError(t, err)
		assert.NoError(t, runner.Close())
	})

	t.Run("a runner without buffers closes cleanly", func(t *testing.T) {
		g := newCPURunnerParts(t)
		runner := NewAudioModelRunner(g.Driver, g.Engine, nil, model.PresetNemotronSpeech(), "")
		assert.NoError(t, runner.Close())
	})

	t.Run("Close releases every loaded weight", func(t *testing.T) {
		g := newCPURunnerParts(t)
		drv := &freeRecorder{GPUDriver: g.Driver, freed: map[backend.DevicePtr]int{}}
		alloc := func() backend.DevicePtr {
			p, err := drv.Alloc(64)
			require.NoError(t, err)
			return p
		}
		runner := &AudioModelRunner{Driver: drv, Engine: g.Engine, Spec: model.PresetNemotronSpeech()}
		runner.SubsamplingW1, runner.SubsamplingB1 = alloc(), alloc()
		runner.SubsamplingW2, runner.SubsamplingDwB2, runner.SubsamplingPW2, runner.SubsamplingB2 = alloc(), alloc(), alloc(), alloc()
		runner.SubsamplingW3, runner.SubsamplingDwB3, runner.SubsamplingPW3, runner.SubsamplingB3 = alloc(), alloc(), alloc(), alloc()
		runner.SubsamplingProj, runner.SubsamplingProjB = alloc(), alloc()
		runner.CTCDecoderW, runner.CTCDecoderB = alloc(), alloc()
		runner.Blocks = []model.FastConformerWeights{{FFN1W1: alloc(), ConvBNVar: alloc()}, {Wq: alloc()}}
		runner.RNNT = &NemotronRNNTWeights{
			Layers: []NemotronEncoderLayer{{Wq: alloc()}},
		}
		runner.RNNT.Subsampling.OutW = alloc()
		runner.RNNT.Predictor.IHWeight[1] = alloc()
		want := len(drv.allocated)

		require.NoError(t, runner.Close())
		assert.Len(t, drv.freed, want)
		for ptr, n := range drv.freed {
			assert.Equalf(t, 1, n, "buffer %p freed %d times", ptr, n)
		}

		require.NoError(t, runner.Close())
		assert.Len(t, drv.freed, want, "a second Close must free nothing more")
	})

}

// freeRecorder wraps a driver and records every allocation and free, so tests
// can check that each buffer is released exactly once.
type freeRecorder struct {
	backend.GPUDriver
	allocated []backend.DevicePtr
	freed     map[backend.DevicePtr]int
}

func (f *freeRecorder) Alloc(size int64) (backend.DevicePtr, error) {
	p, err := f.GPUDriver.Alloc(size)
	if err == nil {
		f.allocated = append(f.allocated, p)
	}
	return p, err
}

func (f *freeRecorder) Free(p backend.DevicePtr) error {
	f.freed[p]++
	return f.GPUDriver.Free(p)
}

func Test_collectDevicePtrs(t *testing.T) {
	g := newCPURunnerParts(t)

	t.Run("collects nested pointers once and clears them", func(t *testing.T) {
		shared, err := g.Driver.Alloc(8)
		require.NoError(t, err)
		other, err := g.Driver.Alloc(8)
		require.NoError(t, err)
		r := &AudioModelRunner{Driver: g.Driver, SubsamplingW1: shared, SubsamplingB1: shared}
		r.Blocks = []model.FastConformerWeights{{Wq: other}}
		seen := map[backend.DevicePtr]struct{}{}
		collectDevicePtrs(reflect.ValueOf(r).Elem(), seen)
		assert.Len(t, seen, 2)
		assert.Nil(t, r.SubsamplingW1)
		assert.Nil(t, r.Blocks[0].Wq)
		assert.NotNil(t, r.Driver, "the driver is not a weight")
	})
}

// CaptureStream forwards the compiled execution path of the wrapped driver (the embedded interface hides it).
func (f *freeRecorder) CaptureStream(stream backend.Stream, record func() error) (backend.CapturedGraph, error) {
	return f.GPUDriver.(backend.StreamGraphCapturer).CaptureStream(stream, record)
}
