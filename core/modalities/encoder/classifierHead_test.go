package encoder

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core/formats/safetensors"
)

// TODO: add comment
func classifierFixtureCheckpoint(t *testing.T, numLabels, hiddenDim int, withBias bool) *safetensors.SafetensorsExtractor {
	t.Helper()

	f32Bytes := func(n int) []byte {
		out := make([]byte, n*4)
		for i := 0; i < n; i++ {
			bits := math.Float32bits(float32(i))
			out[i*4+0] = byte(bits)
			out[i*4+1] = byte(bits >> 8)
			out[i*4+2] = byte(bits >> 16)
			out[i*4+3] = byte(bits >> 24)
		}
		return out
	}

	rawMap := map[string]struct {
		Dtype string
		Shape []uint64
		Raw   []byte
	}{
		"classifier.weight": {Dtype: "F32", Shape: []uint64{uint64(numLabels), uint64(hiddenDim)}, Raw: f32Bytes(numLabels * hiddenDim)},
	}
	if withBias {
		rawMap["classifier.bias"] = struct {
			Dtype string
			Shape []uint64
			Raw   []byte
		}{Dtype: "F32", Shape: []uint64{uint64(numLabels)}, Raw: f32Bytes(numLabels)}
	}

	buf := buildSyntheticSafetensors(t, rawMap)
	reader, err := safetensors.ParseBytes(buf)
	require.NoError(t, err)
	t.Cleanup(func() { reader.Close() })
	return safetensors.NewSafetensorsExtractor(reader)
}

func TestLoadClassifierHead(t *testing.T) {
	t.Run("loads weight and bias matching the fixture's element-index values exactly", func(t *testing.T) {
		const numLabels, hiddenDim = 3, 4
		ext := classifierFixtureCheckpoint(t, numLabels, hiddenDim, true)
		_, _, drv := newTestGPU(t)

		head, err := LoadClassifierHead(drv, ext, hiddenDim)
		require.NoError(t, err)
		defer head.Close()
		assert.Equal(t, hiddenDim, head.HiddenDim)
		assert.Equal(t, numLabels, head.NumLabels)

		wantW := make([]float32, numLabels*hiddenDim)
		for i := range wantW {
			wantW[i] = float32(i)
		}
		gotW := make([]float32, numLabels*hiddenDim)
		require.NoError(t, backend.ReadSlice(drv, head.dClassifierW, gotW))
		assert.Equal(t, wantW, gotW)

		wantB := []float32{0, 1, 2}
		gotB := make([]float32, numLabels)
		require.NoError(t, backend.ReadSlice(drv, head.dClassifierB, gotB))
		assert.Equal(t, wantB, gotB)
	})

	t.Run("no classifier.bias tensor leaves dClassifierB nil", func(t *testing.T) {
		const numLabels, hiddenDim = 2, 4
		ext := classifierFixtureCheckpoint(t, numLabels, hiddenDim, false)
		_, _, drv := newTestGPU(t)

		head, err := LoadClassifierHead(drv, ext, hiddenDim)
		require.NoError(t, err)
		defer head.Close()
		assert.Nil(t, head.dClassifierB)
	})

	t.Run("no classifier tensor in the checkpoint errors", func(t *testing.T) {
		ext := bertFixtureCheckpoint(t)
		_, _, drv := newTestGPU(t)
		_, err := LoadClassifierHead(drv, ext, 8)
		assert.Error(t, err)
	})

	t.Run("wrong-rank classifier.weight errors instead of panicking", func(t *testing.T) {
		buf := buildSyntheticSafetensors(t, map[string]struct {
			Dtype string
			Shape []uint64
			Raw   []byte
		}{
			"classifier.weight": {Dtype: "F32", Shape: []uint64{8}, Raw: make([]byte, 8*4)},
		})
		reader, err := safetensors.ParseBytes(buf)
		require.NoError(t, err)
		t.Cleanup(func() { reader.Close() })
		ext := safetensors.NewSafetensorsExtractor(reader)
		_, _, drv := newTestGPU(t)

		_, err = LoadClassifierHead(drv, ext, 8)
		assert.Error(t, err)
	})

	t.Run("hiddenDim mismatch against classifier.weight's own shape errors", func(t *testing.T) {
		ext := classifierFixtureCheckpoint(t, 3, 4, true)
		_, _, drv := newTestGPU(t)
		_, err := LoadClassifierHead(drv, ext, 8)
		assert.Error(t, err)
	})
}

// TODO: add comment
func TestClassifierHead_ApplyDevice(t *testing.T) {
	ctx, eng, drv := newTestGPU(t)

	t.Run("applies y = x @ W^T + b", func(t *testing.T) {
		dW, err := backend.AllocSlice(drv, []float32{1, 2, 3, 4})
		require.NoError(t, err)
		dB, err := backend.AllocSlice(drv, []float32{0.5, -0.5})
		require.NoError(t, err)
		h := &ClassifierHead{HiddenDim: 2, NumLabels: 2, dClassifierW: dW, dClassifierB: dB, drv: drv}
		defer h.Close()

		dX, err := backend.AllocSlice(drv, []float32{1, 1})
		require.NoError(t, err)
		dOut, err := h.ApplyDevice(ctx, eng, dX)
		require.NoError(t, err)
		got := make([]float32, 2)
		require.NoError(t, backend.ReadSlice(drv, dOut, got))
		drv.Free(dOut)

		assert.InDeltaSlice(t, []float32{3.5, 6.5}, got, 1e-6)
	})

	t.Run("nil bias adds nothing", func(t *testing.T) {
		dW, err := backend.AllocSlice(drv, []float32{2, 3})
		require.NoError(t, err)
		h := &ClassifierHead{HiddenDim: 2, NumLabels: 1, dClassifierW: dW, dClassifierB: nil, drv: drv}
		defer h.Close()

		dX, err := backend.AllocSlice(drv, []float32{1, 2})
		require.NoError(t, err)
		dOut, err := h.ApplyDevice(ctx, eng, dX)
		require.NoError(t, err)
		got := make([]float32, 1)
		require.NoError(t, backend.ReadSlice(drv, dOut, got))
		drv.Free(dOut)

		assert.InDeltaSlice(t, []float32{8}, got, 1e-6)
	})
}

func TestClassifierHead_Close(t *testing.T) {
	t.Run("releases weight and bias buffers", func(t *testing.T) {
		_, _, drv := newTestGPU(t)
		dW, err := backend.AllocSlice(drv, []float32{1, 2})
		require.NoError(t, err)
		dB, err := backend.AllocSlice(drv, []float32{3})
		require.NoError(t, err)
		h := &ClassifierHead{HiddenDim: 2, NumLabels: 1, dClassifierW: dW, dClassifierB: dB, drv: drv}
		assert.NotPanics(t, h.Close)
	})

	t.Run("nil bias is tolerated", func(t *testing.T) {
		_, _, drv := newTestGPU(t)
		dW, err := backend.AllocSlice(drv, []float32{1, 2})
		require.NoError(t, err)
		h := &ClassifierHead{HiddenDim: 2, NumLabels: 1, dClassifierW: dW, drv: drv}
		assert.NotPanics(t, h.Close)
	})

	t.Run("a head without a driver is a no-op", func(t *testing.T) {
		h := &ClassifierHead{}
		assert.NotPanics(t, h.Close)
	})
}
