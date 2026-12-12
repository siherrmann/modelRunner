package audio

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core"
)

// hostLinear computes out = w[outDim,inDim] * in + b.
func hostLinear(w, in, b []float32, outDim, inDim int) []float32 {
	out := make([]float32, outDim)
	for o := 0; o < outDim; o++ {
		var s float32
		for i := 0; i < inDim; i++ {
			s += w[o*inDim+i] * in[i]
		}
		if b != nil {
			s += b[o]
		}
		out[o] = s
	}
	return out
}

func TestNemotronJointStep(t *testing.T) {
	ctx := newNemotronTestCtx(t)
	drv := ctx.Driver
	const encoderDim, predHidden, jointDim, vocabSize = 16, 8, 12, 6

	t.Run("matches a host reference of enc+pred, relu, output projection", func(t *testing.T) {
		tiny := newTinyRNNT(t, drv)
		j := &tiny.w.Joint
		dEnc := uploadRand(t, drv, encoderDim, 31)
		dPred := uploadRand(t, drv, predHidden, 32)

		logitsPtr, err := NemotronJointStep(ctx, dEnc, dPred, j, encoderDim, predHidden, jointDim, vocabSize)
		require.NoError(t, err)
		got := readTensor(t, drv, logitsPtr, vocabSize)

		enc := readTensor(t, drv, dEnc, encoderDim)
		pred := readTensor(t, drv, dPred, predHidden)
		ep := hostLinear(readTensor(t, drv, j.EncW, jointDim*encoderDim), enc, readTensor(t, drv, j.EncB, jointDim), jointDim, encoderDim)
		pp := hostLinear(readTensor(t, drv, j.PredW, jointDim*predHidden), pred, readTensor(t, drv, j.PredB, jointDim), jointDim, predHidden)
		sum := make([]float32, jointDim)
		for i := range sum {
			sum[i] = ep[i] + pp[i]
			if sum[i] < 0 {
				sum[i] = 0
			}
		}
		want := hostLinear(readTensor(t, drv, j.OutW, vocabSize*jointDim), sum, readTensor(t, drv, j.OutB, vocabSize), vocabSize, jointDim)
		assertAllClose(t, want, got, 1e-4)
	})

	t.Run("biases are optional", func(t *testing.T) {
		tiny := newTinyRNNT(t, drv)
		j := tiny.w.Joint
		j.EncB, j.PredB, j.OutB = nil, nil, nil
		dEnc := uploadRand(t, drv, encoderDim, 33)
		dPred := uploadRand(t, drv, predHidden, 34)
		logitsPtr, err := NemotronJointStep(ctx, dEnc, dPred, &j, encoderDim, predHidden, jointDim, vocabSize)
		require.NoError(t, err)

		enc := readTensor(t, drv, dEnc, encoderDim)
		pred := readTensor(t, drv, dPred, predHidden)
		ep := hostLinear(readTensor(t, drv, j.EncW, jointDim*encoderDim), enc, nil, jointDim, encoderDim)
		pp := hostLinear(readTensor(t, drv, j.PredW, jointDim*predHidden), pred, nil, jointDim, predHidden)
		sum := make([]float32, jointDim)
		for i := range sum {
			if v := ep[i] + pp[i]; v > 0 {
				sum[i] = v
			}
		}
		want := hostLinear(readTensor(t, drv, j.OutW, vocabSize*jointDim), sum, nil, vocabSize, jointDim)
		assertAllClose(t, want, readTensor(t, drv, logitsPtr, vocabSize), 1e-4)
	})

	t.Run("the relu clamps negative pre-activations", func(t *testing.T) {
		tiny := newTinyRNNT(t, drv)
		j := tiny.w.Joint
		// Zero projections and a strongly negative encoder bias: the relu
		// output is zero, so the logits equal the output bias.
		j.EncW = uploadFloats(t, drv, make([]float32, jointDim*encoderDim))
		j.PredW = uploadFloats(t, drv, make([]float32, jointDim*predHidden))
		neg := make([]float32, jointDim)
		for i := range neg {
			neg[i] = -5
		}
		j.EncB = uploadFloats(t, drv, neg)
		j.PredB = uploadFloats(t, drv, make([]float32, jointDim))
		outB := []float32{1, 2, 3, 4, 5, 6}
		j.OutB = uploadFloats(t, drv, outB)
		logitsPtr, err := NemotronJointStep(ctx, uploadRand(t, drv, encoderDim, 1), uploadRand(t, drv, predHidden, 2), &j, encoderDim, predHidden, jointDim, vocabSize)
		require.NoError(t, err)
		assertAllClose(t, outB, readTensor(t, drv, logitsPtr, vocabSize), 1e-5)
	})

	t.Run("fails without a math engine", func(t *testing.T) {
		_, err := NemotronJointStep(core.GPUContext{}, nil, nil, &NemotronJointWeights{}, encoderDim, predHidden, jointDim, vocabSize)
		assert.ErrorContains(t, err, "MathEngine")
	})
}
