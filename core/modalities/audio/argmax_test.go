package audio

import (
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func Test_deviceArgMax(t *testing.T) {
	ctx := newNemotronTestCtx(t)
	drv := ctx.Driver

	t.Run("returns the largest logit of every row", func(t *testing.T) {
		logits := []float32{
			0, 10, 0, 0,
			9, 0, 0, 1,
			0, 0, 0, 7,
			-5, -4, -6, -9,
		}
		d := uploadFloats(t, drv, logits)
		ids, err := deviceArgMax(ctx, d, 4, 4)
		require.NoError(t, err)
		assert.Equal(t, []int32{1, 0, 3, 1}, ids)
	})

	t.Run("a single row of a vocabulary-sized buffer", func(t *testing.T) {
		logits := make([]float32, 5000)
		logits[4321] = 3
		d := uploadFloats(t, drv, logits)
		ids, err := deviceArgMax(ctx, d, 1, 5000)
		require.NoError(t, err)
		assert.Equal(t, []int32{4321}, ids)
	})

	t.Run("a context without an engine is an error", func(t *testing.T) {
		d := uploadFloats(t, drv, []float32{1, 2})
		bare := ctx
		bare.Weights = nil
		_, err := deviceArgMax(bare, d, 1, 2)
		assert.Error(t, err)
	})
}

// deviceArgMax returns the top-1 index of every row of the [rows][vocab] logits buffer (test helper over the recorded reduction).
func deviceArgMax(ctx core.GPUContext, dLogits backend.DevicePtr, rows, vocab int) ([]int32, error) {
	out, err := runOnce(ctx, []backend.DevicePtr{dLogits}, int64(rows*4), func(r *rec, in []backend.DevicePtr) (backend.DevicePtr, error) {
		return recArgMax(r, in[0], rows, vocab)
	})
	if err != nil {
		return nil, err
	}
	defer ctx.FreeBuf(out)
	ids := make([]int32, rows)
	return ids, backend.ReadSlice(ctx.Driver, out, ids)
}
