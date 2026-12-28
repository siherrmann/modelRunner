package llm

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
)

// ramp is n values between -1 and 1.
func ramp(n int) []float32 {
	values := make([]float32, n)
	for i := range values {
		values[i] = float32(i%16)/8 - 1
	}
	return values
}

// storedAs is a matrix of ramp values stored as type typ.
func storedAs(t *testing.T, typ uint32, cols, rows int) formats.TensorInfo {
	t.Helper()
	data := make([]byte, newDeviceWeight(typ, cols*rows).bytes)
	require.NoError(t, encodeWeights(ramp(cols*rows), typ, data))
	return formats.TensorInfo{Name: "w", Type: typ, Dims: []uint64{uint64(cols), uint64(rows)}, Data: data}
}

func TestParseWeightQuant(t *testing.T) {
	t.Run("the checkpoint's own", func(t *testing.T) {
		assert.Equal(t, weightQuant{}, quantOf(t, ""))
		assert.Equal(t, weightQuant{name: "native", native: true}, quantOf(t, "native"))
	})
	t.Run("a format, then the larger ones", func(t *testing.T) {
		assert.Equal(t, []uint32{12, 3, 14, 8}, quantOf(t, "q4_k").types)
		assert.Equal(t, []uint32{3, 14, 8}, quantOf(t, "q4_1").types)
		assert.Equal(t, []uint32{14, 8}, quantOf(t, "q6_k").types)
		assert.Equal(t, []uint32{8}, quantOf(t, "q8_0").types)
	})
	t.Run("an unknown one", func(t *testing.T) {
		_, err := parseWeightQuant("q3_k")
		assert.ErrorContains(t, err, "native, q4_k, q4_1, q6_k, q8_0")
	})
}

func TestWeightQuant_smaller(t *testing.T) {
	t.Run("a format without kernels is passed over", func(t *testing.T) {
		got := quantOf(t, "q4_k").smaller(1, 2, 256, func(typ uint32) bool { return typ == 8 })
		assert.Equal(t, uint32(8), got)
	})
	t.Run("no kernels at all", func(t *testing.T) {
		assert.Equal(t, uint32(1), quantOf(t, "q4_k").smaller(1, 2, 256, func(uint32) bool { return false }))
	})
}

func TestWeightQuant_weight(t *testing.T) {
	for _, c := range []struct {
		name, quant string
		stored      uint32
		cols        int
		want        uint32
	}{
		{"stays as stored", "", 8, 256, 8},
		{"a quantized weight gets smaller", "q4_k", 8, 256, 12},
		{"fp32 gets smaller", "q6_k", 0, 256, 14},
		{"never larger", "q8_0", 12, 256, 12},
		{"the same", "q4_k", 12, 256, 12},
		{"Q4_1 is larger than Q4_K", "q4_k", 3, 256, 12},
		{"rows of half a K block take Q4_1", "q4_k", 8, 128, 3},
		{"rows for which only Q8_0 is left", "q6_k", 1, 96, 8},
		{"rows that are no blocks", "q4_k", 0, 20, 0},
	} {
		t.Run(c.name, func(t *testing.T) {
			info := storedAs(t, c.stored, c.cols, 4)
			got := quantOf(t, c.quant).weight(info, c.cols)
			assert.Equal(t, c.want, got.typ)
			assert.Equal(t, newDeviceWeight(c.want, 4*c.cols), got)
		})
	}
	other := formats.TensorInfo{Type: 39, Dims: []uint64{256, 4}, Data: make([]byte, 544)}
	t.Run("a type no kernel reads becomes Q8_0 or what is asked for", func(t *testing.T) {
		assert.Equal(t, uint32(8), weightQuant{}.weight(other, 256).typ)
		assert.Equal(t, uint32(12), quantOf(t, "q4_k").weight(other, 256).typ)
	})
	t.Run("and fp32 if its rows are no blocks", func(t *testing.T) {
		assert.Equal(t, uint32(0), quantOf(t, "q4_k").weight(other, 20).typ)
	})
	t.Run("rows of unknown width stay", func(t *testing.T) {
		assert.Equal(t, uint32(8), quantOf(t, "q4_k").weight(storedAs(t, 8, 256, 4), 0).typ)
	})
}

func TestWeightQuant_values(t *testing.T) {
	t.Run("Q8_0, or smaller if asked for", func(t *testing.T) {
		assert.Equal(t, deviceWeight{8, backend.QUANT_Q_8_0, 544}, weightQuant{}.values(512, 256))
		assert.Equal(t, deviceWeight{12, backend.QUANT_Q_4_K, 288}, quantOf(t, "q4_k").values(512, 256))
	})
}

func TestNewDeviceWeight(t *testing.T) {
	t.Run("whole blocks", func(t *testing.T) {
		assert.Equal(t, deviceWeight{0, backend.QUANT_FP_32, 12}, newDeviceWeight(0, 3))
		assert.Equal(t, deviceWeight{8, backend.QUANT_Q_8_0, 68}, newDeviceWeight(8, 33))
	})
}

func TestIsGEMMType(t *testing.T) {
	t.Run("every format weights are converted to", func(t *testing.T) {
		for _, typ := range weightQuantTypes {
			assert.True(t, isGEMMType(typ))
		}
		assert.False(t, isGEMMType(39))
	})
}

func TestEncodeWeights(t *testing.T) {
	t.Run("a format nothing is converted to", func(t *testing.T) {
		assert.Error(t, encodeWeights(ramp(32), 39, make([]byte, 17)))
	})
}

func TestConvertWeights(t *testing.T) {
	values := ramp(1024)
	t.Run("the same format is copied", func(t *testing.T) {
		dst := make([]byte, 4)
		require.NoError(t, convertWeights(39, []byte{1, 2, 3, 4}, 39, dst, 0))
		assert.Equal(t, []byte{1, 2, 3, 4}, dst)
	})
	for to := range weightEncoders {
		t.Run("fp32 to "+weightFormatNames[to], func(t *testing.T) {
			dst := make([]byte, newDeviceWeight(to, len(values)).bytes)
			require.NoError(t, convertWeights(0, sliceAsBytes(values), to, dst, len(values)))
			back := make([]float32, len(values))
			require.NoError(t, formats.DequantizeTensor(formats.TensorInfo{Type: to, Data: dst}, sliceAsBytes(back)))
			assert.InDeltaSlice(t, values, back, 0.1)
		})
	}
	t.Run("a format nothing is converted to", func(t *testing.T) {
		assert.Error(t, convertWeights(0, sliceAsBytes(values), 39, make([]byte, 17), 32))
	})
	t.Run("a format nobody can read", func(t *testing.T) {
		assert.Error(t, convertWeights(999, sliceAsBytes(values), 8, make([]byte, 34), 32))
	})
}

func TestConvertTensor(t *testing.T) {
	t.Run("in chunks as in one go", func(t *testing.T) {
		info := storedAs(t, 8, 512, 700)
		for _, to := range []uint32{3, 12, 14} {
			got, want := make([]byte, newDeviceWeight(to, 512*700).bytes), make([]byte, newDeviceWeight(to, 512*700).bytes)
			require.NoError(t, convertTensor(info, 512, to, got))
			require.NoError(t, convertWeights(8, info.Data, to, want, 512*700))
			assert.Equal(t, want, got, weightFormatNames[to])
		}
	})
	t.Run("a vector", func(t *testing.T) {
		dst := make([]byte, 32*4)
		require.NoError(t, convertTensor(storedAs(t, 1, 32, 1), 0, 0, dst))
		assert.Equal(t, sliceAsBytes(ramp(32)), dst)
	})
	t.Run("nothing", func(t *testing.T) {
		assert.NoError(t, convertTensor(formats.TensorInfo{Dims: []uint64{0}}, 0, 8, nil))
	})
	t.Run("a failure names the tensor", func(t *testing.T) {
		info := formats.TensorInfo{Name: "w", Type: 999, Dims: []uint64{32, 2}, Data: make([]byte, 64)}
		assert.ErrorContains(t, convertTensor(info, 32, 8, make([]byte, 68)), "converting w to Q8_0")
	})
}

func TestRowWidth(t *testing.T) {
	info := formats.TensorInfo{Dims: []uint64{8, 32}}
	t.Run("GGUF names it first", func(t *testing.T) {
		assert.Equal(t, 8, rowWidth(extractorMock(t, formats.ModelConfig{}, nil), info))
	})
	t.Run("safetensors last", func(t *testing.T) {
		assert.Equal(t, 32, rowWidth(&safetensors.SafetensorsExtractor{}, info))
	})
	t.Run("no shape", func(t *testing.T) {
		assert.Zero(t, rowWidth(&safetensors.SafetensorsExtractor{}, formats.TensorInfo{}))
	})
}

func TestKeptWeight(t *testing.T) {
	t.Run("without a shape", func(t *testing.T) {
		info, cols, kept := keptWeight(extractorMock(t, formats.ModelConfig{}, nil), quantOf(t, "q4_k"), formats.TensorInfo{Type: 39}, make([]byte, 17), 128)
		assert.Equal(t, 32, tensorElems(info))
		assert.Zero(t, cols)
		assert.Equal(t, newDeviceWeight(0, 32), kept)
	})
}

func TestKeepTensor(t *testing.T) {
	ex := extractorMock(t, formats.ModelConfig{}, nil)
	t.Run("as stored", func(t *testing.T) {
		stored := storedAs(t, 3, 256, 2)
		info, quant, err := keepTensor(ex, weightQuant{}, stored)
		require.NoError(t, err)
		assert.Equal(t, backend.QUANT_Q_4_1, quant)
		assert.Equal(t, stored, info)
	})
	t.Run("converted", func(t *testing.T) {
		info, quant, err := keepTensor(ex, quantOf(t, "q4_k"), storedAs(t, 8, 256, 2))
		require.NoError(t, err)
		assert.Equal(t, backend.QUANT_Q_4_K, quant)
		assert.Equal(t, uint32(12), info.Type)
		assert.Len(t, info.Data, 288)
	})
	t.Run("a type nobody can read", func(t *testing.T) {
		_, _, err := keepTensor(ex, weightQuant{}, formats.TensorInfo{Type: 999, Dims: []uint64{32}, Data: make([]byte, 8)})
		assert.Error(t, err)
	})
}
