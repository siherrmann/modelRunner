package llm

import (
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/formats"
)

func TestAlignBlob(t *testing.T) {
	for off, want := range map[int64]int64{0: 0, 1: 256, 256: 256, 257: 512} {
		t.Run(fmt.Sprint(off), func(t *testing.T) { assert.Equal(t, want, alignBlob(off)) })
	}
}

func TestNewRoleLayout(t *testing.T) {
	got := newRoleLayout(formats.ModelConfig{EmbeddingDim: 8, HeadCount: 2, RoutedExperts: 4, RoutedExpertsUsed: 2, RMSNormEPS: 1e-6}, 3, 99)
	t.Run("the numbers of the model", func(t *testing.T) {
		assert.Equal(t, []int{8, 2, 4, 2, 3}, []int{got.HiddenDim, got.NumHeads, got.NumExperts, got.ExpertsUsed, got.RefKVLayer})
		assert.EqualValues(t, 99, got.TotalBytes)
		assert.NotNil(t, got.Extra)
	})
	t.Run("no weight is placed", func(t *testing.T) {
		v := reflect.ValueOf(got)
		for i := range v.NumField() {
			// an offset of a later architecture that is not set here would point at the start of the blob
			if name := v.Type().Field(i).Name; strings.HasSuffix(name, "Offset") && v.Field(i).Kind() == reflect.Int64 {
				assert.EqualValues(t, -1, v.Field(i).Int(), name)
			}
		}
	})
}

func TestTensorElems(t *testing.T) {
	t.Run("the product of the dims", func(t *testing.T) { assert.Equal(t, 24, tensorElems(formats.TensorInfo{Dims: []uint64{2, 3, 4}})) })
	t.Run("a scalar", func(t *testing.T) { assert.Equal(t, 1, tensorElems(formats.TensorInfo{})) })
}

func TestGgmlGEMMQuant(t *testing.T) {
	for typ, want := range map[uint32]backend.QuantType{
		0: backend.QUANT_FP_32, 1: backend.QUANT_FP_16, 2: backend.QUANT_Q_4_0, 3: backend.QUANT_Q_4_1, 8: backend.QUANT_Q_8_0,
		12: backend.QUANT_Q_4_K, 13: backend.QUANT_Q_5_K, 14: backend.QUANT_Q_6_K, 30: backend.QUANT_BF_16, 142: backend.QUANT_PQ_2_0,
	} {
		t.Run(fmt.Sprint("type ", typ), func(t *testing.T) {
			got, ok := ggmlGEMMQuant(typ)
			assert.True(t, ok)
			assert.Equal(t, want, got)
		})
	}
	t.Run("a type no kernel reads", func(t *testing.T) {
		_, ok := ggmlGEMMQuant(39)
		assert.False(t, ok)
	})
}
