package mlp

import (
	"testing"

	"github.com/siherrmann/modelrunner/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestActivation_String(t *testing.T) {
	assert.Equal(t, "silu", model.TABULAR_ACT_SILU.String())
	assert.Equal(t, "sigmoid", model.TABULAR_ACT_SIGMOID.String())
	assert.Equal(t, "activation(9)", model.TabularActivation(9).String())
}

func TestParseActivation(t *testing.T) {
	for _, a := range []model.TabularActivation{model.TABULAR_ACT_SILU, model.TABULAR_ACT_GELU, model.TABULAR_ACT_GELU_TANH, model.TABULAR_ACT_RELU, model.TABULAR_ACT_SIGMOID} {
		t.Run(a.String(), func(t *testing.T) {
			got, err := model.ParseTabularActivation(a.String())
			require.NoError(t, err)
			assert.Equal(t, a, got)
		})
	}
	t.Run("unknown", func(t *testing.T) {
		_, err := model.ParseTabularActivation("tanhh")
		assert.Error(t, err)
	})
}

func TestDefaultAdamW(t *testing.T) {
	p := DefaultAdamW()
	assert.Equal(t, float32(1e-3), p.LR)
	assert.Equal(t, float32(0.9), p.Beta1)
}
