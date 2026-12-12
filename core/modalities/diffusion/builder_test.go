package diffusion

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/model"
)

func TestNewPipelineBuilder(t *testing.T) {
	bmr := newCPUBase(t)

	t.Run("nil spec falls back to the SD1.5 preset and nil reader has no resolver", func(t *testing.T) {
		builder := NewPipelineBuilder(bmr, nil, nil)
		require.NotNil(t, builder)
		require.NotNil(t, builder.Spec)
		assert.Equal(t, model.PresetSD15(), builder.Spec)
		assert.Nil(t, builder.Resolver)
		assert.Nil(t, builder.Reader)
		assert.Same(t, bmr, builder.Base)
	})

	t.Run("an explicit spec is kept", func(t *testing.T) {
		spec := model.PresetSD15()
		builder := NewPipelineBuilder(bmr, nil, spec)
		assert.Same(t, spec, builder.Spec)
	})

	t.Run("a reader yields a resolver", func(t *testing.T) {
		reader := parseTinyGGUF(t, map[string][]float32{"a.weight": {1, 2}})
		builder := NewPipelineBuilder(bmr, reader, nil)
		assert.NotNil(t, builder.Resolver)
		assert.Same(t, reader, builder.Reader)
	})
}

func TestPipelineBuilder_BuildCLIPTextEncoder(t *testing.T) {
	bmr := newCPUBase(t)
	builder := NewPipelineBuilder(bmr, nil, nil)

	clip := builder.BuildCLIPTextEncoder()
	require.NotNil(t, clip)
	defer clip.Close()
	assert.Same(t, builder.Spec, clip.Spec)
	assert.Equal(t, builder.Resolver, clip.Resolver)
	assert.NotNil(t, clip.Weights)
}

func TestPipelineBuilder_BuildVAEDecoder(t *testing.T) {
	bmr := newCPUBase(t)
	builder := NewPipelineBuilder(bmr, nil, nil)

	vae := builder.BuildVAEDecoder()
	require.NotNil(t, vae)
	defer vae.Close()
	assert.Same(t, builder.Spec, vae.Spec)
	assert.NotNil(t, vae.Weights)
}

func TestPipelineBuilder_BuildUNetDenoisingRunner(t *testing.T) {
	bmr := newCPUBase(t)
	reader := parseTinyGGUF(t, map[string][]float32{"a.weight": {1, 2}})
	builder := NewPipelineBuilder(bmr, reader, nil)

	unet := builder.BuildUNetDenoisingRunner()
	require.NotNil(t, unet)
	defer unet.Close()
	assert.Same(t, builder.Spec, unet.Spec)
	assert.Equal(t, builder.Resolver, unet.Resolver)
	assert.NotNil(t, unet.Weights)
}
