package llm

import (
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats"
)

const (
	pleTestLayers = 2
	pleTestHidden = 8
	pleTestDim    = 4
	pleTestVocab  = 5
)

// pleTokenDims is the GGUF shape of the toy token table, innermost first: rows of layers*pleDim values, one per token.
var pleTokenDims = []uint64{pleTestLayers * pleTestDim, pleTestVocab}

// pleTables are the three tables of a toy PLE with recognisable values.
type pleTables struct {
	emb  [][]float32 // [vocab][layers*pleDim]
	proj [][]float32 // [layers*pleDim][hidden]
	norm []float32   // [pleDim]
}

func newPLETables() pleTables {
	per := pleTestLayers * pleTestDim
	t := pleTables{norm: make([]float32, pleTestDim)}
	for v := 0; v < pleTestVocab; v++ {
		row := make([]float32, per)
		for i := range row {
			row[i] = 0.1*float32(v+1) + 0.01*float32(i)
		}
		t.emb = append(t.emb, row)
	}
	for j := 0; j < per; j++ {
		row := make([]float32, pleTestHidden)
		for k := range row {
			row[k] = 0.05 * float32((j+k)%5-2)
		}
		t.proj = append(t.proj, row)
	}
	for d := range t.norm {
		t.norm[d] = 1 + 0.1*float32(d)
	}
	return t
}

func flat(rows [][]float32) []float32 {
	var out []float32
	for _, r := range rows {
		out = append(out, r...)
	}
	return out
}

func (p pleTables) tensors() map[string]formats.TensorInfo {
	return map[string]formats.TensorInfo{
		"per_layer_token_embd.weight": {Name: "per_layer_token_embd.weight", Dims: pleTokenDims, Data: sliceAsBytes(flat(p.emb))},
		"per_layer_model_proj.weight": {Name: "per_layer_model_proj.weight", Dims: []uint64{pleTestHidden, pleTestLayers * pleTestDim}, Data: sliceAsBytes(flat(p.proj))},
		"per_layer_proj_norm.weight":  {Name: "per_layer_proj_norm.weight", Dims: []uint64{pleTestDim}, Data: sliceAsBytes(p.norm)},
	}
}

// newTestPLE builds an embedder over the toy tables on the CPU backend.
func newTestPLE(t *testing.T, g *gpuer.Gpuer, tensors map[string]formats.TensorInfo) *PerLayerEmbedder {
	t.Helper()
	ext := extractorMock(t, formats.ModelConfig{}, tensors)
	ple, err := NewPerLayerEmbedder(g, ext, pleTestLayers, pleTestHidden, pleTestDim, 1e-6)
	require.NoError(t, err)
	require.NotNil(t, ple)
	t.Cleanup(func() { ple.Close() })
	return ple
}

// streamFailDriver cannot create streams.
type streamFailDriver struct{ backend.GPUDriver }

func (streamFailDriver) CreateStream() (backend.Stream, error) { return nil, errors.New("no stream") }

func TestNewPerLayerEmbedder(t *testing.T) {
	g, _ := newCPUCtx(t)

	t.Run("a nil gpuer or a gpuer without a driver is an error", func(t *testing.T) {
		ext := extractorMock(t, formats.ModelConfig{}, nil)
		_, err := NewPerLayerEmbedder(nil, ext, 2, 64, 16, 1e-6)
		assert.Error(t, err)
		_, err = NewPerLayerEmbedder(&gpuer.Gpuer{}, ext, 2, 64, 16, 1e-6)
		assert.Error(t, err)
	})
	t.Run("a checkpoint without a PLE table has no embedder", func(t *testing.T) {
		ext := extractorMock(t, formats.ModelConfig{}, map[string]formats.TensorInfo{})
		ple, err := NewPerLayerEmbedder(g, ext, 2, 64, 16, 1e-6)
		assert.NoError(t, err)
		assert.Nil(t, ple)
	})
	t.Run("an empty table counts as missing", func(t *testing.T) {
		ext := extractorMock(t, formats.ModelConfig{}, map[string]formats.TensorInfo{"per_layer_token_embd.weight": {Name: "x"}})
		ple, err := NewPerLayerEmbedder(g, ext, 2, 64, 16, 1e-6)
		assert.NoError(t, err)
		assert.Nil(t, ple)
	})
	t.Run("uploads all three tables of a float32 checkpoint", func(t *testing.T) {
		ple := newTestPLE(t, g, newPLETables().tensors())
		assert.NotNil(t, ple.PerLayerTokenEmbd())
		assert.NotNil(t, ple.PerLayerModelProj())
		assert.NotNil(t, ple.PerLayerProjNorm())
		assert.Equal(t, backend.QUANT_FP_32, ple.TokenEmbdQuantType())
		assert.False(t, ple.tokenEmbdQuantized)
		assert.Equal(t, pleTestDim, ple.PLEDim())
		assert.Equal(t, pleTestLayers, ple.NumLayers())
	})
	t.Run("a table that is the only tensor present is enough", func(t *testing.T) {
		tensors := newPLETables().tensors()
		delete(tensors, "per_layer_model_proj.weight")
		delete(tensors, "per_layer_proj_norm.weight")
		ple := newTestPLE(t, g, tensors)
		assert.Nil(t, ple.PerLayerModelProj())
		assert.Nil(t, ple.PerLayerProjNorm())
	})
	t.Run("reads the HuggingFace tensor names too", func(t *testing.T) {
		tab := newPLETables().tensors()
		alt := map[string]formats.TensorInfo{
			"model.language_model.embed_tokens_per_layer.weight":     tab["per_layer_token_embd.weight"],
			"model.language_model.per_layer_model_projection.weight": tab["per_layer_model_proj.weight"],
			"model.language_model.per_layer_projection_norm.weight":  tab["per_layer_proj_norm.weight"],
		}
		ple := newTestPLE(t, g, alt)
		assert.NotNil(t, ple.PerLayerTokenEmbd())
		assert.NotNil(t, ple.PerLayerModelProj())
		assert.NotNil(t, ple.PerLayerProjNorm())
	})
	t.Run("zero PLE width and epsilon take their defaults", func(t *testing.T) {
		ext := extractorMock(t, formats.ModelConfig{}, newPLETables().tensors())
		ple, err := NewPerLayerEmbedder(g, ext, pleTestLayers, pleTestHidden, 0, 0)
		require.NoError(t, err)
		defer ple.Close()
		assert.Equal(t, 256, ple.PLEDim())
		assert.InDelta(t, 1e-6, float64(ple.eps), 1e-12)
	})
	t.Run("the token table type selects its quantization", func(t *testing.T) {
		for _, tc := range []struct {
			typ       uint32
			want      backend.QuantType
			quantized bool
		}{
			{0, backend.QUANT_FP_32, false},
			{1, backend.QUANT_FP_16, true},
			{8, backend.QUANT_Q_8_0, true},
			{12, backend.QUANT_Q_4_K, true},
			{13, backend.QUANT_Q_5_K, true},
			{14, backend.QUANT_Q_6_K, true},
			{30, backend.QUANT_BF_16, true},
			{2, backend.QUANT_Q_4_0, true},
		} {
			data := make([]byte, core.FormatBytes(tc.want, pleTestVocab*pleTestLayers*pleTestDim, pleTestLayers*pleTestDim))
			tensors := map[string]formats.TensorInfo{"per_layer_token_embd.weight": {Type: tc.typ, Dims: pleTokenDims, Data: data}}
			ple := newTestPLE(t, g, tensors)
			assert.Equal(t, tc.want, ple.TokenEmbdQuantType(), "type %d", tc.typ)
			assert.Equal(t, tc.quantized, ple.tokenEmbdQuantized, "type %d", tc.typ)
		}
	})
	t.Run("half precision projection and norm are dequantized to float32", func(t *testing.T) {
		per := pleTestLayers * pleTestDim
		for _, typ := range []uint32{1, 30} {
			tensors := map[string]formats.TensorInfo{
				"per_layer_token_embd.weight": {Type: 0, Dims: []uint64{uint64(per)}, Data: make([]byte, per*4)},
				"per_layer_model_proj.weight": {Type: typ, Data: make([]byte, per*pleTestHidden*2)},
				"per_layer_proj_norm.weight":  {Type: typ, Data: make([]byte, pleTestDim*2)},
			}
			ple := newTestPLE(t, g, tensors)
			assert.NotNil(t, ple.PerLayerModelProj(), "type %d", typ)
			assert.NotNil(t, ple.PerLayerProjNorm(), "type %d", typ)
			assert.Equal(t, int64(per*pleTestHidden*4), ple.PerLayerModelProj().Size(), "the projection is float32 after dequantization")
			assert.Equal(t, int64(pleTestDim*4), ple.PerLayerProjNorm().Size())
		}
	})
	t.Run("a failing allocation of the token table is an error", func(t *testing.T) {
		bad := gpuer.NewFromDriver(failingDriver{GPUDriver: g.Driver, failAlloc: true}, g.Engine, nil)
		ext := extractorMock(t, formats.ModelConfig{}, newPLETables().tensors())
		ple, err := NewPerLayerEmbedder(bad, ext, pleTestLayers, pleTestHidden, pleTestDim, 1e-6)
		require.Error(t, err)
		assert.ErrorContains(t, err, "per_layer_token_embd.weight")
		assert.Nil(t, ple)
	})
	t.Run("a failing upload of the token table is an error", func(t *testing.T) {
		bad := gpuer.NewFromDriver(failingUploadDriver{g.Driver}, g.Engine, nil)
		ext := extractorMock(t, formats.ModelConfig{}, newPLETables().tensors())
		ple, err := NewPerLayerEmbedder(bad, ext, pleTestLayers, pleTestHidden, pleTestDim, 1e-6)
		require.Error(t, err)
		assert.Nil(t, ple)
	})
	t.Run("a driver that cannot create a stream is an error", func(t *testing.T) {
		bad := gpuer.NewFromDriver(streamFailDriver{g.Driver}, g.Engine, nil)
		ext := extractorMock(t, formats.ModelConfig{}, newPLETables().tensors())
		ple, err := NewPerLayerEmbedder(bad, ext, pleTestLayers, pleTestHidden, pleTestDim, 1e-6)
		require.Error(t, err)
		assert.ErrorContains(t, err, "stream")
		assert.Nil(t, ple)
	})
}

func TestPerLayerEmbedder_Close(t *testing.T) {
	g, _ := newCPUCtx(t)
	t.Run("nil and driverless embedders close cleanly", func(t *testing.T) {
		var nilPLE *PerLayerEmbedder
		assert.NoError(t, nilPLE.Close())
		assert.NoError(t, (&PerLayerEmbedder{}).Close())
	})
	t.Run("releases every buffer and forgets them", func(t *testing.T) {
		ple := newTestPLE(t, g, newPLETables().tensors())
		require.NoError(t, ple.Close())
		assert.Nil(t, ple.dPerLayerTokenEmbd)
		assert.Nil(t, ple.dPerLayerModelProj)
		assert.Nil(t, ple.dPerLayerProjNorm)
		assert.NoError(t, ple.Close(), "closing twice is fine")
	})
	t.Run("frees through the driver exactly once per buffer", func(t *testing.T) {
		cd := &countingDriver{GPUDriver: g.Driver}
		cg := gpuer.NewFromDriver(cd, g.Engine, nil)
		ext := extractorMock(t, formats.ModelConfig{}, newPLETables().tensors())
		ple, err := NewPerLayerEmbedder(cg, ext, pleTestLayers, pleTestHidden, pleTestDim, 1e-6)
		require.NoError(t, err)
		before := cd.frees
		require.NoError(t, ple.Close())
		assert.Equal(t, 3, cd.frees-before, "the three tables")
	})
	t.Run("the first failing free of a table is returned", func(t *testing.T) {
		ple := newTestPLE(t, g, newPLETables().tensors())
		ple.gpuer = gpuer.NewFromDriver(failingDriver{GPUDriver: g.Driver, failFree: true}, g.Engine, nil)
		err := ple.Close()
		require.Error(t, err)
		assert.ErrorContains(t, err, "free failed")
	})
}

func TestPerLayerEmbedder_NumLayers(t *testing.T) {
	g, _ := newCPUCtx(t)
	assert.Equal(t, 0, (*PerLayerEmbedder)(nil).NumLayers())
	assert.Equal(t, pleTestLayers, newTestPLE(t, g, newPLETables().tensors()).NumLayers())
}

func TestPerLayerEmbedder_PLEDim(t *testing.T) {
	g, _ := newCPUCtx(t)
	assert.Equal(t, 0, (*PerLayerEmbedder)(nil).PLEDim())
	assert.Equal(t, pleTestDim, newTestPLE(t, g, newPLETables().tensors()).PLEDim())
}

func TestPerLayerEmbedder_PerLayerTokenEmbd(t *testing.T) {
	g, _ := newCPUCtx(t)
	assert.Nil(t, (*PerLayerEmbedder)(nil).PerLayerTokenEmbd())
	ple := newTestPLE(t, g, newPLETables().tensors())
	require.NotNil(t, ple.PerLayerTokenEmbd())
	assert.Equal(t, int64(pleTestVocab*pleTestLayers*pleTestDim*4), ple.PerLayerTokenEmbd().Size())
}

func TestPerLayerEmbedder_PerLayerModelProj(t *testing.T) {
	g, _ := newCPUCtx(t)
	assert.Nil(t, (*PerLayerEmbedder)(nil).PerLayerModelProj())
	ple := newTestPLE(t, g, newPLETables().tensors())
	require.NotNil(t, ple.PerLayerModelProj())
	assert.Equal(t, int64(pleTestLayers*pleTestDim*pleTestHidden*4), ple.PerLayerModelProj().Size())
}

func TestPerLayerEmbedder_PerLayerProjNorm(t *testing.T) {
	g, _ := newCPUCtx(t)
	assert.Nil(t, (*PerLayerEmbedder)(nil).PerLayerProjNorm())
	ple := newTestPLE(t, g, newPLETables().tensors())
	require.NotNil(t, ple.PerLayerProjNorm())
	assert.Equal(t, int64(pleTestDim*4), ple.PerLayerProjNorm().Size())
}

func TestPerLayerEmbedder_TokenEmbdQuantType(t *testing.T) {
	g, _ := newCPUCtx(t)
	assert.Equal(t, backend.QUANT_FP_32, (*PerLayerEmbedder)(nil).TokenEmbdQuantType(), "nil defaults to float32")
	data := make([]byte, core.FormatBytes(backend.QUANT_Q_4_K, pleTestVocab*pleTestLayers*pleTestDim, pleTestLayers*pleTestDim))
	tensors := map[string]formats.TensorInfo{"per_layer_token_embd.weight": {Type: 12, Dims: pleTokenDims, Data: data}}
	assert.Equal(t, backend.QUANT_Q_4_K, newTestPLE(t, g, tensors).TokenEmbdQuantType())
}
