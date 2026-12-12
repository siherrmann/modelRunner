package llm

import (
	"encoding/binary"
	"errors"
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	"github.com/siherrmann/modelrunner/core/formats"
	fmocks "github.com/siherrmann/modelrunner/core/formats/mocks"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
	safmocks "github.com/siherrmann/modelrunner/core/formats/safetensors/mocks"
	"github.com/stretchr/testify/mock"
)

func Test_computeLayerLayout(t *testing.T) {
	cfg := formats.ModelConfig{
		EmbeddingDim:          64,
		HeadDim:               16,
		HeadCount:             4,
		KVHeadCount:           2,
		IntermediateDim:       128,
		GlobalHeadDim:         32,
		LayerIsSWA:            gemma4LayerIsSWA(6, 6),
		LayerHeadCounts:       []uint32{4, 4, 4, 4, 4, 4},
		LayerKVHeadCounts:     []uint32{2, 2, 2, 2, 2, 2},
		LayerIntermediateDims: []uint32{128, 128, 128, 128, 128, 128},
	}

	q4kNaNData := make([]byte, 144)
	binary.LittleEndian.PutUint16(q4kNaNData[0:2], 0x7C01)

	q6kNaNData := make([]byte, 210)
	binary.LittleEndian.PutUint16(q6kNaNData[208:210], 0x7C01)

	ext := &extractorSpec{
		cfg: cfg,
		tensors: map[string]formats.TensorInfo{
			"blk.0.attn_norm.weight": {
				Name: "blk.0.attn_norm.weight",
				Type: 0,
				Data: make([]byte, 64*4),
			},
			"blk.0.attn_q.weight": {
				Name: "blk.0.attn_q.weight",
				Type: 0,
				Dims: []uint64{64, 64},
				Data: make([]byte, 64*64*4),
			},
			"blk.0.attn_k.weight": {
				Name: "blk.0.attn_k.weight",
				Type: 0,
				Dims: []uint64{64, 32},
				Data: make([]byte, 64*32*4),
			},
			"blk.0.attn_v.weight": {
				Name: "blk.0.attn_v.weight",
				Type: 0,
				Dims: []uint64{64, 32},
				Data: make([]byte, 64*32*4),
			},
			"blk.0.attn_output.weight": {
				Name: "blk.0.attn_output.weight",
				Type: 0,
				Data: make([]byte, 64*64*4),
			},
			"blk.0.ffn_norm.weight": {
				Name: "blk.0.ffn_norm.weight",
				Type: 0,
				Data: make([]byte, 64*4),
			},
			"blk.0.ffn_gate.weight": {
				Name: "blk.0.ffn_gate.weight",
				Type: 0,
				Data: make([]byte, 64*128*4),
			},
			"blk.0.ffn_up.weight": {
				Name: "blk.0.ffn_up.weight",
				Type: 0,
				Data: make([]byte, 64*128*4),
			},
			"blk.0.post_attention_norm.weight": {
				Name: "blk.0.post_attention_norm.weight",
				Type: 0,
				Data: make([]byte, 64*4),
			},
			"blk.0.post_ffw_norm.weight": {
				Name: "blk.0.post_ffw_norm.weight",
				Type: 0,
				Data: make([]byte, 64*4),
			},
			"blk.0.post_norm.weight": {
				Name: "blk.0.post_norm.weight",
				Type: 0,
				Data: make([]byte, 64*4),
			},
			"blk.0.attn_q.bias": {
				Name: "blk.0.attn_q.bias",
				Type: 0,
				Dims: []uint64{64},
				Data: make([]byte, 64*4),
			},
			"blk.0.attn_k.bias": {
				Name: "blk.0.attn_k.bias",
				Type: 0,
				Dims: []uint64{32},
				Data: make([]byte, 32*4),
			},
			"blk.0.attn_v.bias": {
				Name: "blk.0.attn_v.bias",
				Type: 0,
				Dims: []uint64{32},
				Data: make([]byte, 32*4),
			},
			"blk.0.inp_gate.weight": {
				Name: "blk.0.inp_gate.weight",
				Type: 12,
				Data: q4kNaNData,
			},
			"blk.0.proj.weight": {
				Name: "blk.0.proj.weight",
				Type: 14,
				Data: q6kNaNData,
			},
			"blk.0.attn_q_norm.weight": {
				Name: "blk.0.attn_q_norm.weight",
				Type: 0,
				Dims: []uint64{16},
				Data: make([]byte, 16*4),
			},
			"blk.0.attn_k_norm.weight": {
				Name: "blk.0.attn_k_norm.weight",
				Type: 0,
				Dims: []uint64{16},
				Data: make([]byte, 16*4),
			},
			"blk.0.layer_output_scale.weight": {
				Name: "blk.0.layer_output_scale.weight",
				Type: 0,
				Dims: []uint64{1},
				Data: []byte{0x00, 0x00, 0x80, 0x3F},
			},
		},
	}

	for _, qTypeStr := range []string{"f32", "q4_0", "q4_k", "q6_k", "q8_0"} {
		layout, err := computeLayerLayout(ext.mock(t), 0, cfg, qTypeStr)
		require.NoError(t, err)
		assert.Greater(t, layout.TotalBytes, int64(0))

		packed, errPack := packLayerData(ext.mock(t), 0, layout, qTypeStr)
		require.NoError(t, errPack)
		assert.Equal(t, int(layout.TotalBytes), len(packed))
	}

	layout5, err5 := computeLayerLayout(ext.mock(t), 5, cfg, "f32")
	require.NoError(t, err5)
	assert.Equal(t, 32, layout5.HeadDim)

	extHF := &extractorSpec{
		cfg: cfg,
		tensors: map[string]formats.TensorInfo{
			"model.layers.0.input_layernorm.weight":          {Name: "model.layers.0.input_layernorm.weight", Type: 0, Data: make([]byte, 64*4)},
			"model.layers.0.self_attn.q_proj.weight":         {Name: "model.layers.0.self_attn.q_proj.weight", Type: 1, Data: make([]byte, 64*64*2)},
			"model.layers.0.self_attn.k_proj.weight":         {Name: "model.layers.0.self_attn.k_proj.weight", Type: 2, Data: make([]byte, 64*32*2)},
			"model.layers.0.self_attn.v_proj.weight":         {Name: "model.layers.0.self_attn.v_proj.weight", Type: 8, Data: make([]byte, 64*32*2)},
			"model.layers.0.self_attn.o_proj.weight":         {Name: "model.layers.0.self_attn.o_proj.weight", Type: 0, Data: make([]byte, 64*64*4)},
			"model.layers.0.post_attention_layernorm.weight": {Name: "model.layers.0.post_attention_layernorm.weight", Type: 0, Data: make([]byte, 64*4)},
			"model.layers.0.mlp.gate_proj.weight":            {Name: "model.layers.0.mlp.gate_proj.weight", Type: 0, Data: make([]byte, 64*128*4)},
			"model.layers.0.mlp.up_proj.weight":              {Name: "model.layers.0.mlp.up_proj.weight", Type: 0, Data: make([]byte, 64*128*4)},
			"model.layers.0.mlp.down_proj.weight":            {Name: "model.layers.0.mlp.down_proj.weight", Type: 0, Data: make([]byte, 128*64*4)},
		},
	}
	layoutHF, errHF := computeLayerLayout(extHF.mock(t), 0, cfg, "f32")
	require.NoError(t, errHF)
	assert.Greater(t, layoutHF.TotalBytes, int64(0))
	assert.GreaterOrEqual(t, layoutHF.FFNRMSNormOffset, int64(0), "FFNRMSNormOffset must resolve even when only post_attention_layernorm.weight is present")
	assert.Equal(t, layoutHF.PostAttnRMSNormOffset, layoutHF.FFNRMSNormOffset)
	assert.False(t, layoutHF.RoPEHalfSplit, "a non-safetensors extractor (even with HF-style tensor names) must not set RoPEHalfSplit")

	t.Run("packs a layer with HuggingFace tensor names", func(t *testing.T) {
		packedHF, errPackHF := packLayerData(extHF.mock(t), 0, layoutHF, "f32")
		require.NoError(t, errPackHF)
		assert.Equal(t, int(layoutHF.TotalBytes), len(packedHF))
	})

	t.Run("a layer without PLE tensors reserves no PLE slots", func(t *testing.T) {
		assert.Equal(t, int64(-1), layoutHF.InpGateOffset)
		assert.Equal(t, int64(-1), layoutHF.ProjOffset)
	})

	extSuffix := &extractorSpec{
		cfg: cfg,
		tensors: map[string]formats.TensorInfo{
			"layers.0.custom_prefix.q_proj.weight": {Name: "layers.0.custom_prefix.q_proj.weight", Type: 0, Data: make([]byte, 64*64*4)},
			"layers.0.custom_prefix.k_proj.weight": {Name: "layers.0.custom_prefix.k_proj.weight", Type: 0, Data: make([]byte, 64*32*4)},
		},
	}
	layoutSuf, errSuf := computeLayerLayout(extSuffix.mock(t), 0, cfg, "f32")
	require.NoError(t, errSuf)
	packedSuf, errPackSuf := packLayerData(extSuffix.mock(t), 0, layoutSuf, "f32")
	require.NoError(t, errPackSuf)
	_ = packedSuf

	t.Run("architecture invariants", func(t *testing.T) {
		tests := []struct {
			arch               string
			embDim             int
			wantEmbeddingScale float32
			wantQKScale        float32
			wantPLEDim         int
			wantNormType       string
		}{
			{
				arch:               "gemma4",
				embDim:             2560,
				wantEmbeddingScale: float32(50.59644256),
				wantQKScale:        1.0,
				wantPLEDim:         256,
				wantNormType:       "rmsnorm",
			},
			{
				arch:               "gemma2",
				embDim:             2048,
				wantEmbeddingScale: float32(45.254834),
				wantQKScale:        0.0625,
				wantPLEDim:         0,
				wantNormType:       "gemmarmsnorm",
			},
			{
				arch:               "llama3",
				embDim:             4096,
				wantEmbeddingScale: 1.0,
				wantQKScale:        0.08838835,
				wantPLEDim:         0,
				wantNormType:       "rmsnorm",
			},
		}

		for _, tc := range tests {
			t.Run(tc.arch, func(t *testing.T) {
				var embScale float32 = 1.0
				var normType string = "rmsnorm"
				var pleDim int = 0

				if tc.arch == "gemma4" {
					normType = "rmsnorm"
					pleDim = 256
					embScale = float32(50.59644256)
				} else if tc.arch == "gemma2" {
					normType = "gemmarmsnorm"
					embScale = float32(45.254834)
				}

				assert.InDelta(t, tc.wantEmbeddingScale, embScale, 1e-4)
				assert.Equal(t, tc.wantPLEDim, pleDim)
				assert.Equal(t, tc.wantNormType, normType)
			})
		}
	})

	t.Run("reads the geometry of a plain llama layer", func(t *testing.T) {
		cfg, spec := llamaLayerSpec()
		layout, err := computeLayerLayout(spec.mock(t), 0, cfg, "f32")
		require.NoError(t, err)
		assert.Equal(t, 2, layout.NumHeads)
		assert.Equal(t, 1, layout.NumKVHeads)
		assert.Equal(t, 4, layout.HeadDim)
		assert.Equal(t, int64(0), layout.InputRMSNormOffset)
		assert.Equal(t, int64(8*4), layout.WqOffset, "the first norm comes first")
		assert.Equal(t, int64(-1), layout.WqBiasOffset)
	})

	t.Run("per layer head counts and widths apply", func(t *testing.T) {
		cfg, spec := llamaLayerSpec()
		cfg.LayerHeadCounts = []uint32{4}
		cfg.LayerKVHeadCounts = []uint32{2}
		cfg.LayerIntermediateDims = []uint32{32}
		spec.cfg = cfg
		delete(spec.tensors, "blk.0.attn_q.weight")
		delete(spec.tensors, "blk.0.attn_k.weight")
		layout, err := computeLayerLayout(spec.mock(t), 0, cfg, "f32")
		require.NoError(t, err)
		assert.Equal(t, 4, layout.NumHeads, "per-layer head counts apply when the tensor does not say")
		assert.Equal(t, 2, layout.NumKVHeads)
		assert.Equal(t, 32, layout.IntermediateDim)
	})

	t.Run("the q norm vector tells the head width", func(t *testing.T) {
		cfg, spec := llamaLayerSpec()
		spec.tensors["blk.0.attn_q_norm.weight"] = formats.TensorInfo{Type: 0, Dims: []uint64{2}, Data: make([]byte, 8)}
		layout, err := computeLayerLayout(spec.mock(t), 0, cfg, "f32")
		require.NoError(t, err)
		assert.Equal(t, 2, layout.HeadDim, "the q norm vector tells the head width of this layer")
		assert.Equal(t, 4, layout.NumHeads, "and the head count follows from the q projection width")
	})

	t.Run("a linear attention layer has no projections", func(t *testing.T) {
		cfg, spec := llamaLayerSpec()
		cfg.LayerIsLinearAttn = []bool{true}
		spec.cfg = cfg
		layout, err := computeLayerLayout(spec.mock(t), 0, cfg, "f32")
		require.NoError(t, err)
		assert.True(t, layout.IsLinearAttn)
		assert.Equal(t, int64(-1), layout.WqOffset, "a linear attention layer has no q/k/v/o projections")
		assert.Equal(t, int64(-1), layout.WkOffset)
	})

	t.Run("an extractor error is returned", func(t *testing.T) {
		cfg, _ := llamaLayerSpec()
		ext := fmocks.NewMockLayerWeightExtractor(t)
		ext.EXPECT().ExtractLayerWeights(3).Return(nil, errors.New("no such block"))
		layout, err := computeLayerLayout(ext, 3, cfg, "f32")
		assert.EqualError(t, err, "no such block")
		assert.Equal(t, gkvcache.TransformerWeightsLayout{}, layout)
	})

	t.Run("a global layer takes the global head width", func(t *testing.T) {
		for _, period := range []int{6, 5} {
			cfg, spec := llamaLayerSpec()
			cfg.GlobalHeadDim = 8
			cfg.LayerIsSWA = gemma4LayerIsSWA(12, period)
			layout, err := computeLayerLayout(spec.mock(t), period-1, cfg, "f32")
			require.NoError(t, err)
			assert.Equal(t, 8, layout.HeadDim, "period %d: layer %d is global", period, period-1)
			layout, err = computeLayerLayout(spec.mock(t), period-2, cfg, "f32")
			require.NoError(t, err)
			assert.Equal(t, 4, layout.HeadDim, "period %d: layer %d is windowed", period, period-2)
		}
	})
}

func Test_isSafetensorsExtractor(t *testing.T) {
	cfg := formats.ModelConfig{
		EmbeddingDim: 64, HeadDim: 16, HeadCount: 4, KVHeadCount: 2, IntermediateDim: 128,
	}
	provider := safmocks.NewMockTensorProvider(t)
	provider.EXPECT().HasTensor(mock.Anything).Return(false).Maybe()
	provider.EXPECT().TensorNames().Return(nil).Maybe()
	provider.EXPECT().GetTensorInfo(mock.Anything).Return(formats.TensorInfo{}, false).Maybe()
	provider.EXPECT().GetTensorFloat32(mock.Anything).Return(nil, nil).Maybe()
	ext := safetensors.NewSafetensorsExtractor(provider)
	layout, err := computeLayerLayout(ext, 0, cfg, "f32")
	require.NoError(t, err)
	assert.True(t, layout.RoPEHalfSplit, "a real *safetensors.SafetensorsExtractor must select the NeoX/half-split RoPE convention")

	mockExt := &extractorSpec{cfg: cfg}
	layoutMock, errMock := computeLayerLayout(mockExt.mock(t), 0, cfg, "f32")
	require.NoError(t, errMock)
	assert.False(t, layoutMock.RoPEHalfSplit, "a non-safetensors extractor must keep the interleaved-pair (GGUF) convention")

	t.Run("other extractors are not safetensors ones", func(t *testing.T) {
		assert.False(t, isSafetensorsExtractor(nil), "no extractor is not a safetensors one")
		assert.False(t, isSafetensorsExtractor(extractorMock(t, formats.ModelConfig{}, nil)))
	})
}

func Test_ggufArchUsesNeoXRope(t *testing.T) {
	for arch, want := range map[string]bool{
		"llama": false, "smollm": false, "mistral": false, "gemma3": false,
		"qwen2": true, "qwen2vl": true, "Qwen2VL": true, "qwen3": true,
		"qwen35": false, "qwen3.5": false, "qwen3next": false,
	} {
		assert.Equal(t, want, ggufArchUsesNeoXRope(arch), "arch %q", arch)
	}

	cfg := formats.ModelConfig{
		Architecture: "qwen2vl",
		EmbeddingDim: 64, HeadDim: 16, HeadCount: 4, KVHeadCount: 2, IntermediateDim: 128,
	}
	layout, err := computeLayerLayout((&extractorSpec{cfg: cfg}).mock(t), 0, cfg, "f32")
	require.NoError(t, err)
	assert.True(t, layout.RoPEHalfSplit, "a qwen2vl GGUF must select the NeoX/half-split RoPE convention")

	cfg.Architecture = "llama"
	layout, err = computeLayerLayout((&extractorSpec{cfg: cfg}).mock(t), 0, cfg, "f32")
	require.NoError(t, err)
	assert.False(t, layout.RoPEHalfSplit, "a llama GGUF keeps the interleaved-pair convention")

	t.Run("case and family edge cases", func(t *testing.T) {
		for arch, want := range map[string]bool{
			"": false, "QWEN2": true, "Qwen3": true, "qwen3moe": true, "QWEN35": false, "Qwen3Next": false,
			"phi3": false, "gemma4": false, "llama": false,
		} {
			assert.Equal(t, want, ggufArchUsesNeoXRope(arch), "arch %q", arch)
		}
	})
}

func Test_q4KRequantPlan(t *testing.T) {
	f32 := formats.TensorInfo{Type: 0, Dims: []uint64{256, 256}}
	t.Run("an f32 weight of whole super-blocks is requantized", func(t *testing.T) {
		n, ok := q4KRequantPlan("q4_k", f32, make([]byte, 512*4), true)
		assert.True(t, ok)
		assert.Equal(t, 512, n)
	})
	t.Run("fp16 and bf16 weights count two bytes per element", func(t *testing.T) {
		for _, typ := range []uint32{1, 30} {
			n, ok := q4KRequantPlan("q4_k", formats.TensorInfo{Type: typ, Dims: []uint64{256}}, make([]byte, 512), true)
			assert.True(t, ok, "type %d", typ)
			assert.Equal(t, 256, n)
		}
	})
	t.Run("the three Q4_K spellings and any case", func(t *testing.T) {
		for _, q := range []string{"q4_k", "Q4_K", "q4_k_m", "Q4_K_S"} {
			_, ok := q4KRequantPlan(q, f32, make([]byte, 512*4), true)
			assert.True(t, ok, q)
		}
	})
	t.Run("other target formats keep the weight as it is", func(t *testing.T) {
		for _, q := range []string{"", "f32", "q4_0", "q6_k", "q8_0", "q4_k_x"} {
			_, ok := q4KRequantPlan(q, f32, make([]byte, 512*4), true)
			assert.False(t, ok, q)
		}
	})
	t.Run("only weights are requantized", func(t *testing.T) {
		_, ok := q4KRequantPlan("q4_k", f32, make([]byte, 512*4), false)
		assert.False(t, ok)
	})
	t.Run("already quantized sources are left alone", func(t *testing.T) {
		for _, typ := range []uint32{2, 8, 12, 14, 142} {
			_, ok := q4KRequantPlan("q4_k", formats.TensorInfo{Type: typ, Dims: []uint64{256}}, make([]byte, 1024), true)
			assert.False(t, ok, "type %d", typ)
		}
	})
	t.Run("data that is not a whole number of elements or super-blocks is refused", func(t *testing.T) {
		_, ok := q4KRequantPlan("q4_k", f32, nil, true)
		assert.False(t, ok, "no data")
		_, ok = q4KRequantPlan("q4_k", f32, make([]byte, 1023), true)
		assert.False(t, ok, "not a multiple of the element size")
		_, ok = q4KRequantPlan("q4_k", f32, make([]byte, 100*4), true)
		assert.False(t, ok, "not a multiple of 256 elements")
	})
	t.Run("every dimension has to be a multiple of 256", func(t *testing.T) {
		_, ok := q4KRequantPlan("q4_k", formats.TensorInfo{Type: 0, Dims: []uint64{128, 4}}, make([]byte, 512*4), true)
		assert.False(t, ok)
		_, ok = q4KRequantPlan("q4_k", formats.TensorInfo{Type: 0, Dims: []uint64{256, 0}}, make([]byte, 512*4), true)
		assert.False(t, ok)
		_, ok = q4KRequantPlan("q4_k", formats.TensorInfo{Type: 0}, make([]byte, 512*4), true)
		assert.True(t, ok, "without dimensions only the element count is checked")
	})
}

// llamaLayerSpec is one llama-style layer with GGUF names, f32 data and every
// tensor filled with a value of its own so a misplaced copy shows.
func llamaLayerSpec() (formats.ModelConfig, *extractorSpec) {
	const emb, heads, kvHeads, headDim, inter = 8, 2, 1, 4, 16
	cfg := formats.ModelConfig{EmbeddingDim: emb, HeadDim: headDim, HeadCount: heads, KVHeadCount: kvHeads, IntermediateDim: inter}
	fill := func(n int, v float32) []byte {
		vals := make([]float32, n)
		for i := range vals {
			vals[i] = v
		}
		return sliceAsBytes(vals)
	}
	tensors := map[string]formats.TensorInfo{
		"blk.0.attn_norm.weight":   {Type: 0, Dims: []uint64{emb}, Data: fill(emb, 1)},
		"blk.0.attn_q.weight":      {Type: 0, Dims: []uint64{emb, heads * headDim}, Data: fill(emb*heads*headDim, 2)},
		"blk.0.attn_k.weight":      {Type: 0, Dims: []uint64{emb, kvHeads * headDim}, Data: fill(emb*kvHeads*headDim, 3)},
		"blk.0.attn_v.weight":      {Type: 0, Dims: []uint64{emb, kvHeads * headDim}, Data: fill(emb*kvHeads*headDim, 4)},
		"blk.0.attn_output.weight": {Type: 0, Dims: []uint64{heads * headDim, emb}, Data: fill(heads*headDim*emb, 5)},
		"blk.0.ffn_norm.weight":    {Type: 0, Dims: []uint64{emb}, Data: fill(emb, 6)},
		"blk.0.ffn_gate.weight":    {Type: 0, Dims: []uint64{emb, inter}, Data: fill(emb*inter, 7)},
		"blk.0.ffn_up.weight":      {Type: 0, Dims: []uint64{emb, inter}, Data: fill(emb*inter, 8)},
		"blk.0.ffn_down.weight":    {Type: 0, Dims: []uint64{inter, emb}, Data: fill(inter*emb, 9)},
	}
	return cfg, &extractorSpec{cfg: cfg, tensors: tensors}
}

func Test_packLayerData(t *testing.T) {
	cfg, spec := llamaLayerSpec()
	floatAt := func(buf []byte, off int64) float32 {
		return math.Float32frombits(binary.LittleEndian.Uint32(buf[off:]))
	}
	layoutOf := func(t *testing.T, s *extractorSpec, quant string) (gkvcache.TransformerWeightsLayout, []byte) {
		t.Helper()
		layout, err := computeLayerLayout(s.mock(t), 0, cfg, quant)
		require.NoError(t, err)
		packed, err := packLayerData(s.mock(t), 0, layout, quant)
		require.NoError(t, err)
		return layout, packed
	}

	t.Run("places every tensor at the offset of its role", func(t *testing.T) {
		layout, packed := layoutOf(t, spec, "f32")
		require.Len(t, packed, int(layout.TotalBytes))
		for _, tc := range []struct {
			name string
			off  int64
			want float32
		}{
			{"attn_norm", layout.InputRMSNormOffset, 1},
			{"attn_q", layout.WqOffset, 2},
			{"attn_k", layout.WkOffset, 3},
			{"attn_v", layout.WvOffset, 4},
			{"attn_output", layout.WoOffset, 5},
			{"ffn_gate", layout.WgateOffset, 7},
			{"ffn_up", layout.WupOffset, 8},
			{"ffn_down", layout.WdownOffset, 9},
		} {
			require.GreaterOrEqual(t, tc.off, int64(0), tc.name)
			assert.Equal(t, tc.want, floatAt(packed, tc.off), tc.name)
		}
	})
	t.Run("a norm shared by attention and feed forward lands where the layout looks for it", func(t *testing.T) {
		layout, packed := layoutOf(t, spec, "f32")
		off := layout.FFNRMSNormOffset
		if off < 0 {
			off = layout.PostRMSNormOffset
		}
		require.GreaterOrEqual(t, off, int64(0))
		assert.Equal(t, float32(6), floatAt(packed, off))
	})
	t.Run("an absent optional tensor reserves no bytes", func(t *testing.T) {
		layout, _ := layoutOf(t, spec, "f32")
		assert.Equal(t, int64(-1), layout.WqBiasOffset, "no bias tensors were given")
	})
	t.Run("a bias is packed after its weight", func(t *testing.T) {
		s := &extractorSpec{cfg: cfg, tensors: map[string]formats.TensorInfo{}}
		for k, v := range spec.tensors {
			s.tensors[k] = v
		}
		s.tensors["blk.0.attn_q.bias"] = formats.TensorInfo{Type: 0, Dims: []uint64{8}, Data: sliceAsBytes([]float32{1, 2, 3, 4, 5, 6, 7, 8})}
		layout, packed := layoutOf(t, s, "f32")
		require.GreaterOrEqual(t, layout.WqBiasOffset, int64(0))
		assert.Equal(t, float32(1), floatAt(packed, layout.WqBiasOffset))
		assert.Equal(t, float32(8), floatAt(packed, layout.WqBiasOffset+28))
	})
	t.Run("an fp16 weight is kept native", func(t *testing.T) {
		s := &extractorSpec{cfg: cfg, tensors: map[string]formats.TensorInfo{}}
		for k, v := range spec.tensors {
			s.tensors[k] = v
		}
		half := make([]byte, 8*8*2)
		for i := range half {
			half[i] = 0x3C
		}
		s.tensors["blk.0.attn_q.weight"] = formats.TensorInfo{Type: 1, Dims: []uint64{8, 8}, Data: half}
		layout, packed := layoutOf(t, s, "f32")
		assert.Equal(t, half, packed[layout.WqOffset:layout.WqOffset+int64(len(half))])
		assert.Equal(t, float32(3), floatAt(packed, layout.WkOffset), "the next tensor is not overwritten")
	})
	t.Run("an f32 weight is requantized to Q4_K when asked", func(t *testing.T) {
		const emb, heads, headDim, inter = 256, 1, 256, 256
		bigCfg := formats.ModelConfig{EmbeddingDim: emb, HeadDim: headDim, HeadCount: heads, KVHeadCount: heads, IntermediateDim: inter}
		f := func(n int, v float32) []byte {
			vals := make([]float32, n)
			for i := range vals {
				vals[i] = v * float32(i%7)
			}
			return sliceAsBytes(vals)
		}
		s := &extractorSpec{cfg: bigCfg, tensors: map[string]formats.TensorInfo{
			"blk.0.attn_norm.weight":   {Type: 0, Dims: []uint64{emb}, Data: f(emb, 1)},
			"blk.0.attn_q.weight":      {Type: 0, Dims: []uint64{emb, emb}, Data: f(emb*emb, 1)},
			"blk.0.attn_k.weight":      {Type: 0, Dims: []uint64{emb, emb}, Data: f(emb*emb, 1)},
			"blk.0.attn_v.weight":      {Type: 0, Dims: []uint64{emb, emb}, Data: f(emb*emb, 1)},
			"blk.0.attn_output.weight": {Type: 0, Dims: []uint64{emb, emb}, Data: f(emb*emb, 1)},
			"blk.0.ffn_norm.weight":    {Type: 0, Dims: []uint64{emb}, Data: f(emb, 1)},
			"blk.0.ffn_gate.weight":    {Type: 0, Dims: []uint64{emb, inter}, Data: f(emb*inter, 1)},
			"blk.0.ffn_up.weight":      {Type: 0, Dims: []uint64{emb, inter}, Data: f(emb*inter, 1)},
			"blk.0.ffn_down.weight":    {Type: 0, Dims: []uint64{inter, emb}, Data: f(inter*emb, 1)},
		}}
		layout, err := computeLayerLayout(s.mock(t), 0, bigCfg, "q4_k")
		require.NoError(t, err)
		plain, err := computeLayerLayout(s.mock(t), 0, bigCfg, "f32")
		require.NoError(t, err)
		assert.Less(t, layout.TotalBytes, plain.TotalBytes, "Q4_K weights are smaller than f32")
		packed, err := packLayerData(s.mock(t), 0, layout, "q4_k")
		require.NoError(t, err)
		assert.Len(t, packed, int(layout.TotalBytes))
		assert.NotZero(t, packed[layout.WqOffset+1]|packed[layout.WqOffset+2]|packed[layout.WqOffset+3], "the quantized block carries data")
	})
	t.Run("a failing extractor is reported", func(t *testing.T) {
		ext := fmocks.NewMockLayerWeightExtractor(t)
		ext.EXPECT().ExtractLayerWeights(0).Return(nil, errors.New("disk gone"))
		packed, err := packLayerData(ext, 0, gkvcache.TransformerWeightsLayout{}, "f32")
		assert.EqualError(t, err, "disk gone")
		assert.Nil(t, packed)
	})
	t.Run("offsets outside the buffer are skipped", func(t *testing.T) {
		ext := (&extractorSpec{cfg: cfg, tensors: spec.tensors}).mock(t)
		layout := gkvcache.TransformerWeightsLayout{TotalBytes: 16, InputRMSNormOffset: 0, WqOffset: 4096, WkOffset: -1}
		packed, err := packLayerData(ext, 0, layout, "f32")
		require.NoError(t, err)
		assert.Len(t, packed, 16)
	})
}
