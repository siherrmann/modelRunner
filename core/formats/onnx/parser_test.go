package onnx

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
)

func TestParseFile(t *testing.T) {
	t.Run("valid model round trip", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "model.onnx")
		data, err := proto.Marshal(syntheticLlamaModel())
		require.NoError(t, err)
		require.NoError(t, os.WriteFile(path, data, 0o644))

		parsed, err := ParseFile(path)
		require.NoError(t, err)
		assert.Equal(t, "test_graph", parsed.GetGraph().GetName())
		assert.Len(t, parsed.GetGraph().GetInitializer(), 21)
	})

	t.Run("empty file yields empty model", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "empty.onnx")
		require.NoError(t, os.WriteFile(path, nil, 0o644))

		parsed, err := ParseFile(path)
		require.NoError(t, err)
		assert.Nil(t, parsed.GetGraph())
	})

	t.Run("negative dimension", func(t *testing.T) {
		name := "w"
		data, err := proto.Marshal(&ModelProto{Graph: &GraphProto{Initializer: []*TensorProto{{Name: &name, Dims: []int64{-1, 4}}}}})
		require.NoError(t, err)
		path := filepath.Join(t.TempDir(), "model.onnx")
		require.NoError(t, os.WriteFile(path, data, 0o644))

		_, err = ParseFile(path)
		assert.ErrorContains(t, err, "too large")
	})

	t.Run("missing file", func(t *testing.T) {
		_, err := ParseFile(filepath.Join(t.TempDir(), "nonexistent.onnx"))
		assert.ErrorContains(t, err, "failed to open ONNX file")
	})

	t.Run("corrupt protobuf", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "bad.onnx")
		require.NoError(t, os.WriteFile(path, []byte{0xff, 0xff, 0xff, 0xff}, 0o644))

		_, err := ParseFile(path)
		assert.ErrorContains(t, err, "failed to unmarshal ONNX protobuf")
	})
}

func TestNewONNXExtractor(t *testing.T) {
	t.Run("indexes initializers and maps tensors", func(t *testing.T) {
		ext := NewONNXExtractor(syntheticLlamaModel())
		require.NotNil(t, ext)
		assert.Len(t, ext.tensors, 21)
		assert.Contains(t, ext.mappedTensors, "token_embd.weight")
		assert.Equal(t, uint32(2), ext.config.BlockCount)
	})

	t.Run("nil graph", func(t *testing.T) {
		ext := NewONNXExtractor(&ModelProto{})
		require.NotNil(t, ext)
		assert.Empty(t, ext.tensors)
		assert.Empty(t, ext.mappedTensors)
		assert.Equal(t, "llama", ext.config.Architecture)
	})
}

func TestONNXExtractor_GetModelConfig(t *testing.T) {
	t.Run("derived from tensors and nodes", func(t *testing.T) {
		cfg := NewONNXExtractor(syntheticLlamaModel()).GetModelConfig()
		assert.Equal(t, "llama", cfg.Architecture)
		assert.Equal(t, uint32(100), cfg.VocabularySize)
		assert.Equal(t, uint32(256), cfg.EmbeddingDim)
		assert.Equal(t, uint32(2), cfg.BlockCount)
		assert.Equal(t, float32(1e-6), cfg.RMSNormEPS)
	})

	t.Run("defaults for empty model", func(t *testing.T) {
		cfg := NewONNXExtractor(&ModelProto{}).GetModelConfig()
		assert.Equal(t, uint32(2048), cfg.ContextLength)
		assert.Equal(t, float32(1e-5), cfg.RMSNormEPS)
		assert.Equal(t, uint32(32), cfg.HeadCount)
	})
}

func TestONNXExtractor_GetMappedTensors(t *testing.T) {
	t.Run("contains mapped names", func(t *testing.T) {
		mapped := NewONNXExtractor(syntheticLlamaModel()).GetMappedTensors()
		for _, n := range []string{"token_embd.weight", "output_norm.weight", "output.weight",
			"blk.0.attn_q.weight", "blk.1.ffn_down.weight", "blk.1.attn_output.weight"} {
			assert.Contains(t, mapped, n)
		}
	})

	t.Run("empty model", func(t *testing.T) {
		assert.Empty(t, NewONNXExtractor(&ModelProto{}).GetMappedTensors())
	})
}

func TestONNXExtractor_GetTensorInfo(t *testing.T) {
	ext := NewONNXExtractor(syntheticLlamaModel())

	t.Run("existing tensor", func(t *testing.T) {
		info, ok := ext.GetTensorInfo("token_embd.weight")
		require.True(t, ok)
		assert.Equal(t, "token_embd.weight", info.Name)
		assert.Equal(t, []uint64{100, 256}, info.Dims)
		assert.Equal(t, uint64(8), info.SizeInBytes)
	})

	t.Run("unknown tensor", func(t *testing.T) {
		_, ok := ext.GetTensorInfo("does.not.exist")
		assert.False(t, ok)
	})
}

func TestONNXExtractor_ExtractLayerWeights(t *testing.T) {
	ext := NewONNXExtractor(syntheticLlamaModel())

	t.Run("layer 0 named projections", func(t *testing.T) {
		w, err := ext.ExtractLayerWeights(0)
		require.NoError(t, err)
		assert.Len(t, w, 9)
		assert.Contains(t, w, "blk.0.attn_q.weight")
		assert.Contains(t, w, "blk.0.ffn_down.weight")
		assert.NotContains(t, w, "blk.1.attn_q.weight")
	})

	t.Run("layer 1 positional MatMul", func(t *testing.T) {
		w, err := ext.ExtractLayerWeights(1)
		require.NoError(t, err)
		assert.Len(t, w, 9)
		assert.Contains(t, w, "blk.1.ffn_gate.weight")
	})

	t.Run("layer 1 does not match layer 10 prefix", func(t *testing.T) {
		m := modelOf(tensorOf("model.layers.10.input_layernorm.weight", []int64{4}, 1, []byte{1}))
		w, err := NewONNXExtractor(m).ExtractLayerWeights(1)
		require.NoError(t, err)
		assert.Empty(t, w)
	})

	t.Run("missing layer", func(t *testing.T) {
		w, err := ext.ExtractLayerWeights(99)
		require.NoError(t, err)
		assert.Empty(t, w)
	})

	t.Run("carries raw data", func(t *testing.T) {
		m := modelOf(tensorOf("model.layers.0.input_layernorm.weight", []int64{2}, 1, []byte{1, 2, 3, 4}))
		w, err := NewONNXExtractor(m).ExtractLayerWeights(0)
		require.NoError(t, err)
		assert.Equal(t, []byte{1, 2, 3, 4}, w["blk.0.input_layernorm.weight"])
	})
}

func TestONNXExtractor_GetNonLayerWeights(t *testing.T) {
	t.Run("all three present", func(t *testing.T) {
		w, err := NewONNXExtractor(syntheticLlamaModel()).GetNonLayerWeights()
		require.NoError(t, err)
		assert.Len(t, w, 3)
		assert.Contains(t, w, "token_embd.weight")
		assert.Contains(t, w, "output_norm.weight")
		assert.Contains(t, w, "output.weight")
	})

	t.Run("partial", func(t *testing.T) {
		m := modelOf(tensorOf("lm_head.weight", []int64{2, 2}, 1, []byte{9}))
		w, err := NewONNXExtractor(m).GetNonLayerWeights()
		require.NoError(t, err)
		assert.Equal(t, map[string][]byte{"output.weight": {9}}, w)
	})

	t.Run("empty model", func(t *testing.T) {
		w, err := NewONNXExtractor(&ModelProto{}).GetNonLayerWeights()
		require.NoError(t, err)
		assert.Empty(t, w)
	})
}

// newMapped runs only populateMappedTensors on the given model.
func newMapped(m *ModelProto) *ONNXExtractor {
	e := &ONNXExtractor{model: m, mappedTensors: map[string]formats.TensorInfo{}}
	e.populateMappedTensors()
	return e
}

func TestONNXExtractor_populateMappedTensors(t *testing.T) {
	t.Run("nil graph maps nothing", func(t *testing.T) {
		assert.Empty(t, newMapped(&ModelProto{}).mappedTensors)
	})

	t.Run("non layer alias rules", func(t *testing.T) {
		cases := map[string]string{
			"model.embed_tokens.weight":              "token_embd.weight",
			"bert.embeddings.word_embeddings.weight": "token_embd.weight",
			"transformer.word_embeddings.weight":     "token_embd.weight",
			"model.norm.weight":                      "output_norm.weight",
			"model.final_layernorm.weight":           "output_norm.weight",
			"gpt_neox.final_layer_norm.weight":       "output_norm.weight",
			"model.final_norm.weight":                "output_norm.weight",
			"transformer.ln_f.weight":                "output_norm.weight",
			"lm_head.weight":                         "output.weight",
		}
		for src, want := range cases {
			t.Run(src, func(t *testing.T) {
				e := newMapped(modelOf(tensorOf(src, []int64{3, 2}, 1, []byte{1, 2})))
				info, ok := e.mappedTensors[want]
				require.True(t, ok)
				assert.Equal(t, want, info.Name)
				assert.Equal(t, []uint64{3, 2}, info.Dims)
				assert.Equal(t, []byte{1, 2}, info.Data)
				assert.Equal(t, uint64(2), info.SizeInBytes)
			})
		}
	})

	t.Run("layer norm is not treated as final norm", func(t *testing.T) {
		e := newMapped(modelOf(tensorOf("model.layers.0.input_layernorm.weight", []int64{2}, 1, nil)))
		assert.NotContains(t, e.mappedTensors, "output_norm.weight")
		assert.Contains(t, e.mappedTensors, "blk.0.input_layernorm.weight")
	})

	t.Run("data type conversion", func(t *testing.T) {
		cases := map[int32]uint32{1: 0, 10: 1, 3: 24, 7: 0, 0: 0}
		for dt, want := range cases {
			e := newMapped(modelOf(tensorOf("lm_head.weight", []int64{1}, dt, nil)))
			assert.Equal(t, want, e.mappedTensors["output.weight"].Type, "dtype %d", dt)
		}
	})

	t.Run("direct layer rules", func(t *testing.T) {
		cases := map[string]string{
			"model.layers.2.self_attn.q_proj.weight": "blk.2.attn_q.weight",
			"transformer.h.2.attn.q_proj.weight":     "blk.2.attn_q.weight",
			"model.layers.2.self_attn.k_proj.weight": "blk.2.attn_k.weight",
			"transformer.h.2.attn.k_proj.weight":     "blk.2.attn_k.weight",
			"model.layers.2.self_attn.v_proj.weight": "blk.2.attn_v.weight",
			"transformer.h.2.attn.v_proj.weight":     "blk.2.attn_v.weight",
			"model.layers.2.self_attn.o_proj.weight": "blk.2.attn_output.weight",
			"transformer.h.2.attn.o_proj.weight":     "blk.2.attn_output.weight",
			"transformer.h.2.attn.c_proj.weight":     "blk.2.attn_output.weight",
			"model.layers.2.mlp.gate_proj.weight":    "blk.2.ffn_gate.weight",
			"model.layers.2.mlp.up_proj.weight":      "blk.2.ffn_up.weight",
			"model.layers.2.mlp.down_proj.weight":    "blk.2.ffn_down.weight",
		}
		for src, want := range cases {
			e := newMapped(modelOf(tensorOf(src, []int64{4, 4}, 1, []byte{7})))
			info, ok := e.mappedTensors[want]
			require.True(t, ok, src)
			assert.Equal(t, []byte{7}, info.Data, src)
		}
	})

	t.Run("direct rule without layer index is ignored", func(t *testing.T) {
		e := newMapped(modelOf(tensorOf("self_attn.q_proj.weight", []int64{4, 4}, 1, nil)))
		assert.Empty(t, e.mappedTensors)
	})

	t.Run("positional MatMul mapping", func(t *testing.T) {
		e := newMapped(syntheticLlamaModel())
		for _, n := range []string{"attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"} {
			assert.Contains(t, e.mappedTensors, "blk.1."+n+".weight")
		}
		assert.Equal(t, []uint64{128, 256}, e.mappedTensors["blk.1.attn_k.weight"].Dims)
	})

	t.Run("surplus MatMuls are dropped", func(t *testing.T) {
		m := modelOf(tensorOf("model.layers.0.input_layernorm.weight", []int64{2}, 1, nil))
		for _, n := range []string{"MatMul_0", "MatMul_1", "MatMul_2", "MatMul_3", "MatMul_4"} {
			m.Graph.Initializer = append(m.Graph.Initializer, tensorOf("model.layers.0."+n, []int64{2, 2}, 1, nil))
		}
		e := newMapped(m)
		assert.Len(t, e.mappedTensors, 5) // norm + 4 attention slots
	})

	t.Run("MatMul before any layer norm is ignored", func(t *testing.T) {
		e := newMapped(modelOf(tensorOf("model.layers.0.MatMul_0", []int64{2, 2}, 1, nil)))
		assert.Empty(t, e.mappedTensors)
	})

	t.Run("post attention norm before any layer is ignored", func(t *testing.T) {
		e := newMapped(modelOf(tensorOf("model.layers.0.post_attention_layernorm.weight", []int64{2}, 1, nil)))
		assert.Empty(t, e.mappedTensors)
	})

	t.Run("input norm without layer index is skipped", func(t *testing.T) {
		e := newMapped(modelOf(tensorOf("input_layernorm.weight", []int64{2}, 1, nil)))
		assert.NotContains(t, e.mappedTensors, "blk.0.input_layernorm.weight")
		assert.NotContains(t, e.mappedTensors, "output_norm.weight")
		assert.Empty(t, e.mappedTensors)
	})

	t.Run("new layer resets MatMul counters", func(t *testing.T) {
		m := modelOf(
			tensorOf("model.layers.0.input_layernorm.weight", []int64{2}, 1, nil),
			tensorOf("model.layers.0.MatMul_0", []int64{2, 2}, 1, nil),
			tensorOf("model.layers.1.input_layernorm.weight", []int64{2}, 1, nil),
			tensorOf("model.layers.1.MatMul_0", []int64{2, 2}, 1, nil),
		)
		e := newMapped(m)
		assert.Contains(t, e.mappedTensors, "blk.0.attn_q.weight")
		assert.Contains(t, e.mappedTensors, "blk.1.attn_q.weight")
	})
}

func TestONNXExtractor_extractConfig(t *testing.T) {
	mk := func(tensors map[string][]uint64, nodes ...*NodeProto) *ONNXExtractor {
		e := &ONNXExtractor{model: &ModelProto{Graph: &GraphProto{Node: nodes}}, mappedTensors: map[string]formats.TensorInfo{}}
		for n, d := range tensors {
			e.mappedTensors[n] = formats.TensorInfo{Name: n, Dims: d}
		}
		return e
	}

	t.Run("defaults without tensors", func(t *testing.T) {
		cfg := mk(nil).extractConfig()
		assert.Equal(t, "llama", cfg.Architecture)
		assert.Equal(t, uint32(2048), cfg.ContextLength)
		assert.Equal(t, float32(1e-5), cfg.RMSNormEPS)
		assert.Equal(t, float32(10000.0), cfg.RopeTheta)
		assert.Equal(t, uint32(0), cfg.BlockCount)
		assert.Equal(t, uint32(32), cfg.HeadCount)
		assert.Equal(t, uint32(128), cfg.HeadDim)
		assert.Equal(t, uint32(32), cfg.KVHeadCount)
		assert.Equal(t, uint32(0), cfg.IntermediateDim)
	})

	t.Run("full llama shape with GQA", func(t *testing.T) {
		cfg := NewONNXExtractor(syntheticLlamaModel()).config
		assert.Equal(t, uint32(100), cfg.VocabularySize)
		assert.Equal(t, uint32(256), cfg.EmbeddingDim)
		assert.Equal(t, uint32(2), cfg.BlockCount)
		assert.Equal(t, uint32(128), cfg.HeadDim)
		assert.Equal(t, uint32(2), cfg.HeadCount)
		assert.Equal(t, uint32(1), cfg.KVHeadCount)
		assert.Equal(t, uint32(512), cfg.IntermediateDim)
	})

	t.Run("head dim 64 when projection not multiple of 128", func(t *testing.T) {
		cfg := mk(map[string][]uint64{
			"token_embd.weight":   {10, 192},
			"blk.0.attn_q.weight": {192, 192},
		}).extractConfig()
		assert.Equal(t, uint32(64), cfg.HeadDim)
		assert.Equal(t, uint32(3), cfg.HeadCount)
		assert.Equal(t, uint32(3), cfg.KVHeadCount)
	})

	t.Run("transposed projections", func(t *testing.T) {
		cfg := mk(map[string][]uint64{
			"token_embd.weight":     {10, 256},
			"blk.0.attn_q.weight":   {256, 512},
			"blk.0.attn_k.weight":   {256, 128},
			"blk.0.ffn_gate.weight": {256, 768},
		}).extractConfig()
		assert.Equal(t, uint32(4), cfg.HeadCount)
		assert.Equal(t, uint32(1), cfg.KVHeadCount)
		assert.Equal(t, uint32(768), cfg.IntermediateDim)
	})

	t.Run("intermediate dim fallback is 8/3 of embedding", func(t *testing.T) {
		cfg := mk(map[string][]uint64{"token_embd.weight": {10, 300}}).extractConfig()
		assert.Equal(t, uint32(800), cfg.IntermediateDim)
		assert.Equal(t, uint32(32), cfg.HeadCount)
	})

	t.Run("block count from highest layer index", func(t *testing.T) {
		cfg := mk(map[string][]uint64{"blk.0.x": {1}, "blk.5.x": {1}, "blk.abc.x": {1}, "blk.": {1}}).extractConfig()
		assert.Equal(t, uint32(6), cfg.BlockCount)
	})

	t.Run("epsilon from norm nodes", func(t *testing.T) {
		eps := func(op string, v float32) *NodeProto {
			return &NodeProto{
				OpType:    proto.String(op),
				Attribute: []*AttributeProto{{Name: proto.String("axis"), I: proto.Int64(1)}, {Name: proto.String("epsilon"), F: proto.Float32(v)}},
			}
		}
		assert.Equal(t, float32(1e-6), mk(nil, eps("RMSNorm", 1e-6)).extractConfig().RMSNormEPS)
		assert.Equal(t, float32(1e-3), mk(nil, eps("LayerNormalization", 1e-3)).extractConfig().RMSNormEPS)
		assert.Equal(t, float32(1e-5), mk(nil, eps("Softmax", 0.5)).extractConfig().RMSNormEPS)
	})

	t.Run("nil graph keeps default epsilon", func(t *testing.T) {
		e := &ONNXExtractor{model: &ModelProto{}, mappedTensors: map[string]formats.TensorInfo{}}
		assert.Equal(t, float32(1e-5), e.extractConfig().RMSNormEPS)
	})
}

func Test_parseONNXLayerIndex(t *testing.T) {
	cases := []struct {
		name string
		in   string
		idx  int
		ok   bool
	}{
		{"layers keyword", "model.layers.3.self_attn.q_proj.weight", 3, true},
		{"h keyword", "transformer.h.7.attn.q_proj.weight", 7, true},
		{"layer keyword", "encoder.layer.12.output", 12, true},
		{"blk keyword", "blk.0.attn_q.weight", 0, true},
		{"no keyword", "token_embd.weight", -1, false},
		{"keyword without number", "model.layers.abc.weight", -1, false},
		{"keyword is last part", "model.layers", -1, false},
		{"empty", "", -1, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			idx, ok := parseONNXLayerIndex(c.in)
			assert.Equal(t, c.ok, ok)
			assert.Equal(t, c.idx, idx)
		})
	}
}

func TestSuffixOnBoundary(t *testing.T) {
	t.Run("norm suffix needs a component boundary", func(t *testing.T) {
		assert.True(t, suffixOnBoundary("norm.weight", "norm.weight"))
		assert.True(t, suffixOnBoundary("model.norm.weight", "norm.weight"))
		assert.False(t, suffixOnBoundary("input_layernorm.weight", "norm.weight"))
		assert.False(t, suffixOnBoundary("post_attention_layernorm.weight", "norm.weight"))
		assert.True(t, suffixOnBoundary("model.final_layernorm.weight", "norm.weight"))
		assert.True(t, suffixOnBoundary("gpt_neox.final_layer_norm.weight", "norm.weight"))
		assert.True(t, suffixOnBoundary("model.final_norm.weight", "norm.weight"))
	})

	t.Run("other suffixes are unrestricted", func(t *testing.T) {
		assert.True(t, suffixOnBoundary("transformer.ln_f.weight", "ln_f.weight"))
	})
}
