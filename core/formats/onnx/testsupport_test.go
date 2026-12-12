package onnx

import "google.golang.org/protobuf/proto"

// tensorOf builds a small initializer with the given dims and data type.
func tensorOf(name string, dims []int64, dtype int32, raw []byte) *TensorProto {
	return &TensorProto{
		Name:     proto.String(name),
		Dims:     dims,
		DataType: proto.Int32(dtype),
		RawData:  raw,
	}
}

// modelOf wraps initializers into a model with a graph.
func modelOf(inits ...*TensorProto) *ModelProto {
	return &ModelProto{
		IrVersion: proto.Int64(8),
		Graph: &GraphProto{
			Name:        proto.String("test_graph"),
			Initializer: inits,
		},
	}
}

// syntheticLlamaModel builds a compact two-layer llama-like model. Layer 0
// uses named projections, layer 1 uses anonymous MatMul initializers.
func syntheticLlamaModel() *ModelProto {
	raw := func(n int) []byte { return make([]byte, n) }
	m := modelOf(
		tensorOf("model.embed_tokens.weight", []int64{100, 256}, 1, raw(8)),
		tensorOf("model.norm.weight", []int64{256}, 1, raw(4)),
		tensorOf("lm_head.weight", []int64{100, 256}, 1, raw(8)),
		tensorOf("model.layers.0.input_layernorm.weight", []int64{256}, 1, raw(4)),
		tensorOf("model.layers.0.self_attn.q_proj.weight", []int64{256, 256}, 1, raw(16)),
		tensorOf("model.layers.0.self_attn.k_proj.weight", []int64{128, 256}, 1, raw(16)),
		tensorOf("model.layers.0.self_attn.v_proj.weight", []int64{128, 256}, 1, raw(16)),
		tensorOf("model.layers.0.self_attn.o_proj.weight", []int64{256, 256}, 1, raw(16)),
		tensorOf("model.layers.0.post_attention_layernorm.weight", []int64{256}, 1, raw(4)),
		tensorOf("model.layers.0.mlp.gate_proj.weight", []int64{512, 256}, 1, raw(16)),
		tensorOf("model.layers.0.mlp.up_proj.weight", []int64{512, 256}, 1, raw(16)),
		tensorOf("model.layers.0.mlp.down_proj.weight", []int64{256, 512}, 1, raw(16)),
		tensorOf("model.layers.1.input_layernorm.weight", []int64{256}, 1, raw(4)),
		tensorOf("model.layers.1.MatMul_0", []int64{256, 256}, 1, raw(16)),
		tensorOf("model.layers.1.MatMul_1", []int64{128, 256}, 1, raw(16)),
		tensorOf("model.layers.1.MatMul_2", []int64{128, 256}, 1, raw(16)),
		tensorOf("model.layers.1.MatMul_3", []int64{256, 256}, 1, raw(16)),
		tensorOf("model.layers.1.post_attention_layernorm.weight", []int64{256}, 1, raw(4)),
		tensorOf("model.layers.1.MatMul_4", []int64{512, 256}, 1, raw(16)),
		tensorOf("model.layers.1.MatMul_5", []int64{512, 256}, 1, raw(16)),
		tensorOf("model.layers.1.MatMul_6", []int64{256, 512}, 1, raw(16)),
	)
	m.Graph.Node = []*NodeProto{{
		OpType: proto.String("RMSNorm"),
		Attribute: []*AttributeProto{{
			Name: proto.String("epsilon"),
			F:    proto.Float32(1e-6),
		}},
	}}
	return m
}
