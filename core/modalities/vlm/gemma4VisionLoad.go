package vlm

import (
	"fmt"
	"math"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
)

// TODO: add comment
func loadGemma4VisionWeights(drv backend.GPUDriver, eng backend.MathEngine, provider core.TensorFloat32Provider, numLayers int) (*Gemma4VisionWeights, error) {
	upload := func(name string) backend.DevicePtr {
		f, err := provider.GetTensorFloat32(name)
		if err != nil || len(f) == 0 {
			return nil
		}
		ptr, errAlloc := drv.Alloc(int64(len(f) * 4))
		if errAlloc != nil || ptr == nil {
			return nil
		}
		_ = drv.MemcpyH2D(ptr, core.Float32ToBytes(f))
		return ptr
	}

	// The projection weights are ClassMatMul tensors of the weight-format rule (core/weightFormat.go): the BF16 of the mmproj goes to the device as fp16
	// (or stays in a block format of the file) and prog.Builder.MatMul multiplies it in that format. Patch embedding, position table, norms and clip
	// bounds stay float32.
	g := &gpuer.Gpuer{Driver: drv, Engine: eng}
	matmul := func(name string) backend.DevicePtr {
		p, err := core.UploadMatMulWeight(g, provider, name)
		if err != nil {
			return nil // the missing weight is reported by the caller (or by the encoder when it runs)
		}
		if p == nil {
			return upload(name) // a provider without raw access (synthetic test provider): float32
		}
		return p
	}

	scalar := func(name string, fallback float32) float32 {
		f, err := provider.GetTensorFloat32(name)
		if err != nil || len(f) == 0 {
			return fallback
		}
		return f[0]
	}
	clipBounds := func(prefix string) Gemma4ClipBounds {
		return Gemma4ClipBounds{
			InMin:  scalar(prefix+".input_min", float32(math.Inf(-1))),
			InMax:  scalar(prefix+".input_max", float32(math.Inf(1))),
			OutMin: scalar(prefix+".output_min", float32(math.Inf(-1))),
			OutMax: scalar(prefix+".output_max", float32(math.Inf(1))),
		}
	}

	w := &Gemma4VisionWeights{}
	w.PatchInputProjW = upload("model.vision_tower.patch_embedder.input_proj.weight")
	if w.PatchInputProjW == nil {
		return nil, fmt.Errorf("gemma4 vision: no patch_embedder.input_proj.weight in provider (not a Gemma4 vision checkpoint?)")
	}
	w.PatchPositionTable = upload("model.vision_tower.patch_embedder.position_embedding_table")
	w.EmbeddingProjectionW = matmul("model.embed_vision.embedding_projection.weight")
	w.StdBias = upload("model.vision_tower.std_bias")
	w.StdScale = upload("model.vision_tower.std_scale")

	w.Layers = make([]Gemma4VisionEncoderLayer, numLayers)
	for i := 0; i < numLayers; i++ {
		p := fmt.Sprintf("model.vision_tower.encoder.layers.%d", i)
		var l Gemma4VisionEncoderLayer

		l.InputNormW = upload(p + ".input_layernorm.weight")
		l.PostAttnNormW = upload(p + ".post_attention_layernorm.weight")
		l.PreFeedForwardNormW = upload(p + ".pre_feedforward_layernorm.weight")
		l.PostFeedForwardNormW = upload(p + ".post_feedforward_layernorm.weight")

		l.Wq = matmul(p + ".self_attn.q_proj.linear.weight")
		l.Wk = matmul(p + ".self_attn.k_proj.linear.weight")
		l.Wv = matmul(p + ".self_attn.v_proj.linear.weight")
		l.Wo = matmul(p + ".self_attn.o_proj.linear.weight")
		l.QNormW = upload(p + ".self_attn.q_norm.weight")
		l.KNormW = upload(p + ".self_attn.k_norm.weight")
		l.QClip = clipBounds(p + ".self_attn.q_proj")
		l.KClip = clipBounds(p + ".self_attn.k_proj")
		l.VClip = clipBounds(p + ".self_attn.v_proj")
		l.OClip = clipBounds(p + ".self_attn.o_proj")

		l.GateProjW = matmul(p + ".mlp.gate_proj.linear.weight")
		l.UpProjW = matmul(p + ".mlp.up_proj.linear.weight")
		l.DownProjW = matmul(p + ".mlp.down_proj.linear.weight")
		l.GateClip = clipBounds(p + ".mlp.gate_proj")
		l.UpClip = clipBounds(p + ".mlp.up_proj")
		l.DownClip = clipBounds(p + ".mlp.down_proj")

		w.Layers[i] = l
	}

	return w, nil
}

// Close releases every device buffer of the tower and empties it; a second Close does nothing.
func (w *Gemma4VisionWeights) Close(drv backend.GPUDriver) {
	if w == nil || drv == nil {
		return
	}
	core.FreeWeight(drv, w.PatchInputProjW)
	core.FreeWeight(drv, w.PatchPositionTable)
	core.FreeWeight(drv, w.EmbeddingProjectionW)
	core.FreeWeight(drv, w.StdBias)
	core.FreeWeight(drv, w.StdScale)
	for _, l := range w.Layers {
		core.FreeWeight(drv, l.InputNormW)
		core.FreeWeight(drv, l.PostAttnNormW)
		core.FreeWeight(drv, l.PreFeedForwardNormW)
		core.FreeWeight(drv, l.PostFeedForwardNormW)
		core.FreeWeight(drv, l.Wq)
		core.FreeWeight(drv, l.Wk)
		core.FreeWeight(drv, l.Wv)
		core.FreeWeight(drv, l.Wo)
		core.FreeWeight(drv, l.QNormW)
		core.FreeWeight(drv, l.KNormW)
		core.FreeWeight(drv, l.GateProjW)
		core.FreeWeight(drv, l.UpProjW)
		core.FreeWeight(drv, l.DownProjW)
	}
	*w = Gemma4VisionWeights{}
}
