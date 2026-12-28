package vlm

import (
	"fmt"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core"
)

const qwen3VLPrefix = "model.visual."

// weighted is a linear layer or a norm: weight and bias.
type weighted struct{ W, B backend.DevicePtr }

// Qwen3VLVisionBlock holds the weights of one transformer block.
type Qwen3VLVisionBlock struct{ LN1, Q, K, V, Out, LN2, FC1, FC2 weighted }

// Qwen3VLVisionWeights holds the tower on the device.
type Qwen3VLVisionWeights struct {
	Patch    weighted          // [EmbeddingDim, PatchDim]
	Position backend.DevicePtr // [PositionGrid, PositionGrid, EmbeddingDim]
	Blocks   []Qwen3VLVisionBlock
	Norm     weighted // the merger's, in front of the merge
	Merge1   weighted
	Merge2   weighted

	owned []backend.DevicePtr
}

// LoadQwen3VLVisionWeights uploads the tower of a checkpoint. Matrices go to the device in the format core.UploadMatMulWeight picks, norms,
// biases, the patch embedding and the position table as fp32.
func LoadQwen3VLVisionWeights(g *gpuer.Gpuer, cfg Qwen3VLVisionConfig, provider core.TensorFloat32Provider) (_ *Qwen3VLVisionWeights, err error) {
	w := &Qwen3VLVisionWeights{}
	defer func() {
		if err != nil {
			w.Close(g.Driver)
		}
	}()
	keep := func(p backend.DevicePtr, e error, name string) backend.DevicePtr {
		if p != nil {
			w.owned = append(w.owned, p)
		}
		if err == nil && (e != nil || p == nil) {
			err = fmt.Errorf("qwen3vl: loading %s: %w", name, e)
		}
		return p
	}
	floats := func(name string, want int) []float32 {
		f, e := provider.GetTensorFloat32(qwen3VLPrefix + name)
		if e == nil && (len(f) == 0 || len(f)%want != 0) {
			e = fmt.Errorf("%d values, not rows of %d", len(f), want)
		}
		if e != nil {
			if err == nil {
				err = fmt.Errorf("qwen3vl: loading %s: %w", name, e)
			}
			return nil
		}
		return f
	}
	upload := func(f []float32, name string) backend.DevicePtr {
		if len(f) == 0 {
			return nil // floats has reported it
		}
		p, e := g.Driver.Alloc(int64(len(f)) * 4)
		if e == nil && p != nil {
			e = g.Driver.MemcpyH2D(p, core.Float32ToBytes(f))
		}
		return keep(p, e, name)
	}
	norm := func(name string) weighted {
		return weighted{upload(floats(name+".weight", cfg.EmbeddingDim), name), upload(floats(name+".bias", cfg.EmbeddingDim), name)}
	}
	linear := func(name string, out int) weighted {
		p, e := core.UploadMatMulWeight(g, provider, qwen3VLPrefix+name+".weight")
		return weighted{keep(p, e, name), upload(floats(name+".bias", out), name)}
	}

	d := cfg.EmbeddingDim
	w.Patch = weighted{upload(floats("patch_embed.proj.weight", d), "patch_embed.proj"), upload(floats("patch_embed.proj.bias", d), "patch_embed.proj")}
	w.Position = upload(floats("pos_embed.weight", cfg.PositionGrid*cfg.PositionGrid*d), "pos_embed")
	for l := 0; l < cfg.Depth && err == nil; l++ {
		p := fmt.Sprintf("blocks.%d.", l)
		b := Qwen3VLVisionBlock{LN1: norm(p + "norm1"), LN2: norm(p + "norm2"), Out: linear(p+"attn.proj", d), FC1: linear(p+"mlp.linear_fc1", cfg.InterDim), FC2: linear(p+"mlp.linear_fc2", d)}
		data, typ, shape, rowMajor, ok := core.RawTensor(provider, qwen3VLPrefix+p+"attn.qkv.weight")
		parts, partShape, split := core.SliceThirds(data, shape, rowMajor)
		bias := floats(p+"attn.qkv.bias", 3*d)
		if err == nil && (!ok || !split) {
			err = fmt.Errorf("qwen3vl: %sattn.qkv.weight is missing or not three matrices", p)
		}
		for i, dst := range []*weighted{&b.Q, &b.K, &b.V} {
			if err == nil {
				m, e := core.UploadMatMulBytes(g, parts[i], typ, partShape, rowMajor)
				*dst = weighted{keep(m, e, p+"attn.qkv"), upload(bias[i*d:(i+1)*d], p+"attn.qkv")}
			}
		}
		w.Blocks = append(w.Blocks, b)
	}
	w.Norm = norm("merger.norm")
	w.Merge1, w.Merge2 = linear("merger.linear_fc1", cfg.Merge*cfg.Merge*d), linear("merger.linear_fc2", cfg.OutHiddenDim)
	return w, err
}

// Close releases the device memory; a second Close does nothing.
func (w *Qwen3VLVisionWeights) Close(driver backend.GPUDriver) {
	if w == nil {
		return
	}
	for _, p := range w.owned {
		core.FreeWeight(driver, p)
	}
	*w = Qwen3VLVisionWeights{}
}
