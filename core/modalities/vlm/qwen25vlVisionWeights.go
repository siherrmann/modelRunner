package vlm

import (
	"strings"

	"fmt"

	"github.com/siherrmann/gpuer"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core"
)

// Qwen25VLVisionBlockWeights holds one vision transformer block's GPU device
// pointers. Every projection (attn q/k/v/out, ffn gate/up/down) carries a
// bias -- unlike the LLM decoder blocks elsewhere in this codebase, Qwen2.5-VL's
// vision tower's Linear layers are NOT bias-free.
type Qwen25VLVisionBlockWeights struct {
	LN1W backend.DevicePtr // attn RMSNorm (weight-only)
	LN2W backend.DevicePtr // ffn RMSNorm (weight-only)

	QW, QB     backend.DevicePtr
	KW, KB     backend.DevicePtr
	VW, VB     backend.DevicePtr
	OutW, OutB backend.DevicePtr

	GateW, GateB backend.DevicePtr
	UpW, UpB     backend.DevicePtr
	DownW, DownB backend.DevicePtr
}

// Qwen25VLVisionWeights holds every GPU device pointer the vision tower
// needs, pre-resolved from an mmproj GGUF/safetensors provider.
type Qwen25VLVisionWeights struct {
	// PatchEmbedW is the Conv3d patch embedding, REPACKED at load time into a
	// single [EmbeddingDim, PatchDim] dense matrix (PatchDim =
	// InChannels*TemporalPatchSize*PatchSize*PatchSize, e.g. 3*2*14*14=1176)
	// so it can run as one ordinary GEMV/GEMM against
	// image.PatchedImage.Patches. An HF checkpoint stores this matrix
	// directly and it is uploaded as-is; an mmproj GGUF instead stores the
	// Conv3d kernel's temporal slices as separate tensors, in an order that
	// does NOT match PatchedImage's own per-patch feature layout, and is
	// repacked into this layout by qwen25VLPatchEmbedTransform -- see its
	// doc comment for the exact correspondence and why it is necessary.
	PatchEmbedW backend.DevicePtr
	PatchDim    int // in_channels * temporal_patch_size * patch_size * patch_size

	Blocks []Qwen25VLVisionBlockWeights

	PostLNW backend.DevicePtr // merger's ln_q (v.post_ln.weight)
	Merge0W backend.DevicePtr // mm.0.weight [merge_unit*dim, merge_unit*dim]
	Merge0B backend.DevicePtr
	Merge2W backend.DevicePtr // mm.2.weight [merge_unit*dim, out_hidden_dim]
	Merge2B backend.DevicePtr
}

// TODO: add comment
func LoadQwen25VLVisionWeights(driver backend.GPUDriver, eng backend.MathEngine, cfg *Qwen25VLVisionConfig, provider core.TensorFloat32Provider) (*Qwen25VLVisionWeights, error) {
	if driver == nil || cfg == nil || provider == nil {
		return nil, fmt.Errorf("LoadQwen25VLVisionWeights: driver, cfg and provider are all required")
	}
	if !provider.HasTensor("visual.patch_embed.proj.weight") {
		return nil, fmt.Errorf("LoadQwen25VLVisionWeights: provider has no %q -- an mmproj GGUF must be wrapped with OpenQwen25VLMMProj (or f.Provider(Qwen25VLVisionMMProjMapping(...))) before it reaches this function",
			"visual.patch_embed.proj.weight")
	}
	return loadQwen25VLVisionWeightsHF(driver, eng, cfg, provider)
}

// loadQwen25VLVisionWeightsHF uploads the tower. The projection weights are ClassMatMul tensors of the weight-format rule
// (core/weightFormat.go): the f16 / Q8_0 of the mmproj goes to the device as fp16 / Q8_0 and prog.Builder.MatMul multiplies it in that
// format. Biases, norms and the repacked patch embedding stay float32.
func loadQwen25VLVisionWeightsHF(driver backend.GPUDriver, eng backend.MathEngine, cfg *Qwen25VLVisionConfig, provider core.TensorFloat32Provider) (*Qwen25VLVisionWeights, error) {
	g := &gpuer.Gpuer{Driver: driver, Engine: eng}
	isMatMul := func(name string) bool {
		for _, suf := range []string{"attn.proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight", "merger.mlp.0.weight", "merger.mlp.2.weight"} {
			if strings.HasSuffix(name, suf) {
				return true
			}
		}
		return false
	}
	upload := func(f []float32, label string) (backend.DevicePtr, error) {
		if len(f) == 0 {
			return nil, fmt.Errorf("loadQwen25VLVisionWeightsHF: %q is empty", label)
		}
		ptr, errAlloc := driver.Alloc(int64(len(f) * 4))
		if errAlloc != nil || ptr == nil {
			return nil, fmt.Errorf("loadQwen25VLVisionWeightsHF: allocating device buffer for %q: %w", label, errAlloc)
		}
		if err := driver.MemcpyH2D(ptr, core.Float32ToBytes(f)); err != nil {
			return nil, fmt.Errorf("loadQwen25VLVisionWeightsHF: uploading %q: %w", label, err)
		}
		return ptr, nil
	}
	fetch := func(name string) ([]float32, error) {
		f, err := provider.GetTensorFloat32(name)
		if err != nil {
			return nil, fmt.Errorf("loadQwen25VLVisionWeightsHF: reading %q: %w", name, err)
		}
		if len(f) == 0 {
			return nil, fmt.Errorf("loadQwen25VLVisionWeightsHF: %q is empty or missing", name)
		}
		return f, nil
	}
	uploadNamed := func(name string) (backend.DevicePtr, error) {
		f, err := fetch(name)
		if err != nil {
			return nil, err
		}
		return upload(f, name)
	}
	uploadWeight := func(name string) (backend.DevicePtr, error) {
		if isMatMul(name) {
			p, err := core.UploadMatMulWeight(g, provider, name)
			if err != nil {
				return nil, err
			}
			if p != nil {
				return p, nil
			}
		}
		return uploadNamed(name) // biases, norms; a provider without raw access (synthetic test provider): float32
	}
	splitQKV3 := func(name string) (q, k, v []float32, err error) {
		combined, err := fetch(name)
		if err != nil {
			return nil, nil, nil, err
		}
		if len(combined)%3 != 0 {
			return nil, nil, nil, fmt.Errorf("loadQwen25VLVisionWeightsHF: %q has %d elements, not divisible by 3", name, len(combined))
		}
		third := len(combined) / 3
		return combined[0:third], combined[third : 2*third], combined[2*third : 3*third], nil
	}

	w := &Qwen25VLVisionWeights{}

	patchFlat, err := fetch("visual.patch_embed.proj.weight")
	if err != nil {
		return nil, err
	}
	if cfg.EmbeddingDim <= 0 || len(patchFlat)%cfg.EmbeddingDim != 0 {
		return nil, fmt.Errorf("loadQwen25VLVisionWeightsHF: visual.patch_embed.proj.weight has %d elements, not divisible by EmbeddingDim %d", len(patchFlat), cfg.EmbeddingDim)
	}
	patchDim := len(patchFlat) / cfg.EmbeddingDim
	patchPtr, err := upload(patchFlat, "visual.patch_embed.proj.weight")
	if err != nil {
		return nil, err
	}
	w.PatchEmbedW, w.PatchDim = patchPtr, patchDim

	w.Blocks = make([]Qwen25VLVisionBlockWeights, cfg.Depth)
	for l := 0; l < cfg.Depth; l++ {
		p := fmt.Sprintf("visual.blocks.%d.", l)
		var bw Qwen25VLVisionBlockWeights

		var err error
		if data, typ, shape, rowMajor, okRaw := core.RawTensor(provider, p+"attn.qkv.weight"); okRaw {
			parts, partShape, okSplit := core.SliceThirds(data, shape, rowMajor)
			if !okSplit {
				return nil, fmt.Errorf("loadQwen25VLVisionWeightsHF: %q is not three equal row blocks", p+"attn.qkv.weight")
			}
			for i, dst := range []*backend.DevicePtr{&bw.QW, &bw.KW, &bw.VW} {
				if *dst, err = core.UploadMatMulBytes(g, parts[i], typ, partShape, rowMajor); err != nil {
					return nil, fmt.Errorf("loadQwen25VLVisionWeightsHF: %q part %d: %w", p+"attn.qkv.weight", i, err)
				}
			}
		} else {
			qkvW, kW, vW, errS := splitQKV3(p + "attn.qkv.weight")
			if errS != nil {
				return nil, errS
			}
			if bw.QW, err = upload(qkvW, p+"attn.qkv.weight[Q]"); err != nil {
				return nil, err
			}
			if bw.KW, err = upload(kW, p+"attn.qkv.weight[K]"); err != nil {
				return nil, err
			}
			if bw.VW, err = upload(vW, p+"attn.qkv.weight[V]"); err != nil {
				return nil, err
			}
		}
		qB, kB, vB, err := splitQKV3(p + "attn.qkv.bias")
		if err != nil {
			return nil, err
		}
		if bw.QB, err = upload(qB, p+"attn.qkv.bias[Q]"); err != nil {
			return nil, err
		}
		if bw.KB, err = upload(kB, p+"attn.qkv.bias[K]"); err != nil {
			return nil, err
		}
		if bw.VB, err = upload(vB, p+"attn.qkv.bias[V]"); err != nil {
			return nil, err
		}

		fields := []struct {
			name string
			dst  *backend.DevicePtr
		}{
			{p + "norm1.weight", &bw.LN1W},
			{p + "norm2.weight", &bw.LN2W},
			{p + "attn.proj.weight", &bw.OutW}, {p + "attn.proj.bias", &bw.OutB},
			{p + "mlp.gate_proj.weight", &bw.GateW}, {p + "mlp.gate_proj.bias", &bw.GateB},
			{p + "mlp.up_proj.weight", &bw.UpW}, {p + "mlp.up_proj.bias", &bw.UpB},
			{p + "mlp.down_proj.weight", &bw.DownW}, {p + "mlp.down_proj.bias", &bw.DownB},
		}
		for _, f := range fields {
			ptr, err := uploadWeight(f.name)
			if err != nil {
				return nil, err
			}
			*f.dst = ptr
		}
		w.Blocks[l] = bw
	}

	for _, f := range []struct {
		name string
		dst  *backend.DevicePtr
	}{
		{"visual.merger.ln_q.weight", &w.PostLNW},
		{"visual.merger.mlp.0.weight", &w.Merge0W}, {"visual.merger.mlp.0.bias", &w.Merge0B},
		{"visual.merger.mlp.2.weight", &w.Merge2W}, {"visual.merger.mlp.2.bias", &w.Merge2B},
	} {
		ptr, err := uploadWeight(f.name)
		if err != nil {
			return nil, err
		}
		*f.dst = ptr
	}

	return w, nil
}

// Close releases every device buffer held by w and empties it, so a second Close does nothing. Safe on nil and on partially populated weights.
func (w *Qwen25VLVisionWeights) Close(driver backend.GPUDriver) { freeQwen25VLVisionWeights(driver, w) }

// freeQwen25VLVisionWeights releases every device buffer held by w (and empties w). It is safe
// on nil arguments and on partially populated weights.
func freeQwen25VLVisionWeights(driver backend.GPUDriver, w *Qwen25VLVisionWeights) {
	if driver == nil || w == nil {
		return
	}
	free := func(ps ...backend.DevicePtr) {
		for _, p := range ps {
			if p != nil {
				core.FreeWeight(driver, p)
			}
		}
	}
	free(w.PatchEmbedW, w.PostLNW, w.Merge0W, w.Merge0B, w.Merge2W, w.Merge2B)
	for _, b := range w.Blocks {
		free(b.LN1W, b.LN2W, b.QW, b.QB, b.KW, b.KB, b.VW, b.VB, b.OutW, b.OutB,
			b.GateW, b.GateB, b.UpW, b.UpB, b.DownW, b.DownB)
	}
	*w = Qwen25VLVisionWeights{}
}
