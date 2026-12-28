package vlm

import (
	"fmt"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/mmproj"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// PixtralVisionConfig is the shape of a Pixtral tower with the patch merger of Mistral 3 and later.
type PixtralVisionConfig struct {
	EmbeddingDim, Depth, NumHeads, InterDim int
	Patch, Merge                            int
	OutHiddenDim                            int // width of the language model
	Eps, Theta                              float32
}

// newPixtralVisionConfig checks what an mmproj file says about its tower.
func newPixtralVisionConfig(c *mmproj.EncoderConfig, merge int, theta float32) (PixtralVisionConfig, error) {
	cfg := PixtralVisionConfig{EmbeddingDim: c.EmbeddingDim, Depth: c.BlockCount, NumHeads: c.HeadCount, InterDim: c.FeedForwardDim,
		Patch: c.PatchSize, Merge: merge, OutHiddenDim: c.ProjectionDim, Eps: c.LayerNormEps, Theta: theta}
	for name, v := range map[string]int{"width": cfg.EmbeddingDim, "layers": cfg.Depth, "heads": cfg.NumHeads, "feed forward width": cfg.InterDim,
		"patch size": cfg.Patch, "merge size": cfg.Merge, "projection width": cfg.OutHiddenDim} {
		if v <= 0 {
			return cfg, fmt.Errorf("the pixtral tower has no %s", name)
		}
	}
	if cfg.EmbeddingDim%cfg.NumHeads != 0 || cfg.EmbeddingDim/cfg.NumHeads%4 != 0 || cfg.Eps <= 0 || cfg.Theta <= 1 {
		return cfg, fmt.Errorf("a pixtral tower of width %d with %d heads, epsilon %g and frequency base %g is not supported", cfg.EmbeddingDim, cfg.NumHeads, cfg.Eps, cfg.Theta)
	}
	return cfg, nil
}

// PixtralVisionBlock holds the weights of one transformer block; no layer has a bias.
type PixtralVisionBlock struct{ LN1, Q, K, V, Out, LN2, Gate, Up, Down backend.DevicePtr }

// PixtralVisionWeights holds the tower on the device.
type PixtralVisionWeights struct {
	Patch, PreNorm     backend.DevicePtr // [EmbeddingDim, 3*Patch*Patch], [EmbeddingDim]
	Blocks             []PixtralVisionBlock
	Norm, Merge        backend.DevicePtr // in front of the merge, [EmbeddingDim, Merge*Merge*EmbeddingDim]
	Project1, Project2 backend.DevicePtr
	Break              backend.DevicePtr // [OutHiddenDim], the row at the end of every line of the image but the last

	owned []backend.DevicePtr
}

// LoadPixtralVisionWeights uploads the tower of an mmproj file. Matrices go to the device in the format core.UploadMatMulWeight picks, all
// others as fp32.
func LoadPixtralVisionWeights(g *gpuer.Gpuer, cfg PixtralVisionConfig, provider core.TensorFloat32Provider) (_ *PixtralVisionWeights, err error) {
	w := &PixtralVisionWeights{}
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
			err = fmt.Errorf("pixtral: loading %s: %w", name, e)
		}
		return p
	}
	floats := func(name string, want int) backend.DevicePtr {
		if err != nil {
			return nil
		}
		f, e := provider.GetTensorFloat32(name)
		if e == nil && len(f) != want {
			e = fmt.Errorf("%d values, want %d", len(f), want)
		}
		if e != nil {
			return keep(nil, e, name)
		}
		p, e := g.Driver.Alloc(int64(want) * 4)
		if e == nil {
			e = g.Driver.MemcpyH2D(p, core.Float32ToBytes(f))
		}
		return keep(p, e, name)
	}
	matrix := func(name string, out, in int) backend.DevicePtr {
		if err != nil {
			return nil
		}
		_, _, shape, _, ok := core.RawTensor(provider, name)
		if !ok || len(shape) != 2 || shape[0] != intconv.To[uint64](in) || shape[1] != intconv.To[uint64](out) {
			return keep(nil, fmt.Errorf("shape %v, want [%d %d]", shape, in, out), name)
		}
		p, e := core.UploadMatMulWeight(g, provider, name)
		return keep(p, e, name)
	}

	d := cfg.EmbeddingDim
	w.Patch, w.PreNorm = floats("v.patch_embd.weight", d*3*cfg.Patch*cfg.Patch), floats("v.pre_ln.weight", d)
	for l := 0; l < cfg.Depth && err == nil; l++ {
		p := fmt.Sprintf("v.blk.%d.", l)
		w.Blocks = append(w.Blocks, PixtralVisionBlock{
			LN1: floats(p+"ln1.weight", d), Q: matrix(p+"attn_q.weight", d, d), K: matrix(p+"attn_k.weight", d, d), V: matrix(p+"attn_v.weight", d, d), Out: matrix(p+"attn_out.weight", d, d),
			LN2: floats(p+"ln2.weight", d), Gate: matrix(p+"ffn_gate.weight", cfg.InterDim, d), Up: matrix(p+"ffn_up.weight", cfg.InterDim, d), Down: matrix(p+"ffn_down.weight", d, cfg.InterDim),
		})
	}
	w.Norm, w.Merge = floats("mm.input_norm.weight", d), matrix("mm.patch_merger.weight", d, cfg.Merge*cfg.Merge*d)
	w.Project1, w.Project2 = matrix("mm.1.weight", cfg.OutHiddenDim, d), matrix("mm.2.weight", cfg.OutHiddenDim, cfg.OutHiddenDim)
	w.Break = floats("v.token_embd.img_break", cfg.OutHiddenDim)
	return w, err
}

// Close releases the device memory; a second Close does nothing.
func (w *PixtralVisionWeights) Close(driver backend.GPUDriver) {
	if w == nil {
		return
	}
	for _, p := range w.owned {
		core.FreeWeight(driver, p)
	}
	*w = PixtralVisionWeights{}
}
