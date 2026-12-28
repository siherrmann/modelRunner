package vlm

import (
	"fmt"
	"math"
	"sync"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/graph/prog"
	"github.com/siherrmann/modelrunner/core/intconv"
	mediaimage "github.com/siherrmann/modelrunner/core/media/image"
)

// Qwen3VLVisionEncoder turns images into rows the language model takes in place of token embeddings. The whole tower is one compiled program per
// image size.
type Qwen3VLVisionEncoder struct {
	g       *gpuer.Gpuer
	config  Qwen3VLVisionConfig
	weights *Qwen3VLVisionWeights

	mu    sync.Mutex // serialises the runs: a program owns its buffers
	progs *prog.Cache[qwen3VLKey]
}

type qwen3VLKey struct{ gridH, gridW, patchDim int }

type qwen3VLAux struct{ patches, out backend.DevicePtr }

// NewQwen3VLVisionEncoder builds the encoder on loaded weights, which Close releases.
func NewQwen3VLVisionEncoder(g *gpuer.Gpuer, cfg Qwen3VLVisionConfig, weights *Qwen3VLVisionWeights) *Qwen3VLVisionEncoder {
	return &Qwen3VLVisionEncoder{g: g, config: cfg, weights: weights, progs: prog.NewCache[qwen3VLKey](4)}
}

// Encode runs the tower on one image and returns [img.NumTokens(), OutHiddenDim] fp32 in a buffer the caller frees.
func (v *Qwen3VLVisionEncoder) Encode(img *mediaimage.PatchedImage) (backend.DevicePtr, error) {
	if img == nil || img.GridT != 1 || img.MergeSize != v.config.Merge || len(img.Patches) != img.NumPatches()*img.PatchDim || img.NumTokens() == 0 {
		return nil, fmt.Errorf("qwen3vl: not a patched still image")
	}
	v.mu.Lock()
	defer v.mu.Unlock()
	c, err := v.progs.GetOr(qwen3VLKey{img.GridH, img.GridW, img.PatchDim}, func() (*prog.Compiled, error) { return v.build(img) })
	if err != nil {
		return nil, fmt.Errorf("qwen3vl: compiling the tower: %w", err)
	}
	aux := c.Aux.(*qwen3VLAux)
	if err := v.g.Driver.MemcpyH2D(c.Ptr(aux.patches), core.Float32ToBytes(img.Patches)); err != nil {
		return nil, fmt.Errorf("qwen3vl: uploading patches: %w", err)
	}
	if err := c.Run(); err != nil {
		return nil, fmt.Errorf("qwen3vl: running the tower: %w", err)
	}
	bytes := int64(img.NumTokens()*v.config.OutHiddenDim) * 4
	out, err := v.g.Driver.Alloc(bytes)
	if err != nil || out == nil {
		return nil, fmt.Errorf("qwen3vl: allocating %d bytes of image embeddings: %w", bytes, err)
	}
	if err := v.g.Driver.MemcpyD2D(out, 0, c.Ptr(aux.out), 0, bytes); err != nil {
		_ = v.g.Driver.Free(out)
		return nil, fmt.Errorf("qwen3vl: %w", err)
	}
	return out, nil
}

// build compiles the tower for the size of img.
func (v *Qwen3VLVisionEncoder) build(img *mediaimage.PatchedImage) (*prog.Compiled, error) {
	const eps, theta = 1e-6, float32(10000)
	const queryChunk = 256 // rows one attention dispatch computes, so that a large image stays far from the GPU watchdog
	cfg, w := v.config, v.weights
	n, d, g, h, gw := img.NumPatches(), cfg.EmbeddingDim, cfg.PositionGrid, img.GridH, img.GridW
	place, err := ComputeVisionPatchPositions(1, h, gw, cfg.Merge)
	if err != nil {
		return nil, err
	}
	order := make([]int32, n) // where each patch lies in the resized position table, which is stored column by column
	for i := range order {
		order[i] = place.WPos[i]*intconv.To[int32](h) + place.HPos[i]
	}

	p := prog.NewPlan(v.g.Engine, core.GPUContext{Driver: v.g.Driver}.DriverContext())
	floats := func(rows, cols int) backend.DevicePtr { return p.Scratch(int64(rows*cols) * 4) }
	linear := func(x backend.DevicePtr, l weighted, rows, in, out int) backend.DevicePtr {
		y := floats(rows, out)
		p.MatMul(x, l.W, y, rows, out, in, false, true)
		p.BiasAdd(y, l.B, y, rows, out)
		return y
	}
	norm := func(x backend.DevicePtr, l weighted) backend.DevicePtr {
		y := floats(n, d)
		p.LayerNorm(l.W, l.B, x, y, n, d, eps)
		return y
	}
	aux := &qwen3VLAux{patches: p.Input(int64(len(img.Patches)) * 4), out: p.Input(int64(img.NumTokens()*cfg.OutHiddenDim) * 4)}
	rowMix, colMix := p.Input(int64(h*g)*4), p.Input(int64(gw*g)*4)
	dOrder, hPos, wPos, segment := p.Input(int64(n)*4), p.Input(int64(n)*4), p.Input(int64(n)*4), p.Input(8)

	// The position table is resized along the height, then along the width.
	rows, turned, resized, position := floats(h, g*d), floats(g, h*d), floats(gw, h*d), floats(n, d)
	p.MatMul(rowMix, w.Position, rows, h, g*d, g, false, false)
	p.Transpose(rows, turned, []int{1, h, g, d}, []int{0, 2, 1, 3})
	p.MatMul(colMix, turned, resized, gw, h*d, g, false, false)
	p.Call("BatchEmbeddingLookup", resized, position, dOrder, n, d, backend.QUANT_FP_32, float32(1))

	x := linear(aux.patches, w.Patch, n, img.PatchDim, d)
	p.ResidualAdd(x, position, n*d)
	scale := float32(1 / math.Sqrt(float64(cfg.HeadDim())))
	for _, b := range w.Blocks {
		y := norm(x, b.LN1)
		q, k, val, attended := linear(y, b.Q, n, d, d), linear(y, b.K, n, d, d), linear(y, b.V, n, d, d), floats(n, d)
		p.Call("VisionRoPE2D", q, k, hPos, wPos, n, cfg.NumHeads, cfg.HeadDim(), theta)
		for at := 0; at < n; at += queryChunk {
			p.Call("WindowedAttention", q, k, val, segment, attended, 1, n, cfg.NumHeads, cfg.HeadDim(), scale, at, min(queryChunk, n-at))
		}
		p.ResidualAdd(x, linear(attended, b.Out, n, d, d), n*d)
		y = linear(norm(x, b.LN2), b.FC1, n, d, cfg.InterDim)
		p.GELUTanh(y, y, n*cfg.InterDim)
		p.ResidualAdd(x, linear(y, b.FC2, n, cfg.InterDim, d), n*d)
	}
	tokens, wide := img.NumTokens(), cfg.Merge*cfg.Merge*d
	merged, act := linear(norm(x, w.Norm), w.Merge1, tokens, wide, wide), floats(tokens, wide)
	p.Call("GELU", merged, act, tokens*wide)
	p.MatMul(act, w.Merge2.W, aux.out, tokens, cfg.OutHiddenDim, wide, false, true)
	p.BiasAdd(aux.out, w.Merge2.B, aux.out, tokens, cfg.OutHiddenDim)

	c, err := p.Build()
	if err != nil {
		return nil, err
	}
	for dst, data := range map[backend.DevicePtr][]byte{
		rowMix: core.Float32ToBytes(resizeWeights(h, g)), colMix: core.Float32ToBytes(resizeWeights(gw, g)),
		dOrder: i32Bytes(order), hPos: i32Bytes(place.HPos), wPos: i32Bytes(place.WPos), segment: i32Bytes([]int32{0, intconv.To[int32](n)}),
	} {
		if err := v.g.Driver.MemcpyH2D(c.Ptr(dst), data); err != nil {
			c.Release()
			return nil, err
		}
	}
	c.Aux = aux
	return c, nil
}

// resizeWeights is the table [to, from] of the shares every old entry has in a new one when a line of from entries is resized linearly to to
// entries with its ends kept in place.
func resizeWeights(to, from int) []float32 {
	out := make([]float32, to*from)
	for i := 0; i < to; i++ {
		at := 0.0
		if to > 1 {
			at = float64(i) * float64(from-1) / float64(to-1)
		}
		lo := min(int(at), from-2)
		out[i*from+lo], out[i*from+lo+1] = float32(1-(at-float64(lo))), float32(at-float64(lo))
	}
	return out
}

// Close releases the programs and the weights; a second Close does nothing.
func (v *Qwen3VLVisionEncoder) Close() {
	if v == nil {
		return
	}
	v.progs.Release()
	v.weights.Close(v.g.Driver)
}
