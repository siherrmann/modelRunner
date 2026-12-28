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

// PixtralVisionEncoder turns images into rows the language model takes in place of token embeddings: the merged patches line by line, with a
// learned row between two lines. The whole tower is one compiled program per image size.
type PixtralVisionEncoder struct {
	g       *gpuer.Gpuer
	config  PixtralVisionConfig
	weights *PixtralVisionWeights

	mu    sync.Mutex // serialises the runs: a program owns its buffers
	progs *prog.Cache[[2]int]
}

type pixtralAux struct{ patches, out backend.DevicePtr }

// NewPixtralVisionEncoder builds the encoder on loaded weights, which Close releases.
func NewPixtralVisionEncoder(g *gpuer.Gpuer, cfg PixtralVisionConfig, weights *PixtralVisionWeights) *PixtralVisionEncoder {
	return &PixtralVisionEncoder{g: g, config: cfg, weights: weights, progs: prog.NewCache[[2]int](4)}
}

// pixtralRows is the number of rows of an image of so many patches: the merged patches and a break after every line but the last.
func pixtralRows(gridH, gridW, merge int) int {
	lines := gridH / merge
	return lines*(gridW/merge) + lines - 1
}

// Encode runs the tower on one image and returns [pixtralRows, OutHiddenDim] fp32 in a buffer the caller frees.
func (v *PixtralVisionEncoder) Encode(img *mediaimage.PatchedImage) (backend.DevicePtr, error) {
	if img == nil || img.GridT != 1 || img.MergeSize != v.config.Merge || img.PatchDim != 3*v.config.Patch*v.config.Patch ||
		len(img.Patches) != img.NumPatches()*img.PatchDim || img.NumTokens() == 0 {
		return nil, fmt.Errorf("pixtral: not a patched still image")
	}
	v.mu.Lock()
	defer v.mu.Unlock()
	c, err := v.progs.GetOr([2]int{img.GridH, img.GridW}, func() (*prog.Compiled, error) { return v.build(img) })
	if err != nil {
		return nil, fmt.Errorf("pixtral: compiling the tower: %w", err)
	}
	aux := c.Aux.(*pixtralAux)
	if err := v.g.Driver.MemcpyH2D(c.Ptr(aux.patches), core.Float32ToBytes(img.Patches)); err != nil {
		return nil, fmt.Errorf("pixtral: uploading patches: %w", err)
	}
	if err := c.Run(); err != nil {
		return nil, fmt.Errorf("pixtral: running the tower: %w", err)
	}
	bytes := int64(pixtralRows(img.GridH, img.GridW, img.MergeSize)*v.config.OutHiddenDim) * 4
	out, err := v.g.Driver.Alloc(bytes)
	if err != nil {
		return nil, fmt.Errorf("pixtral: allocating %d bytes of image embeddings: %w", bytes, err)
	}
	if err := v.g.Driver.MemcpyD2D(out, 0, c.Ptr(aux.out), 0, bytes); err != nil {
		_ = v.g.Driver.Free(out)
		return nil, fmt.Errorf("pixtral: %w", err)
	}
	return out, nil
}

// build compiles the tower for the size of img.
func (v *PixtralVisionEncoder) build(img *mediaimage.PatchedImage) (*prog.Compiled, error) {
	const queryChunk = 256 // rows one attention dispatch computes, so that a large image stays far from the GPU watchdog
	cfg, w := v.config, v.weights
	n, d, heads, merged, cells := img.NumPatches(), cfg.EmbeddingDim, cfg.NumHeads, img.NumTokens(), cfg.Merge*cfg.Merge
	place, err := ComputeVisionPatchPositions(1, img.GridH, img.GridW, cfg.Merge)
	if err != nil {
		return nil, err
	}
	rows, line := pixtralRows(img.GridH, img.GridW, cfg.Merge), img.GridW/cfg.Merge
	order := make([]int32, rows) // the merged patch of every row, behind them all the break
	for i := range order {
		if order[i] = intconv.To[int32](i - i/(line+1)); i%(line+1) == line {
			order[i] = intconv.To[int32](merged)
		}
	}

	p := prog.NewPlan(v.g.Engine, core.GPUContext{Driver: v.g.Driver}.DriverContext())
	floats := func(rows, cols int) backend.DevicePtr { return p.Scratch(int64(rows*cols) * 4) }
	linear := func(x, l backend.DevicePtr, rows, in, out int) backend.DevicePtr {
		y := floats(rows, out)
		p.MatMul(x, l, y, rows, out, in, false, true)
		return y
	}
	norm := func(x, l backend.DevicePtr) backend.DevicePtr {
		y := floats(n, d)
		p.Call("RMSNorm", x, l, y, n, d, cfg.Eps, backend.NORM_TYPE_STANDARD)
		return y
	}
	aux := &pixtralAux{patches: p.Input(int64(len(img.Patches)) * 4), out: p.Input(int64(rows*cfg.OutHiddenDim) * 4)}
	dOrder, hPos, wPos, segment := p.Input(int64(rows)*4), p.Input(int64(n)*4), p.Input(int64(n)*4), p.Input(8)
	rotate := func(x backend.DevicePtr) {
		groups := intconv.To[uint32]((n*d/2 + 255) / 256)
		p.Dispatch(backend.KERNEL_ROPE_AXIAL, [3]uint32{groups, 1, 1}, [3]uint32{256, 1, 1}, []backend.DevicePtr{x, hPos, wPos}, []any{intconv.To[int32](n), intconv.To[int32](heads), intconv.To[int32](d / heads), cfg.Theta})
	}

	x := norm(linear(aux.patches, w.Patch, n, img.PatchDim, d), w.PreNorm)
	scale := float32(1 / math.Sqrt(float64(d/heads)))
	for _, b := range w.Blocks {
		y := norm(x, b.LN1)
		q, k, val, attended := linear(y, b.Q, n, d, d), linear(y, b.K, n, d, d), linear(y, b.V, n, d, d), floats(n, d)
		rotate(q)
		rotate(k)
		for at := 0; at < n; at += queryChunk {
			p.Call("WindowedAttention", q, k, val, segment, attended, 1, n, heads, d/heads, scale, at, min(queryChunk, n-at))
		}
		p.ResidualAdd(x, linear(attended, b.Out, n, d, d), n*d)
		y = norm(x, b.LN2)
		gate, up, act := linear(y, b.Gate, n, d, cfg.InterDim), linear(y, b.Up, n, d, cfg.InterDim), floats(n, cfg.InterDim)
		p.Call("SwiGLU", gate, up, act, n*cfg.InterDim)
		p.ResidualAdd(x, linear(act, b.Down, n, cfg.InterDim, d), n*d)
	}
	// The merger reads the patches of a block feature by feature.
	blocks := floats(n, d)
	p.Transpose(norm(x, w.Norm), blocks, []int{1, merged, cells, d}, []int{0, 1, 3, 2})
	y := linear(linear(blocks, w.Merge, merged, cells*d, d), w.Project1, merged, d, cfg.OutHiddenDim)
	act, table := floats(merged, cfg.OutHiddenDim), floats(merged+1, cfg.OutHiddenDim)
	p.Call("GELU", y, act, merged*cfg.OutHiddenDim)
	width := int64(cfg.OutHiddenDim) * 4
	p.MatMul(act, w.Project2, table.Offset(0, int64(merged)*width), merged, cfg.OutHiddenDim, cfg.OutHiddenDim, false, true)
	p.Copy(w.Break, table.Offset(int64(merged)*width, width), width)
	p.Call("BatchEmbeddingLookup", table, aux.out, dOrder, rows, cfg.OutHiddenDim, backend.QUANT_FP_32, float32(1))

	c, err := p.Build()
	if err != nil {
		return nil, err
	}
	for dst, data := range map[backend.DevicePtr][]byte{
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

// Close releases the programs and the weights; a second Close does nothing.
func (v *PixtralVisionEncoder) Close() {
	if v == nil {
		return
	}
	v.progs.Release()
	v.weights.Close(v.g.Driver)
}
