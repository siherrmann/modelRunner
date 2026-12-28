package vlm

import (
	"math"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
	mediaimage "github.com/siherrmann/modelrunner/core/media/image"
)

// tinyQwen3VL is a miniature tower: 2x2x3 patches in time and space, a 5x5 position table.
var tinyQwen3VL = Qwen3VLVisionConfig{EmbeddingDim: 16, Depth: 2, NumHeads: 2, InterDim: 24, PositionGrid: 5, Merge: 2, OutHiddenDim: 12}

const tinyQwen3VLPatch = 3 * 2 * 2 * 2

// q3Tower are the tensors of a tower as the reference reads them.
type q3Tower map[string][]float32

// writeQwen3VLTower writes random weights for cfg to dir and returns them.
func writeQwen3VLTower(t *testing.T, dir string, cfg Qwen3VLVisionConfig) q3Tower {
	t.Helper()
	d, wide, tower := int64(cfg.EmbeddingDim), int64(cfg.Merge*cfg.Merge*cfg.EmbeddingDim), q3Tower{}
	shapes := map[string][]int64{"patch_embed.proj.weight": {d, 3, 2, 2, 2}, "patch_embed.proj.bias": {d}, "pos_embed.weight": {int64(cfg.PositionGrid * cfg.PositionGrid), d},
		"merger.norm.weight": {d}, "merger.norm.bias": {d}, "merger.linear_fc1.weight": {wide, wide}, "merger.linear_fc1.bias": {wide},
		"merger.linear_fc2.weight": {int64(cfg.OutHiddenDim), wide}, "merger.linear_fc2.bias": {int64(cfg.OutHiddenDim)}}
	for _, p := range []string{"blocks.0.", "blocks.1."} {
		inter := int64(cfg.InterDim)
		for name, shape := range map[string][]int64{"norm1.weight": {d}, "norm1.bias": {d}, "norm2.weight": {d}, "norm2.bias": {d}, "attn.qkv.weight": {3 * d, d}, "attn.qkv.bias": {3 * d},
			"attn.proj.weight": {d, d}, "attn.proj.bias": {d}, "mlp.linear_fc1.weight": {inter, d}, "mlp.linear_fc1.bias": {inter}, "mlp.linear_fc2.weight": {d, inter}, "mlp.linear_fc2.bias": {d}} {
			shapes[p+name] = shape
		}
	}
	var entries []safetensors.Entry
	for name, shape := range shapes {
		n, seed := 1, 0
		for _, s := range shape {
			n *= int(s)
		}
		for _, c := range name {
			seed = seed*31%1009 + int(c)
		}
		tower[name] = detVals(n, seed)
		entries = append(entries, safetensors.Entry{Name: qwen3VLPrefix + name, DType: "F32", Shape: shape, Data: core.Float32ToBytes(tower[name])})
	}
	require.NoError(t, safetensors.WriteFile(filepath.Join(dir, "model.safetensors"), entries))
	return tower
}

// loadTinyQwen3VL uploads such a tower.
func loadTinyQwen3VL(t *testing.T, env *cpuEnv) (*Qwen3VLVisionWeights, q3Tower) {
	t.Helper()
	dir := t.TempDir()
	tower := writeQwen3VLTower(t, dir, tinyQwen3VL)
	files, err := safetensors.ParseDir(dir)
	require.NoError(t, err)
	defer files.Close()
	w, err := LoadQwen3VLVisionWeights(env.G, tinyQwen3VL, files)
	require.NoError(t, err)
	return w, tower
}

// linear is x*W^T + b for one row.
func (w q3Tower) linear(name string, x []float64) []float64 {
	b, m := w[name+".bias"], w[name+".weight"]
	y := make([]float64, len(b))
	for i := range y {
		y[i] = float64(b[i])
		for j, v := range x {
			y[i] += v * float64(m[i*len(x)+j])
		}
	}
	return y
}

func (w q3Tower) norm(name string, x []float64) []float64 {
	var mean, variance float64
	for _, v := range x {
		mean += v / float64(len(x))
	}
	for _, v := range x {
		variance += (v - mean) * (v - mean) / float64(len(x))
	}
	y := make([]float64, len(x))
	for i, v := range x {
		y[i] = (v-mean)/math.Sqrt(variance+1e-6)*float64(w[name+".weight"][i]) + float64(w[name+".bias"][i])
	}
	return y
}

// forward is the tower in float64, written from transformers' Qwen3VLVisionModel. It shares no code with the encoder.
func (w q3Tower) forward(cfg Qwen3VLVisionConfig, img *mediaimage.PatchedImage) (out []float64) {
	d, hd := cfg.EmbeddingDim, cfg.EmbeddingDim/cfg.NumHeads
	add := func(a, b []float64) {
		for i := range a {
			a[i] += b[i]
		}
	}
	var x [][]float64
	var hs, ws []int
	for hb := 0; hb < img.GridH; hb += 2 {
		for wb := 0; wb < img.GridW; wb += 2 {
			for i := range 4 {
				hs, ws = append(hs, hb+i/2), append(ws, wb+i%2)
			}
		}
	}
	for i := range hs {
		patch := make([]float64, img.PatchDim)
		for j := range patch {
			patch[j] = float64(img.Patches[i*img.PatchDim+j])
		}
		row := w.linear("patch_embed.proj", patch)
		y, z := float64(hs[i])*float64(cfg.PositionGrid-1)/float64(img.GridH-1), float64(ws[i])*float64(cfg.PositionGrid-1)/float64(img.GridW-1)
		for corner := range 4 {
			cy, cz := int(y)+corner/2, int(z)+corner%2
			share := (1 - math.Abs(y-float64(cy))) * (1 - math.Abs(z-float64(cz)))
			if cy < cfg.PositionGrid && cz < cfg.PositionGrid {
				for j := range row {
					row[j] += share * float64(w["pos_embed.weight"][(cy*cfg.PositionGrid+cz)*d+j])
				}
			}
		}
		x = append(x, row)
	}
	rotate := func(v []float64, h, w int) {
		quarter := hd / 4
		for i := range 2 * quarter {
			pos := h
			if i >= quarter {
				pos = w
			}
			s, c := math.Sincos(float64(pos) / math.Pow(10000, float64(i%quarter)/float64(quarter)))
			a, b := v[i], v[i+hd/2]
			v[i], v[i+hd/2] = a*c-b*s, a*s+b*c
		}
	}
	for _, p := range []string{"blocks.0.", "blocks.1."} {
		qkv := make([][]float64, len(x))
		for i := range x {
			qkv[i] = w.linear(p+"attn.qkv", w.norm(p+"norm1", x[i]))
			for h := 0; h < 2*cfg.NumHeads; h++ { // queries, then keys
				rotate(qkv[i][h*hd:(h+1)*hd], hs[i], ws[i])
			}
		}
		for i := range x {
			att := make([]float64, d)
			for h := 0; h < cfg.NumHeads; h++ {
				var sum float64
				for j := range x {
					var dot float64
					for k := h * hd; k < (h+1)*hd; k++ {
						dot += qkv[i][k] * qkv[j][d+k]
					}
					e := math.Exp(dot / math.Sqrt(float64(hd)))
					sum += e
					for k := h * hd; k < (h+1)*hd; k++ {
						att[k] += e * qkv[j][2*d+k]
					}
				}
				for k := h * hd; k < (h+1)*hd; k++ {
					att[k] /= sum
				}
			}
			add(x[i], w.linear(p+"attn.proj", att))
		}
		for i := range x {
			y := w.linear(p+"mlp.linear_fc1", w.norm(p+"norm2", x[i]))
			for j, v := range y {
				y[j] = 0.5 * v * (1 + math.Tanh(math.Sqrt(2/math.Pi)*(v+0.044715*v*v*v)))
			}
			add(x[i], w.linear(p+"mlp.linear_fc2", y))
		}
	}
	for i := 0; i < len(x); i += 4 {
		var wide []float64
		for _, row := range x[i : i+4] {
			wide = append(wide, w.norm("merger.norm", row)...)
		}
		y := w.linear("merger.linear_fc1", wide)
		for j, v := range y {
			y[j] = 0.5 * v * (1 + math.Erf(v/math.Sqrt2))
		}
		out = append(out, w.linear("merger.linear_fc2", y)...)
	}
	return out
}

func tinyQwen3VLImage(gridH, gridW int) *mediaimage.PatchedImage {
	return &mediaimage.PatchedImage{Patches: detVals(gridH*gridW*tinyQwen3VLPatch, 5), PatchDim: tinyQwen3VLPatch, GridT: 1, GridH: gridH, GridW: gridW, MergeSize: 2}
}

func TestNewQwen3VLVisionEncoder(t *testing.T) {
	t.Run("keeps what it is given", func(t *testing.T) {
		env := newCPUEnv(t)
		w, _ := loadTinyQwen3VL(t, env)
		v := NewQwen3VLVisionEncoder(env.G, tinyQwen3VL, w)
		defer v.Close()
		assert.Same(t, w, v.weights)
		assert.Equal(t, tinyQwen3VL, v.config)
	})
}

func TestQwen3VLVisionEncoder_Encode(t *testing.T) {
	env := newCPUEnv(t)
	w, tower := loadTinyQwen3VL(t, env)
	v := NewQwen3VLVisionEncoder(env.G, tinyQwen3VL, w)
	defer v.Close()
	for name, grid := range map[string][2]int{"wide": {4, 10}, "tall, larger than the position table": {8, 6}, "one token": {2, 2}, "more rows than one attention dispatch": {18, 16}} {
		t.Run(name, func(t *testing.T) {
			img := tinyQwen3VLImage(grid[0], grid[1])
			out, err := v.Encode(img)
			require.NoError(t, err)
			defer env.G.Driver.Free(out)
			want := tower.forward(tinyQwen3VL, img)
			require.Len(t, want, img.NumTokens()*tinyQwen3VL.OutHiddenDim)
			for i, got := range downloadF32(t, env.G.Driver, out, len(want)) {
				require.InDelta(t, want[i], got, 1e-4, "value %d", i)
			}
		})
	}
	t.Run("not a patched image", func(t *testing.T) {
		img := tinyQwen3VLImage(4, 4)
		img.Patches = img.Patches[1:]
		_, err := v.Encode(img)
		assert.ErrorContains(t, err, "not a patched still image")
		_, err = v.Encode(nil)
		assert.Error(t, err)
	})
}

func TestQwen3VLVisionEncoder_build(t *testing.T) {
	t.Run("images of one size get a program", func(t *testing.T) {
		env := newCPUEnv(t)
		w, _ := loadTinyQwen3VL(t, env)
		v := NewQwen3VLVisionEncoder(env.G, tinyQwen3VL, w)
		defer v.Close()
		img := tinyQwen3VLImage(4, 4)
		c, err := v.build(img)
		require.NoError(t, err)
		defer c.Release()
		assert.NotNil(t, c.Ptr(c.Aux.(*qwen3VLAux).patches))
	})
}

func TestResizeWeights(t *testing.T) {
	t.Run("keeps the ends and interpolates between", func(t *testing.T) {
		assert.Equal(t, []float32{1, 0, 0, 0.5, 0.5, 0, 0, 1, 0, 0, 0.5, 0.5, 0, 0, 1}, resizeWeights(5, 3))
	})
	t.Run("one entry", func(t *testing.T) { assert.Equal(t, []float32{1, 0, 0}, resizeWeights(1, 3)) })
}

func TestQwen3VLVisionEncoder_Close(t *testing.T) {
	t.Run("twice, and nil", func(t *testing.T) {
		env := newCPUEnv(t)
		w, _ := loadTinyQwen3VL(t, env)
		v := NewQwen3VLVisionEncoder(env.G, tinyQwen3VL, w)
		v.Close()
		v.Close()
		assert.Nil(t, w.Blocks)
		(*Qwen3VLVisionEncoder)(nil).Close()
	})
}
