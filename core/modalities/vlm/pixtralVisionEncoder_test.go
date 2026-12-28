package vlm

import (
	"fmt"
	"math"
	"testing"

	"github.com/siherrmann/gpuer"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	mediaimage "github.com/siherrmann/modelrunner/core/media/image"
)

func newTinyPixtral(t *testing.T, g *gpuer.Gpuer) (*PixtralVisionEncoder, pixtralTower) {
	t.Helper()
	f, tower := writePixtral(t)
	w, err := LoadPixtralVisionWeights(g, tinyPixtral, f.Reader())
	require.NoError(t, err)
	v := NewPixtralVisionEncoder(g, tinyPixtral, w)
	t.Cleanup(v.Close)
	return v, tower
}

func (w pixtralTower) linear(name string, x []float64) []float64 {
	m := w[name+".weight"]
	y := make([]float64, len(m)/len(x))
	for i := range y {
		for j, v := range x {
			y[i] += v * float64(m[i*len(x)+j])
		}
	}
	return y
}

func (w pixtralTower) norm(name string, x []float64) []float64 {
	sum, y := 0.0, make([]float64, len(x))
	for _, v := range x {
		sum += v * v / float64(len(x))
	}
	for i, v := range x {
		y[i] = v / math.Sqrt(sum+float64(tinyPixtral.Eps)) * float64(w[name+".weight"][i])
	}
	return y
}

// forward is the tower in float64, written from the graph of the reference implementation. It shares no code with the encoder.
func (w pixtralTower) forward(img *mediaimage.PatchedImage) (out []float64) {
	d, heads := tinyPixtral.EmbeddingDim, tinyPixtral.NumHeads
	hd, n := d/heads, img.GridH*img.GridW
	x, ys, xs := make([][]float64, n), make([]int, n), make([]int, n)
	for i := range x {
		block, inside := i/4, i%4
		ys[i], xs[i] = block/(img.GridW/2)*2+inside/2, block%(img.GridW/2)*2+inside%2
		patch := make([]float64, img.PatchDim)
		for j := range patch {
			patch[j] = float64(img.Patches[i*img.PatchDim+j])
		}
		x[i] = w.norm("v.pre_ln", w.linear("v.patch_embd", patch))
	}
	rotate := func(v []float64, y, x int) {
		for head := range heads {
			for pair := range hd / 2 {
				angle := float64(y) * math.Pow(10000, -float64(4*pair)/float64(hd))
				if pair >= hd/4 {
					angle = float64(x) * math.Pow(10000, -float64(4*(pair-hd/4)+2)/float64(hd))
				}
				turned := complex(v[head*hd+2*pair], v[head*hd+2*pair+1]) * complex(math.Cos(angle), math.Sin(angle))
				v[head*hd+2*pair], v[head*hd+2*pair+1] = real(turned), imag(turned)
			}
		}
	}
	for l := range tinyPixtral.Depth {
		p := fmt.Sprintf("v.blk.%d.", l)
		q, k, val := make([][]float64, n), make([][]float64, n), make([][]float64, n)
		for i := range x {
			y := w.norm(p+"ln1", x[i])
			q[i], k[i], val[i] = w.linear(p+"attn_q", y), w.linear(p+"attn_k", y), w.linear(p+"attn_v", y)
			rotate(q[i], ys[i], xs[i])
			rotate(k[i], ys[i], xs[i])
		}
		for i := range x {
			att := make([]float64, d)
			for head := range heads {
				var sum float64
				for j := range x {
					var dot float64
					for c := head * hd; c < (head+1)*hd; c++ {
						dot += q[i][c] * k[j][c]
					}
					e := math.Exp(dot / math.Sqrt(float64(hd)))
					sum += e
					for c := head * hd; c < (head+1)*hd; c++ {
						att[c] += e * val[j][c]
					}
				}
				for c := head * hd; c < (head+1)*hd; c++ {
					att[c] /= sum
				}
			}
			for c, v := range w.linear(p+"attn_out", att) {
				x[i][c] += v
			}
			y := w.norm(p+"ln2", x[i])
			gate, up := w.linear(p+"ffn_gate", y), w.linear(p+"ffn_up", y)
			for c, g := range gate {
				up[c] *= g / (1 + math.Exp(-g))
			}
			for c, v := range w.linear(p+"ffn_down", up) {
				x[i][c] += v
			}
		}
	}
	for block := range n / 4 {
		if block > 0 && block%(img.GridW/2) == 0 {
			for _, v := range w["v.token_embd.img_break"] {
				out = append(out, float64(v))
			}
		}
		wide := make([]float64, 4*d)
		for inside := range 4 {
			for c, v := range w.norm("mm.input_norm", x[4*block+inside]) {
				wide[4*c+inside] = v
			}
		}
		y := w.linear("mm.1", w.linear("mm.patch_merger", wide))
		for c, v := range y {
			y[c] = 0.5 * v * (1 + math.Erf(v/math.Sqrt2))
		}
		out = append(out, w.linear("mm.2", y)...)
	}
	return out
}

func tinyPixtralImage(gridH, gridW int) *mediaimage.PatchedImage {
	return &mediaimage.PatchedImage{Patches: detVals(gridH*gridW*12, 5), PatchDim: 12, GridT: 1, GridH: gridH, GridW: gridW, MergeSize: 2}
}

func TestNewPixtralVisionEncoder(t *testing.T) {
	t.Run("keeps what it is given", func(t *testing.T) {
		v, _ := newTinyPixtral(t, newCPUEnv(t).G)
		assert.Equal(t, tinyPixtral, v.config)
		assert.Len(t, v.weights.Blocks, 2)
	})
}

func TestPixtralRows(t *testing.T) {
	t.Run("a break after every line but the last", func(t *testing.T) {
		assert.Equal(t, 1, pixtralRows(2, 2, 2))
		assert.Equal(t, 5, pixtralRows(2, 10, 2))
		assert.Equal(t, 3*5+2, pixtralRows(6, 10, 2))
	})
}

func TestPixtralVisionEncoder_Encode(t *testing.T) {
	for platform, id := range map[string]gpuer.Platform{"cpu": gpuer.PLATFORM_CPU, "auto": gpuer.PLATFORM_AUTO} {
		g, err := gpuer.New(id)
		require.NoError(t, err)
		defer g.Close()
		v, tower := newTinyPixtral(t, g)
		for name, grid := range map[string][2]int{"wide": {4, 10}, "tall": {8, 6}, "one token": {2, 2}, "more rows than one attention dispatch": {18, 16}} {
			t.Run(platform+" "+name, func(t *testing.T) {
				img := tinyPixtralImage(grid[0], grid[1])
				out, err := v.Encode(img)
				require.NoError(t, err)
				defer g.Driver.Free(out)
				want := tower.forward(img)
				require.Len(t, want, pixtralRows(grid[0], grid[1], 2)*tinyPixtral.OutHiddenDim)
				for i, got := range downloadF32(t, g.Driver, out, len(want)) {
					require.InDelta(t, want[i], got, 2e-3, "value %d", i)
				}
			})
		}
		t.Run(platform+" not a patched image", func(t *testing.T) {
			img := tinyPixtralImage(4, 4)
			img.Patches = img.Patches[1:]
			_, err := v.Encode(img)
			assert.ErrorContains(t, err, "not a patched still image")
			_, err = v.Encode(nil)
			assert.Error(t, err)
		})
	}
}

func TestPixtralVisionEncoder_build(t *testing.T) {
	t.Run("images of one size get a program", func(t *testing.T) {
		v, _ := newTinyPixtral(t, newCPUEnv(t).G)
		c, err := v.build(tinyPixtralImage(4, 4))
		require.NoError(t, err)
		defer c.Release()
		assert.NotNil(t, c.Ptr(c.Aux.(*pixtralAux).patches))
	})
}

func TestPixtralVisionEncoder_Close(t *testing.T) {
	t.Run("twice, and nil", func(t *testing.T) {
		v, _ := newTinyPixtral(t, newCPUEnv(t).G)
		v.Close()
		v.Close()
		assert.Nil(t, v.weights.Blocks)
		(*PixtralVisionEncoder)(nil).Close()
	})
}
