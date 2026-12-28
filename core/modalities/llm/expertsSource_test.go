package llm

import (
	"errors"
	"fmt"
	"math"
	"os"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
)

// flintSource is the tiny Flint checkpoint as a file and its experts.
func flintSource(t *testing.T) (*stackSource, *gguf.Reader) {
	t.Helper()
	path, _ := writeTinyFlintGGUF(t, 5)
	r, err := gguf.ParseFile(path)
	require.NoError(t, err)
	t.Cleanup(func() { _ = r.Close() })
	c, err := newStackSource(gguf.NewGGUFExtractor(r), tfLayers, 16, false)
	require.NoError(t, err)
	t.Cleanup(c.close)
	return c, r
}

func TestExpertLayout_typeOf(t *testing.T) {
	t.Run("of the part a matrix is in", func(t *testing.T) {
		y := expertLayout{parts: []expertPart{{first: 0, count: 2, typ: 8}, {first: 2, count: 1, typ: 14}}}
		assert.Equal(t, []uint32{8, 8, 14}, []uint32{y.typeOf(0), y.typeOf(1), y.typeOf(2)})
		assert.Zero(t, expertLayout{}.typeOf(0))
	})
}

func TestExpertLayout_values(t *testing.T) {
	t.Run("a matrix, two of them, and an up matrix in halves", func(t *testing.T) {
		assert.Equal(t, 128, expertLayout{hidden: 32, ff: 4}.values(expertPart{first: 2, count: 1}))
		assert.Equal(t, 256, expertLayout{hidden: 32, ff: 4}.values(expertPart{first: 0, count: 2}))
		assert.Equal(t, 128, expertLayout{hidden: 32, ff: 4, gateless: true}.values(expertPart{first: 0, count: 2}))
	})
}

func TestNewExpertSource(t *testing.T) {
	t.Run("tier units", func(t *testing.T) {
		src, err := newExpertSource(tierCheckpoint{}, expertConfig(4, 512, 512))
		require.NoError(t, err)
		assert.IsType(t, &tierSource{}, src)
	})
	t.Run("a tensor per matrix", func(t *testing.T) {
		f := newFakeQwen4Checkpoint()
		src, err := newExpertSource(f, f.cfg)
		require.NoError(t, err)
		assert.IsType(t, &tensorSource{}, src)
	})
	t.Run("stacks", func(t *testing.T) {
		cfg := expertConfig(2, 32, 32)
		src, err := newExpertSource(stackedExperts(t, cfg, 3, 3), cfg)
		require.NoError(t, err)
		require.IsType(t, &stackSource{}, src)
		assert.False(t, src.(*stackSource).gateless)
	})
	t.Run("stacks without gates", func(t *testing.T) {
		cfg := expertConfig(2, 32, 32)
		cfg.NemoChonk = &formats.NemoChonk{}
		src, err := newExpertSource(extractorMock(t, cfg, nil), cfg)
		require.NoError(t, err)
		assert.True(t, src.(*stackSource).gateless)
	})
}

func TestNewStackSource(t *testing.T) {
	t.Run("a file", func(t *testing.T) {
		c, _ := flintSource(t)
		assert.NotEmpty(t, c.files)
		assert.Nil(t, c.stacks[0], "a dense layer")
		assert.Len(t, c.stacks[1], 3)
	})
	t.Run("a checkpoint in memory", func(t *testing.T) {
		path, _ := writeTinyFlintGGUF(t, 5)
		raw, err := os.ReadFile(path)
		require.NoError(t, err)
		r, err := gguf.ParseBytes(raw)
		require.NoError(t, err)
		c, err := newStackSource(gguf.NewGGUFExtractor(r), tfLayers, 16, false)
		require.NoError(t, err)
		assert.Nil(t, c.reader)
		_, err = c.layout(1)
		assert.NoError(t, err)
	})
}

func TestExpertStacks(t *testing.T) {
	info := func(dims ...uint64) formats.TensorInfo { return formats.TensorInfo{Dims: dims} }
	gate, up, down := "blk.1.ffn_gate_exps.weight", "blk.1.ffn_up_exps.weight", "blk.1.ffn_down_exps.weight"
	fused := "blk.1.ffn_gate_up_exps.weight"
	for name, c := range map[string]struct {
		tensors  map[string]formats.TensorInfo
		gateless bool
		want     [][2]int // first matrix and count of every stack
	}{
		"three stacks":            {map[string]formats.TensorInfo{gate: info(8, 4, 2), up: info(8, 4, 2), down: info(4, 8, 2)}, false, [][2]int{{0, 1}, {1, 1}, {2, 1}}},
		"gate and up in one":      {map[string]formats.TensorInfo{fused: info(8, 8, 2), down: info(4, 8, 2)}, false, [][2]int{{0, 2}, {2, 1}}},
		"no gate":                 {map[string]formats.TensorInfo{up: info(8, 4, 2), down: info(4, 8, 2)}, true, [][2]int{{0, 2}, {2, 1}}},
		"the gate is missing":     {map[string]formats.TensorInfo{up: info(8, 4, 2), down: info(4, 8, 2)}, false, nil},
		"down is missing":         {map[string]formats.TensorInfo{gate: info(8, 4, 2), up: info(8, 4, 2)}, false, nil},
		"down of the merged form": {map[string]formats.TensorInfo{fused: info(8, 8, 2)}, false, nil},
		"a stack that is none":    {map[string]formats.TensorInfo{fused: info(8, 8), down: info(4, 8, 2)}, false, nil},
	} {
		t.Run(name, func(t *testing.T) {
			var got [][2]int
			for _, s := range expertStacks(extractorMock(t, formats.ModelConfig{}, c.tensors), 1, 2, c.gateless) {
				got = append(got, [2]int{s.first, s.count})
			}
			assert.Equal(t, c.want, got)
		})
	}
}

func TestStackSource_layout(t *testing.T) {
	const E, H, F = 4, 64, 32
	source := func(t *testing.T, gateless bool, change func(map[string]formats.TensorInfo), tensors ...formats.TensorInfo) *stackSource {
		m := map[string]formats.TensorInfo{}
		for _, x := range tensors {
			m[x.Name] = x
		}
		if change != nil {
			change(m)
		}
		c, err := newStackSource(extractorMock(t, formats.ModelConfig{}, m), 1, E, gateless)
		require.NoError(t, err)
		return c
	}
	gate := expertTensor(t, "blk.0.ffn_gate_exps.weight", 3, H, F, E)
	up := expertTensor(t, "blk.0.ffn_up_exps.weight", 3, H, F, E)
	down := expertTensor(t, "blk.0.ffn_down_exps.weight", 8, F, H, E)
	fused := expertTensor(t, "blk.0.ffn_gate_up_exps.weight", 3, H, 2*F, E)
	mat, dn := int64(H*F/32*20), int64(H*F/32*34)

	t.Run("three stacks", func(t *testing.T) {
		y, err := source(t, false, nil, gate, up, down).layout(0)
		require.NoError(t, err)
		assert.Equal(t, expertLayout{parts: []expertPart{{0, 1, 3, mat}, {1, 1, 3, mat}, {2, 1, 8, dn}}, hidden: H, ff: F}, y)
	})
	t.Run("gate and up in one", func(t *testing.T) {
		y, err := source(t, false, nil, fused, down).layout(0)
		require.NoError(t, err)
		assert.Equal(t, expertLayout{parts: []expertPart{{0, 2, 3, 2 * mat}, {2, 1, 8, dn}}, hidden: H, ff: F}, y)
	})
	t.Run("no gate", func(t *testing.T) {
		y, err := source(t, true, nil, up, down).layout(0)
		require.NoError(t, err)
		assert.Equal(t, expertLayout{parts: []expertPart{{0, 2, 3, mat}, {2, 1, 8, dn}}, hidden: H, ff: F, gateless: true}, y)
	})
	t.Run("no experts", func(t *testing.T) {
		_, err := source(t, false, nil).layout(0)
		assert.ErrorContains(t, err, "missing")
	})
	for name, change := range map[string]func(x *formats.TensorInfo){
		"another width":           func(x *formats.TensorInfo) { x.Dims = []uint64{H / 2, F, E} },
		"other rows":              func(x *formats.TensorInfo) { x.Dims = []uint64{H, F + 1, E} },
		"another number":          func(x *formats.TensorInfo) { x.Dims = []uint64{H, F, E + 1} },
		"another type":            func(x *formats.TensorInfo) { x.Type = 2 },
		"bytes that do not split": func(x *formats.TensorInfo) { x.SizeInBytes-- },
		"a cut tensor":            func(x *formats.TensorInfo) { x.Data = x.Data[:10] },
	} {
		t.Run(name, func(t *testing.T) {
			c := source(t, false, func(m map[string]formats.TensorInfo) {
				x := m[up.Name]
				change(&x)
				m[up.Name] = x
			}, gate, up, down)
			_, err := c.layout(0)
			assert.Error(t, err)
		})
	}
}

func TestStackSource_batch(t *testing.T) {
	file, r := flintSource(t)
	t.Run("a few experts at a time from a file, the same bytes as in the tensor", func(t *testing.T) {
		for part, s := range file.stacks[1] {
			var got, bounce []byte
			for first := 0; first < 16; {
				b, err := file.batch(1, part, first, 16-first, &bounce)
				require.NoError(t, err)
				require.LessOrEqual(t, len(b), expertBatch*int(s.size))
				got, first = append(got, b...), first+len(b)/int(s.size)
			}
			want := make([]byte, len(got))
			_, err := r.ReadTensorAt(s.name, 0, want)
			require.NoError(t, err)
			assert.Equal(t, want, got)
		}
	})
	t.Run("everything at once from memory", func(t *testing.T) {
		cfg := expertConfig(4, 32, 32)
		c, err := newStackSource(stackedExperts(t, cfg, 3, 3), 3, 4, false)
		require.NoError(t, err)
		b, err := c.batch(1, 2, 1, 3, nil)
		require.NoError(t, err)
		assert.Equal(t, c.stacks[1][2].info.Data[c.stacks[1][2].size:], b)
	})
}

func TestStackSource_load(t *testing.T) {
	c, r := flintSource(t)
	t.Run("one expert, for any worker", func(t *testing.T) {
		s := c.stacks[2][1]
		want, got := make([]byte, s.size), make([]byte, s.size)
		_, err := r.ReadTensorAt(s.name, 5*s.size, want)
		require.NoError(t, err)
		require.NoError(t, c.load(1000, 2, 1, 5, got))
		assert.Equal(t, want, got)
	})
	t.Run("past the end of the file", func(t *testing.T) {
		assert.Error(t, c.load(0, 2, 1, 1<<30, make([]byte, c.stacks[2][1].size)))
	})
}

func TestStackSource_position(t *testing.T) {
	t.Run("in a file, and in memory", func(t *testing.T) {
		c, _ := flintSource(t)
		assert.Less(t, c.position(1), c.position(2))
		assert.Equal(t, int64(2), (&stackSource{}).position(2))
	})
}

func TestStackSource_close(t *testing.T) {
	t.Run("twice", func(t *testing.T) {
		c, _ := flintSource(t)
		f := c.files[0]
		c.close()
		c.close()
		assert.Error(t, f.Close(), "closed already")
	})
}

func TestQwen4ExpertName(t *testing.T) {
	t.Run("the checkpoint name of the projection", func(t *testing.T) {
		assert.Equal(t, "model.language_model.layers.3.mlp.experts.7.up_proj.weight", qwen4ExpertName(3, 7, "up_proj"))
	})
}

// fp8Experts is a source of FP8 experts with block scales: 2 experts of 128 rows of 256 values.
func fp8Experts(t *testing.T) (*tensorSource, map[string]formats.TensorInfo) {
	t.Helper()
	const H, F = 256, 128
	tensors := map[string]formats.TensorInfo{}
	for e := range 2 {
		for i, p := range expertProjections {
			rows, cols := F, H
			if i == 2 {
				rows, cols = H, F
			}
			data := make([]byte, rows*cols)
			for j := range data {
				data[j] = byte((j*31 + e*7 + i) % 0x70)
			}
			name := qwen4ExpertName(0, e, p)
			tensors[name] = formats.TensorInfo{Name: name, Type: safetensors.TYPE_F_8_E_4_M_3, Dims: []uint64{uint64(rows), uint64(cols)}, Data: data}
			tensors[name+"_scale_inv"] = formats.TensorInfo{Name: name + "_scale_inv", Type: safetensors.TYPE_F_32,
				Dims: []uint64{uint64(rows / 128), uint64(cols / 128)}, Data: sliceAsBytes([]float32{0.5 + float32(e), 0.25})}
		}
	}
	return &tensorSource{ex: extractorMock(t, formats.ModelConfig{}, tensors), name: qwen4ExpertName, experts: 2, hidden: H, ff: F}, tensors
}

func TestTensorSource_layout(t *testing.T) {
	const n = 256 * 128
	t.Run("FP8 with block scales stays FP8", func(t *testing.T) {
		c, _ := fp8Experts(t)
		y, err := c.layout(0)
		require.NoError(t, err)
		size := int64(n / 128 * 132)
		assert.Equal(t, expertLayout{parts: []expertPart{{0, 1, formats.TYPE_FP_8_B, size}, {1, 1, formats.TYPE_FP_8_B, size}, {2, 1, formats.TYPE_FP_8_B, size}}, hidden: 256, ff: 128}, y)
	})
	t.Run("bfloat16 stays, everything else becomes fp32", func(t *testing.T) {
		c, tensors := fp8Experts(t)
		for name, x := range tensors {
			x.Type = safetensors.TYPE_BF_16
			tensors[name] = x
		}
		y, err := c.layout(0)
		require.NoError(t, err)
		assert.Equal(t, expertPart{0, 1, 30, 2 * n}, y.parts[0])
		f := newFakeQwen4Checkpoint()
		y, err = (&tensorSource{ex: f, name: qwen4ExpertName, experts: 2, hidden: 32, ff: 32}).layout(0)
		require.NoError(t, err)
		assert.Equal(t, expertPart{0, 1, 0, 4 * 32 * 32}, y.parts[0])
	})
	t.Run("the last expert is missing", func(t *testing.T) {
		c, tensors := fp8Experts(t)
		delete(tensors, qwen4ExpertName(0, 1, "down_proj"))
		_, err := c.layout(0)
		assert.ErrorContains(t, err, "missing")
	})
	t.Run("gate and up of different types", func(t *testing.T) {
		c, tensors := fp8Experts(t)
		x := tensors[qwen4ExpertName(0, 0, "up_proj")]
		x.Type = safetensors.TYPE_BF_16
		tensors[x.Name] = x
		_, err := c.layout(0)
		assert.Error(t, err)
	})
}

func TestTensorSource_batch(t *testing.T) {
	t.Run("expert after expert", func(t *testing.T) {
		c, _ := fp8Experts(t)
		var bounce []byte
		got, err := c.batch(0, 1, 0, 2, &bounce)
		require.NoError(t, err)
		one := make([]byte, len(got)/2)
		require.NoError(t, c.load(0, 0, 1, 1, one))
		assert.Equal(t, one, got[len(one):])
	})
}

func TestTensorSource_load(t *testing.T) {
	const n = 256 * 128
	c, tensors := fp8Experts(t)
	name := qwen4ExpertName(0, 1, "down_proj")
	t.Run("FP8 has the values that qwen4Read gives", func(t *testing.T) {
		packed, got := make([]byte, n/128*132), make([]float32, n)
		require.NoError(t, c.load(0, 0, 2, 1, packed))
		require.NoError(t, formats.DequantizeFP8BToF32Bytes(packed, sliceAsBytes(got)))
		want, err := qwen4Read(c.ex, name, n)
		require.NoError(t, err)
		assert.Equal(t, want, got)
	})
	t.Run("fp32", func(t *testing.T) {
		got := make([]float32, n)
		require.NoError(t, c.load(0, 0, 2, 1, sliceAsBytes(got)))
		want, err := qwen4Read(c.ex, name, n)
		require.NoError(t, err)
		assert.Equal(t, want, got)
	})
	t.Run("an expert in another format than the first", func(t *testing.T) {
		assert.ErrorContains(t, c.load(0, 0, 2, 1, make([]byte, 2*n)), "not bfloat16")
		delete(tensors, name+"_scale_inv")
		assert.ErrorContains(t, c.load(0, 0, 2, 1, make([]byte, n/128*132)), "not FP8")
	})
	t.Run("bfloat16", func(t *testing.T) {
		data := make([]byte, 2*n)
		data[9] = 3
		tensors[name] = formats.TensorInfo{Name: name, Type: safetensors.TYPE_BF_16, Dims: []uint64{256, 128}, Data: data}
		got := make([]byte, 2*n)
		require.NoError(t, c.load(0, 0, 2, 1, got))
		assert.Equal(t, data, got)
	})
	t.Run("a missing expert", func(t *testing.T) { assert.ErrorContains(t, c.load(0, 0, 2, 9, make([]byte, 4*n)), "missing") })
}

func TestTensorSource_position(t *testing.T) {
	t.Run("the order of the layers", func(t *testing.T) { assert.Equal(t, int64(4), (&tensorSource{}).position(4)) })
}

func TestTensorSource_close(t *testing.T) {
	t.Run("the checkpoint belongs to the caller", func(t *testing.T) { assert.NotPanics(t, (&tensorSource{}).close) })
}

// tierCheckpoint has experts of 512 rows of 512 values in alternating tier formats, their bytes telling expert and matrix.
type tierCheckpoint struct {
	formats.LayerWeightExtractor
	err  error
	drop int // bytes missing from every gate
}

func (tierCheckpoint) Tiered() bool { return true }

func (c tierCheckpoint) Expert(l, e int) (gguf.Qwen4ExpExpert, error) {
	gu, dn := backend.MoETierFormats[e%2], backend.MoETierFormats[(e/2)%2]
	guBytes, _ := backend.MoETierMatBytes(gu, 512, 512)
	dnBytes, _ := backend.MoETierMatBytes(dn, 512, 512)
	fill := func(n int64, m int) []byte { return expertBytes(n, 1+l*32+e*4+m) }
	return gguf.Qwen4ExpExpert{GateUpType: uint32(gu), DownType: uint32(dn), Gate: fill(guBytes-int64(c.drop), 0), Up: fill(guBytes, 1), Down: fill(dnBytes, 2)}, c.err
}

func TestTierSource_layout(t *testing.T) {
	t.Run("one part, as large as the largest unit", func(t *testing.T) {
		y, err := (&tierSource{hidden: 512, ff: 512}).layout(1)
		require.NoError(t, err)
		_, unit, err := tierGeometry(512, 512)
		require.NoError(t, err)
		assert.Equal(t, []expertPart{{0, 3, expertTierType, unit}}, y.parts)
	})
	t.Run("rows that are no whole blocks", func(t *testing.T) {
		_, err := (&tierSource{hidden: 100, ff: 512}).layout(1)
		assert.Error(t, err)
	})
}

func TestTierSource_batch(t *testing.T) {
	t.Run("unit after unit", func(t *testing.T) {
		c := &tierSource{units: tierCheckpoint{}, experts: 4, hidden: 512, ff: 512}
		var bounce []byte
		got, err := c.batch(1, 0, 1, 3, &bounce)
		require.NoError(t, err)
		unit := make([]byte, len(got)/3)
		require.NoError(t, c.load(0, 1, 0, 3, unit))
		assert.Equal(t, unit, got[2*len(unit):])
	})
}

func TestTierSource_load(t *testing.T) {
	_, unit, err := tierGeometry(512, 512)
	require.NoError(t, err)
	t.Run("header, matrices, and nothing behind them", func(t *testing.T) {
		for e := range 4 {
			x, _ := tierCheckpoint{}.Expert(1, e)
			dst := expertBytes(unit, 255)
			require.NoError(t, (&tierSource{units: tierCheckpoint{}, hidden: 512, ff: 512}).load(0, 1, 0, e, dst))
			header, size, err := backend.MoETierUnit(backend.QuantType(x.GateUpType), backend.QuantType(x.DownType), 512, 512)
			require.NoError(t, err)
			want := append(append(append(header[:], x.Gate...), x.Up...), x.Down...)
			require.Len(t, want, int(size))
			assert.Equal(t, append(want, make([]byte, unit-size)...), dst)
		}
	})
	for name, c := range map[string]tierCheckpoint{"a checkpoint that fails": {err: errors.New("boom")}, "a cut matrix": {drop: 1}} {
		t.Run(name, func(t *testing.T) {
			assert.Error(t, (&tierSource{units: c, hidden: 512, ff: 512}).load(0, 1, 0, 0, make([]byte, unit)))
		})
	}
	t.Run("a unit that is too small", func(t *testing.T) {
		assert.Error(t, (&tierSource{units: tierCheckpoint{}, hidden: 512, ff: 512}).load(0, 1, 0, 3, make([]byte, unit-1)))
	})
}

func TestTierSource_position(t *testing.T) {
	t.Run("the order of the layers", func(t *testing.T) { assert.Equal(t, int64(4), (&tierSource{}).position(4)) })
}

func TestTierSource_close(t *testing.T) {
	t.Run("the checkpoint belongs to the caller", func(t *testing.T) { assert.NotPanics(t, (&tierSource{}).close) })
}

func TestLoadExperts(t *testing.T) {
	t.Run("an expert that cannot be read is named", func(t *testing.T) {
		c, tensors := fp8Experts(t)
		x := tensors[qwen4ExpertName(0, 1, "gate_proj")]
		x.Type = safetensors.TYPE_BF_16
		tensors[x.Name] = x
		var bounce []byte
		_, err := loadExperts(c, 0, 0, 0, 2, &bounce)
		assert.ErrorContains(t, err, "expert 1")
	})
	t.Run("a layer without experts", func(t *testing.T) {
		c, _ := fp8Experts(t)
		_, err := loadExperts(c, 7, 0, 0, 2, new([]byte))
		assert.ErrorContains(t, err, "missing")
	})
}

// FuzzStackSource_layout: whatever a file says about its expert tensors, the shape is refused or every expert can be read and converted.
func FuzzStackSource_layout(f *testing.F) {
	f.Add(uint64(32), uint64(32), uint64(2), uint32(3), uint64(1280), uint16(1280), false)
	f.Add(uint64(32), uint64(32), uint64(2), uint32(0), uint64(8192), uint16(8192), true)
	f.Add(uint64(0), uint64(math.MaxUint64), uint64(2), uint32(39), uint64(math.MaxUint64), uint16(0), false)
	f.Fuzz(func(t *testing.T, width, rows, experts uint64, typ uint32, size uint64, have uint16, gateless bool) {
		tensors := map[string]formats.TensorInfo{}
		for _, role := range []string{"gate", "up", "down"} {
			name := fmt.Sprintf("blk.0.ffn_%s_exps.weight", role)
			dims := []uint64{width, rows, experts}
			if role == "down" {
				dims[0], dims[1] = rows, width
			}
			tensors[name] = formats.TensorInfo{Name: name, Type: typ, Dims: dims, Data: make([]byte, have), SizeInBytes: size}
		}
		c, err := newStackSource(extractorMock(t, formats.ModelConfig{}, tensors), 1, 2, gateless)
		require.NoError(t, err)
		kernels := newExpertFormats(backend.MoEAllCaps())
		geometry, stored, err := kernels.units(c, []bool{true})
		if err != nil {
			return
		}
		s := &expertStore{experts: 2, source: c, geometry: geometry, stored: stored}
		unit := geometry[0].unitBytes()
		require.Positive(t, unit)
		require.Less(t, unit, int64(1<<24))
		_ = s.fillLayer(0, expertSlab{unit: unit, host: make([]byte, 2*unit)}, new([]byte)) // an error or not, but no panic
	})
}
