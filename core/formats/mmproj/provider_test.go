package mmproj

import (
	"errors"
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// memSource is a tiny in-memory Source (3-method interface); failing names
// make GetTensorFloat32 return an error.
type memSource struct {
	tensors map[string][]float32
	fail    map[string]bool
}

func (s *memSource) HasTensor(n string) bool { _, ok := s.tensors[n]; return ok }
func (s *memSource) TensorNames() []string {
	out := make([]string, 0, len(s.tensors))
	for n := range s.tensors {
		out = append(out, n)
	}
	return out
}
func (s *memSource) GetTensorFloat32(n string) ([]float32, error) {
	if s.fail[n] {
		return nil, errors.New("boom")
	}
	v, ok := s.tensors[n]
	if !ok {
		return nil, fmt.Errorf("missing %s", n)
	}
	return v, nil
}

// dimsMemSource additionally implements the optional dimsSource upgrade.
type dimsMemSource struct {
	memSource
	dims map[string][]uint64
}

func (s *dimsMemSource) TensorDims(n string) ([]uint64, bool) { d, ok := s.dims[n]; return d, ok }

func newMem(names ...string) *memSource {
	s := &memSource{tensors: map[string][]float32{}}
	for i, n := range names {
		s.tensors[n] = []float32{float32(i), float32(i) + 0.5}
	}
	return s
}

func TestMapping_modality(t *testing.T) {
	tests := []struct {
		name string
		m    Modality
		want Modality
	}{
		{"zero value is vision", "", VISION},
		{"vision", VISION, VISION},
		{"audio", AUDIO, AUDIO},
		{"unknown falls back to vision", Modality("x"), VISION},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, Mapping{Modality: tt.m}.modality())
		})
	}
}

func TestFile_Provider(t *testing.T) {
	metas := visionMetas()
	tensors := []tensorKV{
		f32t("v.blk.0.w", 2, 10), f32t("v.blk.1.w", 2, 20), f32t("v.patch", 2, 0),
	}
	f, err := NewFile("x", parseTestGGUF(t, metas, tensors))
	require.NoError(t, err)
	m := Mapping{
		Name:   "t",
		Global: []Rule{{Canonical: "patch", Stored: []string{"v.patch"}}},
		Block:  []Rule{{Canonical: "layers.%d.w", Stored: []string{"v.blk.%d.w"}}},
	}

	t.Run("nil file", func(t *testing.T) {
		var nf *File
		p, err := nf.Provider(m)
		assert.Nil(t, p)
		assert.ErrorContains(t, err, "nil File")
	})
	t.Run("blocks derived from file and file retained", func(t *testing.T) {
		p, err := f.Provider(m)
		require.NoError(t, err)
		assert.Same(t, f, p.File())
		assert.Equal(t, []string{"layers.0.w", "layers.1.w", "patch"}, p.TensorNames())
		got, err := p.GetTensorFloat32("layers.1.w")
		require.NoError(t, err)
		assert.Equal(t, []float32{20, 21}, got)
	})
	t.Run("explicit block count wins", func(t *testing.T) {
		m2 := m
		m2.Blocks = 1
		p, err := f.Provider(m2)
		require.NoError(t, err)
		assert.False(t, p.HasTensor("layers.1.w"))
	})
	t.Run("audio modality counts audio blocks only", func(t *testing.T) {
		m2 := m
		m2.Modality = AUDIO
		p, err := f.Provider(m2)
		require.NoError(t, err)
		assert.False(t, p.HasTensor("layers.0.w"))
	})
	t.Run("missing stored tensor propagates error", func(t *testing.T) {
		m2 := Mapping{Name: "bad", Global: []Rule{{Canonical: "c", Stored: []string{"nope"}}}}
		p, err := f.Provider(m2)
		assert.Nil(t, p)
		assert.ErrorContains(t, err, "does not contain")
	})
}

func TestNewProvider(t *testing.T) {
	t.Run("nil source", func(t *testing.T) {
		p, err := NewProvider(nil, Mapping{})
		assert.Nil(t, p)
		assert.ErrorContains(t, err, "nil Source")
	})
	t.Run("empty mapping", func(t *testing.T) {
		p, err := NewProvider(newMem("a"), Mapping{})
		require.NoError(t, err)
		assert.Empty(t, p.TensorNames())
	})
	t.Run("global rules", func(t *testing.T) {
		p, err := NewProvider(newMem("s1", "s2"), Mapping{Global: []Rule{
			{Canonical: "b", Stored: []string{"s2"}}, {Canonical: "a", Stored: []string{"s1"}}}})
		require.NoError(t, err)
		assert.Equal(t, []string{"a", "b"}, p.TensorNames(), "names are sorted")
	})
	t.Run("missing required tensor errors with mapping name", func(t *testing.T) {
		_, err := NewProvider(newMem(), Mapping{Name: "gemma4v", Global: []Rule{{Canonical: "c", Stored: []string{"s"}}}})
		assert.ErrorContains(t, err, `"gemma4v"`)
		assert.ErrorContains(t, err, `"s"`)
	})
	t.Run("missing optional tensor is skipped", func(t *testing.T) {
		p, err := NewProvider(newMem(), Mapping{Global: []Rule{{Canonical: "c", Stored: []string{"s"}, Optional: true}}})
		require.NoError(t, err)
		assert.False(t, p.HasTensor("c"))
	})
	t.Run("multi-source optional skipped when any part missing", func(t *testing.T) {
		p, err := NewProvider(newMem("s1"), Mapping{Global: []Rule{{Canonical: "c", Stored: []string{"s1", "s2"}, Optional: true}}})
		require.NoError(t, err)
		assert.False(t, p.HasTensor("c"))
	})
	t.Run("block rules expand per explicit block count", func(t *testing.T) {
		src := newMem("b.0.x", "b.1.x", "b.2.x")
		p, err := NewProvider(src, Mapping{Blocks: 3, Block: []Rule{{Canonical: "l.%d", Stored: []string{"b.%d.x"}}}})
		require.NoError(t, err)
		assert.Equal(t, []string{"l.0", "l.1", "l.2"}, p.TensorNames())
	})
	t.Run("blocks derived from source tensor names", func(t *testing.T) {
		src := newMem("v.blk.0.x", "v.blk.1.x")
		p, err := NewProvider(src, Mapping{Block: []Rule{{Canonical: "l.%d", Stored: []string{"v.blk.%d.x"}}}})
		require.NoError(t, err)
		assert.Equal(t, []string{"l.0", "l.1"}, p.TensorNames())
	})
	t.Run("missing block tensor errors", func(t *testing.T) {
		src := newMem("v.blk.0.x")
		_, err := NewProvider(src, Mapping{Blocks: 2, Block: []Rule{{Canonical: "l.%d", Stored: []string{"v.blk.%d.x"}}}})
		assert.ErrorContains(t, err, "v.blk.1.x")
	})
	t.Run("zero blocks yields only global rules", func(t *testing.T) {
		p, err := NewProvider(newMem("g"), Mapping{
			Global: []Rule{{Canonical: "g", Stored: []string{"g"}}},
			Block:  []Rule{{Canonical: "l.%d", Stored: []string{"nope.%d"}}}})
		require.NoError(t, err)
		assert.Equal(t, []string{"g"}, p.TensorNames())
	})
}

func TestProvider_HasTensor(t *testing.T) {
	p, err := NewProvider(newMem("s"), Mapping{Global: []Rule{{Canonical: "c", Stored: []string{"s"}}}})
	require.NoError(t, err)
	t.Run("canonical name present", func(t *testing.T) { assert.True(t, p.HasTensor("c")) })
	t.Run("stored name is not exposed", func(t *testing.T) { assert.False(t, p.HasTensor("s")) })
	t.Run("unknown name", func(t *testing.T) { assert.False(t, p.HasTensor("zzz")) })
	t.Run("nil receiver", func(t *testing.T) {
		var np *Provider
		assert.False(t, np.HasTensor("c"))
	})
}

func TestProvider_TensorNames(t *testing.T) {
	p, err := NewProvider(newMem("s1", "s2"), Mapping{Global: []Rule{
		{Canonical: "b", Stored: []string{"s1"}}, {Canonical: "a", Stored: []string{"s2"}}}})
	require.NoError(t, err)
	t.Run("sorted", func(t *testing.T) { assert.Equal(t, []string{"a", "b"}, p.TensorNames()) })
	t.Run("returns a copy", func(t *testing.T) {
		n := p.TensorNames()
		n[0] = "mutated"
		assert.Equal(t, []string{"a", "b"}, p.TensorNames())
	})
	t.Run("nil receiver", func(t *testing.T) {
		var np *Provider
		assert.Nil(t, np.TensorNames())
	})
}

func TestProvider_GetTensorFloat32(t *testing.T) {
	src := &dimsMemSource{
		memSource: memSource{
			tensors: map[string][]float32{"a": {1, 2}, "b": {3}, "bad": {9}},
			fail:    map[string]bool{"bad": true},
		},
		dims: map[string][]uint64{"a": {2}, "b": {1}},
	}
	var seenDims [][]uint64
	p, err := NewProvider(src, Mapping{Name: "m", Global: []Rule{
		{Canonical: "plain", Stored: []string{"a"}},
		{Canonical: "cat", Stored: []string{"a", "b"}, Transform: Concat()},
		{Canonical: "nofn", Stored: []string{"a", "b"}},
		{Canonical: "failread", Stored: []string{"bad"}},
		{Canonical: "failxf", Stored: []string{"a"}, Transform: func([][]float32, [][]uint64) ([]float32, error) {
			return nil, errors.New("xf broke")
		}},
		{Canonical: "dims", Stored: []string{"a", "b"}, Transform: func(_ [][]float32, d [][]uint64) ([]float32, error) {
			seenDims = d
			return nil, nil
		}},
	}})
	require.NoError(t, err)

	t.Run("plain rename", func(t *testing.T) {
		got, err := p.GetTensorFloat32("plain")
		require.NoError(t, err)
		assert.Equal(t, []float32{1, 2}, got)
	})
	t.Run("concat transform", func(t *testing.T) {
		got, err := p.GetTensorFloat32("cat")
		require.NoError(t, err)
		assert.Equal(t, []float32{1, 2, 3}, got)
	})
	t.Run("multiple sources without transform", func(t *testing.T) {
		_, err := p.GetTensorFloat32("nofn")
		assert.ErrorContains(t, err, "no Transform")
	})
	t.Run("unknown canonical name", func(t *testing.T) {
		_, err := p.GetTensorFloat32("zzz")
		assert.ErrorContains(t, err, "no rule for tensor")
	})
	t.Run("source read error is wrapped", func(t *testing.T) {
		_, err := p.GetTensorFloat32("failread")
		assert.ErrorContains(t, err, "boom")
		assert.ErrorContains(t, err, "reading")
	})
	t.Run("transform error is wrapped", func(t *testing.T) {
		_, err := p.GetTensorFloat32("failxf")
		assert.ErrorContains(t, err, "xf broke")
		assert.ErrorContains(t, err, "transforming")
	})
	t.Run("dims forwarded when source supports them", func(t *testing.T) {
		_, err := p.GetTensorFloat32("dims")
		require.NoError(t, err)
		assert.Equal(t, [][]uint64{{2}, {1}}, seenDims)
	})
	t.Run("dims nil when source does not support them", func(t *testing.T) {
		var got [][]uint64
		q, err := NewProvider(newMem("s"), Mapping{Global: []Rule{{Canonical: "c", Stored: []string{"s"},
			Transform: func(s [][]float32, d [][]uint64) ([]float32, error) { got = d; return s[0], nil }}}})
		require.NoError(t, err)
		_, err = q.GetTensorFloat32("c")
		require.NoError(t, err)
		require.Len(t, got, 1)
		assert.Nil(t, got[0])
	})
	t.Run("nil receiver", func(t *testing.T) {
		var np *Provider
		_, err := np.GetTensorFloat32("x")
		assert.ErrorContains(t, err, "nil Provider")
	})
}

func TestProvider_File(t *testing.T) {
	t.Run("nil receiver", func(t *testing.T) {
		var np *Provider
		assert.Nil(t, np.File())
	})
	t.Run("built from generic source has no file", func(t *testing.T) {
		p, err := NewProvider(newMem(), Mapping{})
		require.NoError(t, err)
		assert.Nil(t, p.File())
	})
	t.Run("built from file", func(t *testing.T) {
		f, err := NewFile("x", parseTestGGUF(t, visionMetas(), nil))
		require.NoError(t, err)
		p, err := f.Provider(Mapping{})
		require.NoError(t, err)
		assert.Same(t, f, p.File())
	})
}

func TestProvider_ReleasePageCache(t *testing.T) {
	t.Run("nil receiver", func(t *testing.T) {
		var np *Provider
		assert.NoError(t, np.ReleasePageCache())
	})
	t.Run("no file", func(t *testing.T) {
		p, err := NewProvider(newMem(), Mapping{})
		require.NoError(t, err)
		assert.NoError(t, p.ReleasePageCache())
	})
	t.Run("with file", func(t *testing.T) {
		f, err := NewFile("x", parseTestGGUF(t, visionMetas(), []tensorKV{f32t("v.w", 8, 0)}))
		require.NoError(t, err)
		p, err := f.Provider(Mapping{})
		require.NoError(t, err)
		assert.NoError(t, p.ReleasePageCache())
	})
}

func TestTransposeInner(t *testing.T) {
	t.Run("conv kernel permutation", func(t *testing.T) {
		const outer, c, kh, kw = 2, 2, 2, 3
		inner := c * kh * kw
		src := make([]float32, outer*inner)
		for i := range src {
			src[i] = float32(i)
		}
		got, err := TransposeInner(outer, []int{c, kh, kw}, []int{1, 2, 0})([][]float32{src}, nil)
		require.NoError(t, err)
		require.Len(t, got, outer*inner)
		for o := 0; o < outer; o++ {
			for h := 0; h < kh; h++ {
				for w := 0; w < kw; w++ {
					for ci := 0; ci < c; ci++ {
						canonical := o*inner + (h*kw+w)*c + ci
						stored := o*inner + (ci*kh+h)*kw + w
						assert.Equalf(t, src[stored], got[canonical],
							"o=%d h=%d w=%d c=%d", o, h, w, ci)
					}
				}
			}
		}
		assert.ElementsMatch(t, src, got)
	})
	t.Run("identity permutation", func(t *testing.T) {
		src := []float32{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}
		got, err := TransposeInner(2, []int{2, 3}, []int{0, 1})([][]float32{src}, nil)
		require.NoError(t, err)
		assert.Equal(t, src, got)
	})
	t.Run("2D transpose", func(t *testing.T) {
		got, err := TransposeInner(1, []int{2, 3}, []int{1, 0})([][]float32{{0, 1, 2, 3, 4, 5}}, nil)
		require.NoError(t, err)
		assert.Equal(t, []float32{0, 3, 1, 4, 2, 5}, got)
	})
	t.Run("does not modify the source", func(t *testing.T) {
		src := []float32{0, 1, 2, 3, 4, 5}
		_, err := TransposeInner(1, []int{2, 3}, []int{1, 0})([][]float32{src}, nil)
		require.NoError(t, err)
		assert.Equal(t, []float32{0, 1, 2, 3, 4, 5}, src)
	})
	t.Run("element count mismatch", func(t *testing.T) {
		_, err := TransposeInner(2, []int{3, 4}, []int{1, 0})([][]float32{make([]float32, 5)}, nil)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "expected outer=2")
	})
	t.Run("exactly one source required", func(t *testing.T) {
		fn := TransposeInner(2, []int{3, 4}, []int{1, 0})
		_, err := fn([][]float32{make([]float32, 24), make([]float32, 24)}, nil)
		assert.ErrorContains(t, err, "expected 1 source")
		_, err = fn(nil, nil)
		assert.ErrorContains(t, err, "expected 1 source")
	})
	t.Run("out-of-range permutation entry", func(t *testing.T) {
		_, err := TransposeInner(1, []int{2, 2}, []int{0, 5})([][]float32{make([]float32, 4)}, nil)
		assert.ErrorContains(t, err, "out of range")
	})
	t.Run("negative permutation entry", func(t *testing.T) {
		_, err := TransposeInner(1, []int{2, 2}, []int{0, -1})([][]float32{make([]float32, 4)}, nil)
		assert.ErrorContains(t, err, "out of range")
	})
	t.Run("permutation length mismatch", func(t *testing.T) {
		_, err := TransposeInner(1, []int{2, 2}, []int{0})([][]float32{make([]float32, 4)}, nil)
		assert.ErrorContains(t, err, "permutation")
	})
}

func TestConcat(t *testing.T) {
	t.Run("several sources", func(t *testing.T) {
		got, err := Concat()([][]float32{{1, 2}, {3}, {4, 5, 6}}, nil)
		require.NoError(t, err)
		assert.Equal(t, []float32{1, 2, 3, 4, 5, 6}, got)
	})
	t.Run("no sources", func(t *testing.T) {
		got, err := Concat()(nil, nil)
		require.NoError(t, err)
		assert.Empty(t, got)
	})
	t.Run("empty parts", func(t *testing.T) {
		got, err := Concat()([][]float32{{}, {7}, nil}, nil)
		require.NoError(t, err)
		assert.Equal(t, []float32{7}, got)
	})
	t.Run("does not alias inputs", func(t *testing.T) {
		in := []float32{1, 2}
		got, err := Concat()([][]float32{in}, nil)
		require.NoError(t, err)
		got[0] = 99
		assert.Equal(t, float32(1), in[0])
	})
}

func Test_countBlocks(t *testing.T) {
	src := newMem("v.blk.0.a", "v.blk.3.a", "v.blk.x.a", "v.blk.5", "a.blk.1.a", "v.other.9.a", "v.blk..a")
	t.Run("vision highest index plus one", func(t *testing.T) { assert.Equal(t, 4, countBlocks(src, VISION)) })
	t.Run("audio prefix", func(t *testing.T) { assert.Equal(t, 2, countBlocks(src, AUDIO)) })
	t.Run("no block tensors", func(t *testing.T) { assert.Equal(t, 0, countBlocks(newMem("v.w"), VISION)) })
	t.Run("empty source", func(t *testing.T) { assert.Equal(t, 0, countBlocks(newMem(), VISION)) })
}

func TestProvider_GetRawTensor(t *testing.T) {
	r := parseTestGGUF(t, nil, []tensorKV{
		{name: "w.q", dims: []uint64{4, 2}, data: []float32{1, 2, 3, 4, 5, 6, 7, 8}},
		{name: "w.k", dims: []uint64{4, 2}, data: []float32{9, 10, 11, 12, 13, 14, 15, 16}},
		{name: "w.v", dims: []uint64{4, 2}, data: []float32{17, 18, 19, 20, 21, 22, 23, 24}},
		{name: "one", dims: []uint64{4, 2}, data: []float32{1, 1, 1, 1, 2, 2, 2, 2}},
	})
	p, err := NewProvider(r, Mapping{Name: "t", Blocks: 1, Global: []Rule{
		{Canonical: "rename", Stored: []string{"one"}},
		{Canonical: "qkv", Stored: []string{"w.q", "w.k", "w.v"}, Transform: Concat(), RawConcat: true},
		{Canonical: "qkv.nonraw", Stored: []string{"w.q", "w.k"}, Transform: Concat()},
	}})
	require.NoError(t, err)

	t.Run("a pure rename returns the stored bytes", func(t *testing.T) {
		ti, rowMajor, ok := p.GetRawTensor("rename")
		require.True(t, ok)
		assert.False(t, rowMajor, "GGUF dimensions are innermost first")
		assert.Equal(t, []uint64{4, 2}, ti.Dims)
		assert.Len(t, ti.Data, 8*4)
	})
	t.Run("a RawConcat rule joins the sources row-wise", func(t *testing.T) {
		ti, _, ok := p.GetRawTensor("qkv")
		require.True(t, ok)
		assert.Equal(t, []uint64{4, 6}, ti.Dims)
		assert.Len(t, ti.Data, 24*4)
		want, err := p.GetTensorFloat32("qkv")
		require.NoError(t, err)
		assert.Equal(t, 24, len(want))
	})
	t.Run("a transform without RawConcat and unknown names have no raw form", func(t *testing.T) {
		_, _, ok := p.GetRawTensor("qkv.nonraw")
		assert.False(t, ok)
		_, _, ok = p.GetRawTensor("nope")
		assert.False(t, ok)
	})
	t.Run("a source that is not a GGUF reader has no raw form", func(t *testing.T) {
		pm, err := NewProvider(newMem("a"), Mapping{Name: "m", Global: []Rule{{Canonical: "a", Stored: []string{"a"}}}})
		require.NoError(t, err)
		_, _, ok := pm.GetRawTensor("a")
		assert.False(t, ok)
	})
}
