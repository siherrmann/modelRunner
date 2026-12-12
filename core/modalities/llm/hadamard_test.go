package llm

import (
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/backend/mocks"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/graph/blocks"
)

// hadamardMeta is the metadata of a small, valid Hadamard-folded checkpoint:
// block 4, one sign vector of width 8 and one of width 16.
func hadamardMeta() map[string]any {
	signs := make([]int32, 24)
	for i := range signs {
		signs[i] = 1
		if i%3 == 0 {
			signs[i] = -1
		}
	}
	return map[string]any{
		"general.architecture":                   "llama",
		"prism.hadamard.block_size":              uint32(4),
		"prism.hadamard.transform":               "normalized-sylvester-walsh-hadamard",
		"prism.hadamard.sign_mode":               "explicit",
		"prism.hadamard.axis":                    "input-last-dimension",
		"prism.hadamard.sign_widths":             []uint32{8, 16},
		"prism.hadamard.sign_values":             signs,
		"prism.hadamard.inverse_weight_names":    []string{"token_embd.weight"},
		"prism.hadamard.weight_names":            []string{"blk.0.attn_q.weight"},
		"prism.hadamard.gdn_v_grouped":           false,
		"general.alignment":                      uint32(32),
		"llama.embedding_length":                 uint32(8),
		"llama.block_count":                      uint32(1),
		"llama.attention.head_count":             uint32(2),
		"llama.feed_forward_length":              uint32(8),
		"llama.attention.layer_norm_rms_epsilon": float32(1e-6),
	}
}

type ggufTensor = struct {
	Name string
	Dims []uint64
	Type uint32
	Data []byte
}

func hadamardReader(t *testing.T, mutate func(map[string]any), tensors ...ggufTensor) *gguf.Reader {
	t.Helper()
	meta := hadamardMeta()
	if mutate != nil {
		mutate(meta)
	}
	r, err := gguf.ParseBytes(createTestGGUF(t, meta, tensors))
	require.NoError(t, err)
	return r
}

func Test_newHadamardRuntime(t *testing.T) {
	g, _ := newCPUCtx(t)

	t.Run("uploads the signs in width order behind each other", func(t *testing.T) {
		h := &formats.Hadamard{Block: 2, Widths: []int{4, 2}, Signs: map[int][]float32{4: {1, -1, 1, -1}, 2: {-1, -1}}}
		rt, err := newHadamardRuntime(h, g.Driver)
		require.NoError(t, err)
		t.Cleanup(func() { rt.close(g.Driver) })
		assert.Equal(t, 2, rt.rot.Block)
		assert.Equal(t, map[int]uint32{4: 0, 2: 4}, rt.rot.SignOffsets)
		host := make([]float32, 6)
		require.NoError(t, g.Driver.MemcpyD2H(sliceAsBytes(host), rt.signs))
		assert.Equal(t, []float32{1, -1, 1, -1, -1, -1}, host)
	})

	t.Run("refuses a rotation without signs", func(t *testing.T) {
		_, err := newHadamardRuntime(&formats.Hadamard{Block: 2}, g.Driver)
		require.Error(t, err)
	})
}

func Test_loadHadamardRuntime(t *testing.T) {
	g, _ := newCPUCtx(t)

	t.Run("a nil reader or a plain checkpoint has no rotation", func(t *testing.T) {
		rt, err := loadHadamardRuntime(nil, g.Driver, 8)
		assert.NoError(t, err)
		assert.Nil(t, rt)
		rt, err = loadHadamardRuntime(hadamardReader(t, func(m map[string]any) { delete(m, "prism.hadamard.block_size") }), g.Driver, 8)
		assert.NoError(t, err)
		assert.Nil(t, rt)
	})
	t.Run("loads the signs and offsets of a folded checkpoint", func(t *testing.T) {
		rt, err := loadHadamardRuntime(hadamardReader(t, nil), g.Driver, 8)
		require.NoError(t, err)
		require.NotNil(t, rt)
		t.Cleanup(func() { rt.close(g.Driver) })
		assert.Equal(t, 4, rt.rot.Block)
		assert.Equal(t, map[int]uint32{8: 0, 16: 8}, rt.rot.SignOffsets)
		assert.Equal(t, uint32(0), rt.invSignsOff)
		assert.Equal(t, 8, rt.embDim)
		assert.Zero(t, rt.rot.GroupedV)

		host := make([]float32, 24)
		require.NoError(t, g.Driver.MemcpyD2H(sliceAsBytes(host), rt.signs))
		for i, v := range host {
			want := float32(1)
			if i%3 == 0 {
				want = -1
			}
			assert.Equal(t, want, v, "sign %d", i)
		}
	})
	t.Run("the embedding sign vector may sit behind another width", func(t *testing.T) {
		rt, err := loadHadamardRuntime(hadamardReader(t, nil), g.Driver, 16)
		require.NoError(t, err)
		t.Cleanup(func() { rt.close(g.Driver) })
		assert.Equal(t, uint32(8), rt.invSignsOff)
	})
	t.Run("a grouped-V checkpoint sets the grouping flag", func(t *testing.T) {
		rt, err := loadHadamardRuntime(hadamardReader(t, func(m map[string]any) { m["prism.hadamard.gdn_v_grouped"] = true }), g.Driver, 8)
		require.NoError(t, err)
		t.Cleanup(func() { rt.close(g.Driver) })
		assert.Equal(t, uint32(1), rt.rot.GroupedV)
	})
	for _, tc := range []struct {
		name   string
		mutate func(map[string]any)
		embDim int
		want   string
	}{
		{"unknown transform", func(m map[string]any) { m["prism.hadamard.transform"] = "fft" }, 8, "unsupported transform"},
		{"unknown sign mode", func(m map[string]any) { m["prism.hadamard.sign_mode"] = "seeded" }, 8, "unsupported sign_mode"},
		{"unknown axis", func(m map[string]any) { m["prism.hadamard.axis"] = "output" }, 8, "unsupported axis"},
		{"missing sign widths", func(m map[string]any) { delete(m, "prism.hadamard.sign_widths") }, 8, "missing"},
		{"missing sign values", func(m map[string]any) { delete(m, "prism.hadamard.sign_values") }, 8, "missing"},
		{"sign count disagrees with widths", func(m map[string]any) { m["prism.hadamard.sign_widths"] = []uint32{8, 8} }, 8, "sign_values has 24 entries"},
		{"a width that is no multiple of the block", func(m map[string]any) {
			m["prism.hadamard.sign_widths"] = []uint32{9, 15}
		}, 9, "not a multiple"},
		{"no sign vector for the embedding width", nil, 12, "no sign vector for the embedding width 12"},
		{"foreign inverse weights", func(m map[string]any) { m["prism.hadamard.inverse_weight_names"] = []string{"output.weight"} }, 8, "inverse_weight_names"},
		{"missing inverse weights", func(m map[string]any) { delete(m, "prism.hadamard.inverse_weight_names") }, 8, "inverse_weight_names"},
	} {
		t.Run("refuses "+tc.name, func(t *testing.T) {
			rt, err := loadHadamardRuntime(hadamardReader(t, tc.mutate), g.Driver, tc.embDim)
			require.Error(t, err)
			assert.ErrorContains(t, err, tc.want)
			assert.Nil(t, rt)
		})
	}
	t.Run("refuses a PQ2_0 weight the metadata does not list", func(t *testing.T) {
		r := hadamardReader(t, nil, ggufTensor{Name: "blk.0.ffn_up.weight", Dims: []uint64{128, 1}, Type: 142, Data: make([]byte, 64)})
		rt, err := loadHadamardRuntime(r, g.Driver, 8)
		require.Error(t, err)
		assert.ErrorContains(t, err, "not in prism.hadamard.weight_names")
		assert.ErrorContains(t, err, "blk.0.ffn_up.weight")
		assert.Nil(t, rt)
	})
	t.Run("the token embedding may be PQ2_0 without being listed", func(t *testing.T) {
		r := hadamardReader(t, nil, ggufTensor{Name: "token_embd.weight", Dims: []uint64{128, 1}, Type: 142, Data: make([]byte, 64)})
		rt, err := loadHadamardRuntime(r, g.Driver, 8)
		require.NoError(t, err)
		rt.close(g.Driver)
	})
	t.Run("an allocation failure is reported", func(t *testing.T) {
		rt, err := loadHadamardRuntime(hadamardReader(t, nil), failingDriver{GPUDriver: g.Driver, failAlloc: true}, 8)
		require.Error(t, err)
		assert.ErrorContains(t, err, "alloc signs")
		assert.Nil(t, rt)
	})
}

func Test_hadamardRuntime_rotation(t *testing.T) {
	t.Run("nil runtime has no rotation", func(t *testing.T) {
		var h *hadamardRuntime
		assert.Nil(t, h.rotation(64, 2, 4))
	})
	t.Run("a plain rotation is returned as a copy", func(t *testing.T) {
		h := &hadamardRuntime{rot: &blocks.ActivationRotation{Block: 4, SignOffsets: map[int]uint32{8: 0}}}
		r := h.rotation(64, 2, 4)
		require.NotNil(t, r)
		assert.Equal(t, 4, r.Block)
		assert.NotSame(t, h.rot, r)
		r.Block = 99
		assert.Equal(t, 4, h.rot.Block, "the stored rotation is not shared")
	})
	t.Run("grouped V packs head dim, K heads and the repeat factor", func(t *testing.T) {
		h := &hadamardRuntime{rot: &blocks.ActivationRotation{Block: 4, GroupedV: 1}}
		r := h.rotation(128, 2, 6)
		assert.Equal(t, uint32(128)|uint32(2)<<12|uint32(3)<<22, r.GroupedV)
		assert.Equal(t, uint32(1), h.rot.GroupedV)
	})
	t.Run("grouped V without repeated heads is switched off", func(t *testing.T) {
		h := &hadamardRuntime{rot: &blocks.ActivationRotation{Block: 4, GroupedV: 1}}
		assert.Zero(t, h.rotation(128, 2, 2).GroupedV)
		assert.Zero(t, h.rotation(128, 0, 6).GroupedV, "no K heads means a repeat of one")
	})
}

func Test_hadamardRuntime_signsPtr(t *testing.T) {
	g, _ := newCPUCtx(t)
	t.Run("nil runtime has none", func(t *testing.T) {
		var h *hadamardRuntime
		assert.Nil(t, h.signsPtr())
	})
	t.Run("the device buffer of the signs", func(t *testing.T) {
		p, err := g.Driver.Alloc(32)
		require.NoError(t, err)
		defer g.Driver.Free(p)
		assert.Equal(t, p, (&hadamardRuntime{signs: p}).signsPtr())
	})
}

func Test_hadamardRuntime_close(t *testing.T) {
	g, _ := newCPUCtx(t)
	t.Run("frees the signs once", func(t *testing.T) {
		cd := &countingDriver{GPUDriver: g.Driver}
		p, err := g.Driver.Alloc(32)
		require.NoError(t, err)
		h := &hadamardRuntime{signs: p}
		h.close(cd)
		h.close(cd)
		assert.Nil(t, h.signs)
		assert.Equal(t, 1, cd.frees)
	})
	t.Run("nil runtime, nil signs and nil driver are tolerated", func(t *testing.T) {
		var h *hadamardRuntime
		assert.NotPanics(t, func() {
			h.close(g.Driver)
			(&hadamardRuntime{}).close(g.Driver)
			p, _ := g.Driver.Alloc(8)
			defer g.Driver.Free(p)
			(&hadamardRuntime{signs: p}).close(nil)
		})
	})
}

func Test_hadamardRuntime_launch(t *testing.T) {
	g, ctx := newCPUCtx(t)
	buildRec := recBuilder(ctx)
	signs, err := g.Driver.Alloc(24 * 4)
	require.NoError(t, err)
	defer g.Driver.Free(signs)
	h := &hadamardRuntime{rot: &blocks.ActivationRotation{Block: 4, SignOffsets: map[int]uint32{8: 0, 16: 8}}, signs: signs}
	in, err := g.Driver.Alloc(1024)
	require.NoError(t, err)
	defer g.Driver.Free(in)

	t.Run("dispatches the transform kernel over width/block groups per row", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		eng.EXPECT().DispatchKernel(ctx, "hadamard_transform_kernel",
			[3]uint32{4, 3, 1}, [3]uint32{256, 1, 1},
			mock.MatchedBy(func(b []backend.DevicePtr) bool {
				return len(b) == 3 && b[0] == in && b[1] == in && b[2].Size() == 16*4
			}),
			[]any{uint32(3), uint32(16), uint32(4), uint32(2), uint32(0)}).Return(nil).Once()
		require.NoError(t, buildRec(eng, func(r *backend.Rec) { x := r.Ext(in); h.record(r, x, x, 3, 16, 2) }))
	})
	t.Run("the sign vector of the width is selected by its offset", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		eng.EXPECT().DispatchKernel(ctx, "hadamard_transform_kernel", [3]uint32{2, 1, 1}, [3]uint32{256, 1, 1},
			mock.MatchedBy(func(b []backend.DevicePtr) bool { return len(b) == 3 && b[2].Size() == 8*4 }),
			[]any{uint32(1), uint32(8), uint32(4), uint32(1), uint32(0)}).Return(nil).Once()
		require.NoError(t, buildRec(eng, func(r *backend.Rec) { x := r.Ext(in); h.record(r, x, x, 1, 8, 1) }))
	})
	t.Run("a dispatch error is returned", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		eng.EXPECT().DispatchKernel(mock.Anything, mock.Anything, mock.Anything, mock.Anything, mock.Anything, mock.Anything).Return(errors.New("boom")).Once()
		assert.ErrorContains(t, buildRec(eng, func(r *backend.Rec) { x := r.Ext(in); h.record(r, x, x, 1, 8, 1) }), "boom")
	})
}

func TestModelRunner_eagerEmbedRows(t *testing.T) {
	g, ctx := newCPUCtx(t)
	buildRec := recBuilder(ctx)
	out, err := g.Driver.Alloc(1024)
	require.NoError(t, err)
	defer g.Driver.Free(out)
	ids, err := g.Driver.Alloc(64)
	require.NoError(t, err)
	defer g.Driver.Free(ids)
	table, err := g.Driver.Alloc(1024)
	require.NoError(t, err)
	defer g.Driver.Free(table)

	t.Run("without a rotation only the row lookup runs", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		eng.EXPECT().BatchEmbeddingLookup(ctx, table, out, ids, 2, 8, backend.QUANT_FP_32, float32(2)).Return(nil).Once()
		mr := &ModelRunner{tokenEmbdPtr: table, tokenEmbdQuantType: backend.QUANT_FP_32}
		require.NoError(t, buildRec(eng, func(r *backend.Rec) { mr.recordEmbedRows(r, out, ids, 2, 8, 2) }))
	})
	t.Run("a rotated checkpoint rotates the rows back in place after the lookup", func(t *testing.T) {
		signs, err := g.Driver.Alloc(32)
		require.NoError(t, err)
		defer g.Driver.Free(signs)
		eng := mocks.NewMockMathEngine(t)
		eng.EXPECT().BatchEmbeddingLookup(ctx, table, out, ids, 2, 8, backend.QUANT_FP_32, float32(1)).Return(nil).Once()
		eng.EXPECT().DispatchKernel(ctx, "hadamard_transform_kernel", [3]uint32{2, 2, 1}, [3]uint32{256, 1, 1}, mock.Anything,
			[]any{uint32(2), uint32(8), uint32(4), uint32(2), uint32(0)}).Return(nil).Once()
		mr := &ModelRunner{tokenEmbdPtr: table, tokenEmbdQuantType: backend.QUANT_FP_32,
			hadamard: &hadamardRuntime{rot: &blocks.ActivationRotation{Block: 4, SignOffsets: map[int]uint32{8: 0}}, signs: signs, embDim: 8}}
		require.NoError(t, buildRec(eng, func(r *backend.Rec) { mr.recordEmbedRows(r, out, ids, 2, 8, 1) }))
	})
	t.Run("a rotation of the experts only leaves the rows as looked up", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		eng.EXPECT().BatchEmbeddingLookup(ctx, table, out, ids, 2, 8, backend.QUANT_FP_32, float32(1)).Return(nil).Once()
		mr := &ModelRunner{tokenEmbdPtr: table, tokenEmbdQuantType: backend.QUANT_FP_32,
			hadamard: &hadamardRuntime{rot: &blocks.ActivationRotation{Block: 4, SignOffsets: map[int]uint32{8: 0}}, signs: out}}
		require.NoError(t, buildRec(eng, func(r *backend.Rec) { mr.recordEmbedRows(r, out, ids, 2, 8, 1) }))
	})
	t.Run("a failing lookup skips the rotation", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		eng.EXPECT().BatchEmbeddingLookup(mock.Anything, mock.Anything, mock.Anything, mock.Anything, mock.Anything, mock.Anything, mock.Anything, mock.Anything).Return(errors.New("lookup")).Once()
		mr := &ModelRunner{tokenEmbdPtr: table, hadamard: &hadamardRuntime{rot: &blocks.ActivationRotation{Block: 4, SignOffsets: map[int]uint32{8: 0}}, signs: out, embDim: 8}}
		assert.ErrorContains(t, buildRec(eng, func(r *backend.Rec) { mr.recordEmbedRows(r, out, ids, 2, 8, 1) }), "lookup")
	})
}

func TestModelRunner_rotateHeadInput(t *testing.T) {
	g, ctx := newCPUCtx(t)
	buildRec := recBuilder(ctx)
	buf, err := g.Driver.Alloc(1024)
	require.NoError(t, err)
	defer g.Driver.Free(buf)
	h := &hadamardRuntime{rot: &blocks.ActivationRotation{Block: 4, SignOffsets: map[int]uint32{8: 0}}, signs: buf}

	t.Run("no rotation for a checkpoint that is not folded", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		mr := &ModelRunner{lmHeadQuantType: backend.QUANT_PQ_2_0}
		assert.NoError(t, buildRec(eng, func(r *backend.Rec) { mr.recordRotateHeadInput(r, buf, 1, 8) }))
	})
	t.Run("no rotation when the head is not PQ2_0", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		mr := &ModelRunner{hadamard: h, lmHeadQuantType: backend.QUANT_Q_4_K}
		assert.NoError(t, buildRec(eng, func(r *backend.Rec) { mr.recordRotateHeadInput(r, buf, 1, 8) }))
	})
	t.Run("a PQ2_0 head of a folded checkpoint rotates its input in place", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		eng.EXPECT().DispatchKernel(ctx, "hadamard_transform_kernel", [3]uint32{2, 5, 1}, [3]uint32{256, 1, 1}, mock.Anything,
			[]any{uint32(5), uint32(8), uint32(4), uint32(1), uint32(0)}).Return(nil).Once()
		mr := &ModelRunner{hadamard: h, lmHeadQuantType: backend.QUANT_PQ_2_0}
		assert.NoError(t, buildRec(eng, func(r *backend.Rec) { mr.recordRotateHeadInput(r, buf, 5, 8) }))
	})
}

// recBuilder returns a function that records fn against eng and compiles it (the capture runs the engine's methods once, so a
// mock engine sees exactly the calls a replayed program makes), returning the record or build error.
func recBuilder(ctx backend.DriverContext) func(backend.MathEngine, func(*backend.Rec)) error {
	return func(eng backend.MathEngine, fn func(*backend.Rec)) error {
		r := backend.NewRec(eng, ctx)
		fn(r)
		p, err := r.Build(nil)
		if err != nil {
			return err
		}
		defer p.Release()
		return p.Launch() // the CPU driver runs the recording at replay
	}
}
