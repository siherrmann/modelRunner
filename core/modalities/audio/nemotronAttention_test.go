package audio

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func Test_nemotronBuildChunkMask(t *testing.T) {
	drv := newNemotronTestCtx(t).Driver
	n := BIG_NEGATIVE

	t.Run("hand computed chunks of two with one chunk of past", func(t *testing.T) {
		d, err := nemotronBuildChunkMask(drv, 6, 2, 1)
		require.NoError(t, err)
		want := []float32{
			0, 0, n, n, n, n,
			0, 0, n, n, n, n,
			0, 0, 0, 0, n, n,
			0, 0, 0, 0, n, n,
			n, n, 0, 0, 0, 0,
			n, n, 0, 0, 0, 0,
		}
		assert.Equal(t, want, readTensor(t, drv, d, 36))
	})

	t.Run("the lookahead ends at the chunk boundary", func(t *testing.T) {
		const seqLen = 8
		d, err := nemotronBuildChunkMask(drv, seqLen, 4, 3)
		require.NoError(t, err)
		mask := readTensor(t, drv, d, seqLen*seqLen)
		assert.Equal(t, []float32{0, 0, 0, 0, n, n, n, n}, mask[0:seqLen], "the first frame sees its chunk only")
		assert.Equal(t, []float32{0, 0, 0, 0, n, n, n, n}, mask[3*seqLen:4*seqLen], "the last frame of a chunk sees no frame ahead")
		assert.Equal(t, []float32{0, 0, 0, 0, 0, 0, 0, 0}, mask[4*seqLen:5*seqLen], "the next chunk sees one chunk back")
	})

	t.Run("a zero right context is causal with an unlimited past", func(t *testing.T) {
		d, err := nemotronBuildChunkMask(drv, 3, 0, 0)
		require.NoError(t, err)
		want := []float32{
			0, n, n,
			0, 0, n,
			0, 0, 0,
		}
		assert.Equal(t, want, readTensor(t, drv, d, 9))
	})

	t.Run("a left context of one frame per chunk of one", func(t *testing.T) {
		d, err := nemotronBuildChunkMask(drv, 3, 1, 0)
		require.NoError(t, err)
		want := []float32{
			0, n, n,
			0, 0, n,
			n, 0, 0,
		}
		assert.Equal(t, want, readTensor(t, drv, d, 9))
	})

	t.Run("only a right context leaves the past unlimited", func(t *testing.T) {
		d, err := nemotronBuildChunkMask(drv, 3, 0, 1)
		require.NoError(t, err)
		want := []float32{
			0, 0, n,
			0, 0, n,
			0, 0, 0,
		}
		assert.Equal(t, want, readTensor(t, drv, d, 9))
	})

	t.Run("every query can attend to itself", func(t *testing.T) {
		const seqLen = 12
		d, err := nemotronBuildChunkMask(drv, seqLen, 3, 2)
		require.NoError(t, err)
		mask := readTensor(t, drv, d, seqLen*seqLen)
		for i := 0; i < seqLen; i++ {
			assert.Zerof(t, mask[i*seqLen+i], "diagonal %d", i)
		}
	})

	t.Run("a single frame", func(t *testing.T) {
		d, err := nemotronBuildChunkMask(drv, 1, 5, 5)
		require.NoError(t, err)
		assert.Equal(t, []float32{0}, readTensor(t, drv, d, 1))
	})
}

func Test_nemotronChunkMaskValues(t *testing.T) {
	t.Run("equals NeMo's chunked_limited mask of the real checkpoint", func(t *testing.T) {
		// ConformerEncoder._create_masks with att_context_size [56, 3]: chunk = 4, left_chunks_num = 14
		const seqLen, left, right = 80, 56, 3
		mask := nemotronChunkMaskValues(seqLen, left, right)
		for i := 0; i < seqLen; i++ {
			for j := 0; j < seqLen; j++ {
				diff := i/4 - j/4
				want := float32(0)
				if diff < 0 || diff > 14 {
					want = BIG_NEGATIVE
				}
				require.Equalf(t, want, mask[i*seqLen+j], "query %d key %d", i, j)
			}
		}
	})
}

func Test_nemotronChunkVisible(t *testing.T) {
	for name, tc := range map[string]struct {
		q, k, left, right int
		want              bool
	}{
		"own chunk ahead":            {q: 0, k: 3, left: 56, right: 3, want: true},
		"next chunk":                 {q: 3, k: 4, left: 56, right: 3, want: false},
		"furthest visible chunk":     {q: 60, k: 4, left: 56, right: 3, want: true},
		"one chunk too far back":     {q: 60, k: 3, left: 56, right: 3, want: false},
		"unlimited past":             {q: 1000, k: 0, left: 0, right: 3, want: true},
		"causal without a lookahead": {q: 2, k: 3, left: 0, right: 0, want: false},
	} {
		t.Run(name, func(t *testing.T) {
			assert.Equal(t, tc.want, nemotronChunkVisible(tc.q, tc.k, tc.left, tc.right))
		})
	}
}

func TestNemotronRelPositionAttention(t *testing.T) {
	ctx := newNemotronTestCtx(t)
	drv := ctx.Driver
	const seqLen, dim, numHeads = 9, 16, 4
	headDim := dim / numHeads
	scale := CalculateAttentionScale(headDim)

	t.Run("output is finite and has the model width", func(t *testing.T) {
		f := newNemotronAttnFixture(t, drv, seqLen, dim, numHeads)
		mask, err := nemotronBuildChunkMask(drv, seqLen, 4, 2)
		require.NoError(t, err)
		pos := f.projectPos(t, ctx, seqLen, seqLen)
		out, err := NemotronRelPositionAttention(ctx, f.dQFull, f.dKFull, f.dVFull, pos, f.posBiasU, f.posBiasV, mask, seqLen, numHeads, headDim, scale)
		require.NoError(t, err)
		assertFinite(t, drv, out, seqLen*dim)
	})

	t.Run("a constant V is reproduced regardless of the attention weights", func(t *testing.T) {
		f := newNemotronAttnFixture(t, drv, seqLen, dim, numHeads)
		vals := make([]float32, seqLen*dim)
		for i := range vals {
			vals[i] = 3
		}
		dV := uploadFloats(t, drv, vals)
		mask, err := nemotronBuildChunkMask(drv, seqLen, 3, 1)
		require.NoError(t, err)
		pos := f.projectPos(t, ctx, seqLen, seqLen)
		out, err := NemotronRelPositionAttention(ctx, f.dQFull, f.dKFull, dV, pos, f.posBiasU, f.posBiasV, mask, seqLen, numHeads, headDim, scale)
		require.NoError(t, err)
		for i, v := range readTensor(t, drv, out, seqLen*dim) {
			assert.InDeltaf(t, 3.0, float64(v), 1e-3, "element %d", i)
		}
	})

	t.Run("without a mask the call still succeeds", func(t *testing.T) {
		f := newNemotronAttnFixture(t, drv, seqLen, dim, numHeads)
		pos := f.projectPos(t, ctx, seqLen, seqLen)
		out, err := NemotronRelPositionAttention(ctx, f.dQFull, f.dKFull, f.dVFull, pos, f.posBiasU, f.posBiasV, nil, seqLen, numHeads, headDim, scale)
		require.NoError(t, err)
		assertFinite(t, drv, out, seqLen*dim)
	})

	t.Run("a masked-out future does not influence the first token", func(t *testing.T) {
		f := newNemotronAttnFixture(t, drv, seqLen, dim, numHeads)
		// A right context of 1 means token 0 sees tokens 0 and 1 only.
		mask, err := nemotronBuildChunkMask(drv, seqLen, 2, 1)
		require.NoError(t, err)
		pos := f.projectPos(t, ctx, seqLen, seqLen)
		base, err := NemotronRelPositionAttention(ctx, f.dQFull, f.dKFull, f.dVFull, pos, f.posBiasU, f.posBiasV, mask, seqLen, numHeads, headDim, scale)
		require.NoError(t, err)
		first := readTensor(t, drv, base, dim)

		// Perturb the last token's V; token 0 must not change.
		v := readTensor(t, drv, f.dVFull, seqLen*dim)
		for c := 0; c < dim; c++ {
			v[(seqLen-1)*dim+c] += 5
		}
		dV2 := uploadFloats(t, drv, v)
		changed, err := NemotronRelPositionAttention(ctx, f.dQFull, f.dKFull, dV2, pos, f.posBiasU, f.posBiasV, mask, seqLen, numHeads, headDim, scale)
		require.NoError(t, err)
		assert.Equal(t, first, readTensor(t, drv, changed, dim))
	})
}

func Test_nemotronPosEncSliceAsym(t *testing.T) {
	drv := newNemotronTestCtx(t).Driver

	t.Run("reduces to the symmetric slice when kLen equals qLen", func(t *testing.T) {
		const seqLen, dim = 9, 4
		dPE := uploadRand(t, drv, (2*NEMOTRON_POS_ENC_MAX_LEN-1)*dim, 400)
		symSlice := nemotronPosEncSlice(dPE, seqLen, dim)
		asymSlice := nemotronPosEncSliceAsym(dPE, seqLen, seqLen, dim)
		numPos := 2*seqLen - 1
		assert.Equal(t, readTensor(t, drv, symSlice, numPos*dim), readTensor(t, drv, asymSlice, numPos*dim),
			"nemotronPosEncSliceAsym(kLen=qLen=seqLen) must slice the identical rows nemotronPosEncSlice(seqLen) does")
	})

	t.Run("slices kLen+qLen-1 rows ending kLen-1 rows past the table centre", func(t *testing.T) {
		const kLen, qLen, dim = 7, 3, 2
		table := make([]float32, (2*NEMOTRON_POS_ENC_MAX_LEN-1)*dim)
		for i := range table {
			table[i] = float32(i)
		}
		dPE := uploadFloats(t, drv, table)
		got := readTensor(t, drv, nemotronPosEncSliceAsym(dPE, kLen, qLen, dim), (kLen+qLen-1)*dim)
		start := (NEMOTRON_POS_ENC_MAX_LEN - kLen) * dim
		assert.Equal(t, table[start:start+(kLen+qLen-1)*dim], got)
	})
}

func Test_nemotronBuildChunkMaskAsym(t *testing.T) {
	drv := newNemotronTestCtx(t).Driver
	n := BIG_NEGATIVE

	t.Run("reduces to the symmetric mask when cacheLen is zero", func(t *testing.T) {
		const seqLen, leftContext, rightContext = 15, 5, 2
		dSym, err := nemotronBuildChunkMask(drv, seqLen, leftContext, rightContext)
		require.NoError(t, err)
		dAsym, err := nemotronBuildChunkMaskAsym(drv, seqLen, 0, leftContext, rightContext)
		require.NoError(t, err)
		assert.Equal(t, readTensor(t, drv, dSym, seqLen*seqLen), readTensor(t, drv, dAsym, seqLen*seqLen),
			"the mask with cacheLen=0 must be bit-identical to the symmetric mask")
	})

	t.Run("hand computed with a cache", func(t *testing.T) {
		d, err := nemotronBuildChunkMaskAsym(drv, 3, 2, 2, 1)
		require.NoError(t, err)
		want := []float32{
			0, 0, 0, 0, n,
			0, 0, 0, 0, n,
			n, n, 0, 0, 0,
		}
		assert.Equal(t, want, readTensor(t, drv, d, 3*5))
	})

	t.Run("the rows are the trailing rows of the symmetric mask", func(t *testing.T) {
		const qLen, cacheLen, left, right = 5, 8, 4, 3
		full := nemotronChunkMaskValues(cacheLen+qLen, left, right)
		d, err := nemotronBuildChunkMaskAsym(drv, qLen, cacheLen, left, right)
		require.NoError(t, err)
		assert.Equal(t, full[cacheLen*(cacheLen+qLen):], readTensor(t, drv, d, qLen*(cacheLen+qLen)))
	})

	t.Run("the mask has qLen rows of cacheLen+qLen keys", func(t *testing.T) {
		d, err := nemotronBuildChunkMaskAsym(drv, 4, 6, 3, 1)
		require.NoError(t, err)
		mask := readTensor(t, drv, d, 4*10)
		for i := 0; i < 4; i++ {
			assert.Zerof(t, mask[i*10+6+i], "query %d attends to its own key", i)
		}
	})
}

func TestNemotronRelPositionAttentionAsym(t *testing.T) {
	ctx := newNemotronTestCtx(t)
	drv := ctx.Driver

	t.Run("degenerate cacheLen=0 matches the symmetric implementation", func(t *testing.T) {
		const seqLen, dim, numHeads = 11, 16, 4
		headDim := dim / numHeads
		scale := CalculateAttentionScale(headDim)

		f := newNemotronAttnFixture(t, drv, seqLen, dim, numHeads)
		dMaskSym, err := nemotronBuildChunkMask(drv, seqLen, 5, 2)
		require.NoError(t, err)
		dPosProjSym := f.projectPos(t, ctx, seqLen, seqLen)

		wantPtr, err := NemotronRelPositionAttention(ctx, f.dQFull, f.dKFull, f.dVFull, dPosProjSym, f.posBiasU, f.posBiasV, dMaskSym, seqLen, numHeads, headDim, scale)
		require.NoError(t, err)
		want := readTensor(t, drv, wantPtr, seqLen*dim)

		dMaskAsym, err := nemotronBuildChunkMaskAsym(drv, seqLen, 0, 5, 2)
		require.NoError(t, err)
		dPosProjAsym := f.projectPos(t, ctx, seqLen, seqLen)

		gotPtr, err := NemotronRelPositionAttentionAsym(ctx, f.dQFull, f.dKFull, f.dVFull, dPosProjAsym, f.posBiasU, f.posBiasV, dMaskAsym, seqLen, seqLen, numHeads, headDim, scale)
		require.NoError(t, err)
		got := readTensor(t, drv, gotPtr, seqLen*dim)

		require.Equal(t, len(want), len(got))
		diff := maxAbsDiff(want, got)
		assert.Lessf(t, diff, float32(1e-5), "max abs diff=%v", diff)
	})

	t.Run("split cache+new computation matches the trailing rows of the whole window", func(t *testing.T) {
		const dim, numHeads = 16, 4
		headDim := dim / numHeads
		scale := CalculateAttentionScale(headDim)
		const leftContext, rightContext = 5, 2

		for _, tc := range []struct {
			seqLen, cacheLen int
		}{
			{seqLen: 20, cacheLen: 7},
			{seqLen: 20, cacheLen: 0},
			{seqLen: 20, cacheLen: 19},
			{seqLen: 13, cacheLen: 2},
		} {
			f := newNemotronAttnFixture(t, drv, tc.seqLen, dim, numHeads)

			dMaskSym, err := nemotronBuildChunkMask(drv, tc.seqLen, leftContext, rightContext)
			require.NoError(t, err)
			dPosProjSym := f.projectPos(t, ctx, tc.seqLen, tc.seqLen)
			wantPtr, err := NemotronRelPositionAttention(ctx, f.dQFull, f.dKFull, f.dVFull, dPosProjSym, f.posBiasU, f.posBiasV, dMaskSym, tc.seqLen, numHeads, headDim, scale)
			require.NoError(t, err)
			wantFull := readTensor(t, drv, wantPtr, tc.seqLen*dim)
			qLen := tc.seqLen - tc.cacheLen
			want := wantFull[tc.cacheLen*dim:]
			require.Len(t, want, qLen*dim)

			kLen := tc.seqLen
			dQNew := f.dQFull.Offset(int64(tc.cacheLen*dim)*4, int64(qLen*dim*4))
			dMaskAsym, err := nemotronBuildChunkMaskAsym(drv, qLen, tc.cacheLen, leftContext, rightContext)
			require.NoError(t, err)
			dPosProjAsym := f.projectPos(t, ctx, kLen, qLen)

			gotPtr, err := NemotronRelPositionAttentionAsym(ctx, dQNew, f.dKFull, f.dVFull, dPosProjAsym, f.posBiasU, f.posBiasV, dMaskAsym, qLen, kLen, numHeads, headDim, scale)
			require.NoErrorf(t, err, "seqLen=%d cacheLen=%d", tc.seqLen, tc.cacheLen)
			got := readTensor(t, drv, gotPtr, qLen*dim)

			diff := maxAbsDiff(want, got)
			assert.Lessf(t, diff, float32(1e-4), "seqLen=%d cacheLen=%d qLen=%d: max abs diff=%v", tc.seqLen, tc.cacheLen, qLen, diff)
		}
	})

	t.Run("a constant V is reproduced", func(t *testing.T) {
		const qLen, cacheLen, dim, numHeads = 3, 4, 16, 4
		kLen := qLen + cacheLen
		headDim := dim / numHeads
		f := newNemotronAttnFixture(t, drv, kLen, dim, numHeads)
		vals := make([]float32, kLen*dim)
		for i := range vals {
			vals[i] = -2
		}
		dV := uploadFloats(t, drv, vals)
		dQNew := f.dQFull.Offset(int64(cacheLen*dim)*4, int64(qLen*dim*4))
		mask, err := nemotronBuildChunkMaskAsym(drv, qLen, cacheLen, 4, 1)
		require.NoError(t, err)
		pos := f.projectPos(t, ctx, kLen, qLen)
		out, err := NemotronRelPositionAttentionAsym(ctx, dQNew, f.dKFull, dV, pos, f.posBiasU, f.posBiasV, mask, qLen, kLen, numHeads, headDim, CalculateAttentionScale(headDim))
		require.NoError(t, err)
		for i, v := range readTensor(t, drv, out, qLen*dim) {
			assert.InDeltaf(t, -2.0, float64(v), 1e-3, "element %d", i)
		}
	})
}
