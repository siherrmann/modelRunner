package tokenrows

import (
	"errors"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func Test_sinkFn_Prefill(t *testing.T) {
	t.Run("ForwardsArguments", func(t *testing.T) {
		var gotRows, gotD int
		var gotSeq []int
		var gotPos, gotTok []int32
		f := sinkFn(func(_ backend.DriverContext, _ backend.DevicePtr, rows, d int, seq []int, pos, tok []int32) error {
			gotRows, gotD, gotSeq, gotPos, gotTok = rows, d, seq, pos, tok
			return nil
		})
		require.NoError(t, f.Prefill(backend.DriverContext{}, nil, 2, 8, []int{0, 1}, []int32{1, 2}, []int32{5, 6}))
		assert.Equal(t, 2, gotRows)
		assert.Equal(t, 8, gotD)
		assert.Equal(t, []int{0, 1}, gotSeq)
		assert.Equal(t, []int32{1, 2}, gotPos)
		assert.Equal(t, []int32{5, 6}, gotTok)
	})

	t.Run("ReturnsError", func(t *testing.T) {
		want := errors.New("sink failed")
		f := sinkFn(func(backend.DriverContext, backend.DevicePtr, int, int, []int, []int32, []int32) error { return want })
		assert.ErrorIs(t, f.Prefill(backend.DriverContext{}, nil, 0, 0, nil, nil, nil), want)
	})
}

func TestModelRows(t *testing.T) {
	for _, tc := range []struct {
		name string
		seqs [][]int32
		msg  string
	}{
		{"EmptySequence", [][]int32{{1, 2, 3}, {}}, "sequence 1 has 0 tokens"},
		{"SingleToken", [][]int32{{7}}, "sequence 0 has 1 tokens"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rows, err := ModelRows(nil, tc.seqs, 0, 0)
			assert.Nil(t, rows)
			assert.ErrorContains(t, err, tc.msg)
		})
	}

	t.Run("NoSequences", func(t *testing.T) {
		rows, err := ModelRows(nil, nil, 0, 0)
		require.NoError(t, err)
		assert.Equal(t, []int{0}, rows.Offs)
		assert.Empty(t, rows.Tokens)
		assert.Nil(t, rows.X)
	})

	t.Run("UninitialisedRunner", func(t *testing.T) {
		mr := &llm.ModelRunner{Gpuer: newCPU(t)}
		rows, err := ModelRows(mr, [][]int32{{1, 2, 3}, {4, 5}}, 3, 1)
		assert.Nil(t, rows)
		assert.ErrorContains(t, err, "tokenrows: prefill of 1 sequences")
	})

	t.Run("FlintModelBatchesAgree", func(t *testing.T) {
		mr, _ := newFlintRunner(t)
		seqs := [][]int32{{0, 3, 4, 5, 6, 7}, {0, 8, 9}, {0, 10, 11, 12, 13}}
		one, err := ModelRows(mr, seqs, FLINT_TAP, 0)
		require.NoError(t, err)
		assert.Equal(t, []int{0, 5, 7, 11}, one.Offs)
		assert.Equal(t, []int32{3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}, one.Tokens)
		require.Greater(t, one.D, 0)
		a := hostCopy(t, mr, one)
		each, err := ModelRows(mr, seqs, FLINT_TAP, 1)
		require.NoError(t, err)
		b := hostCopy(t, mr, each)
		require.Len(t, b, len(a))
		for i := range a {
			assert.InDelta(t, a[i], b[i], 1e-3, "row value %d", i)
		}
		nonZero := false
		for _, v := range a {
			nonZero = nonZero || v != 0
		}
		assert.True(t, nonZero, "the rows are written")
	})
}

func Test_readBatch(t *testing.T) {
	t.Run("UninitialisedRunnerRestoresContext", func(t *testing.T) {
		mr := &llm.ModelRunner{Gpuer: newCPU(t), RequestedContextLength: 77}
		out := &Rows{Offs: []int{0, 2, 3}, Tokens: []int32{2, 3, 5}}
		err := readBatch(mr, out, [][]int32{{1, 2, 3}, {4, 5}}, []int{1, 0}, 3, 3)
		assert.ErrorContains(t, err, "tokenrows: prefill of 2 sequences")
		assert.Equal(t, 77, mr.RequestedContextLength)
		assert.Nil(t, out.X)
	})

	t.Run("FlintModelFillsEveryRow", func(t *testing.T) {
		mr, _ := newFlintRunner(t)
		prev := mr.RequestedContextLength
		seqs := [][]int32{{0, 3, 4, 5}, {0, 6, 7}}
		out := &Rows{Offs: []int{0, 3, 5}, Tokens: []int32{3, 4, 5, 6, 7}}
		require.NoError(t, readBatch(mr, out, seqs, []int{1, 0}, FLINT_TAP, 5))
		require.NotNil(t, out.X)
		assert.Greater(t, out.D, 0)
		assert.Equal(t, prev, mr.RequestedContextLength, "the context length is restored")
		assert.Len(t, hostCopy(t, mr, out), 5*out.D)
	})

	t.Run("FlintModelOtherTapWidth", func(t *testing.T) {
		mr, _ := newFlintRunner(t)
		x, err := mr.Gpuer.Driver.Alloc(5 * 4)
		require.NoError(t, err)
		defer func() { _ = mr.Gpuer.Driver.Free(x) }()
		out := &Rows{X: x, D: 1, Offs: []int{0, 3}, Tokens: []int32{3, 4, 5}}
		err = readBatch(mr, out, [][]int32{{0, 3, 4, 5}}, []int{0}, FLINT_TAP, 3)
		assert.ErrorContains(t, err, "tap width")
	})
}

func Test_tapContext(t *testing.T) {
	t.Run("PowerOfTwoAboveTheLongestPrompt", func(t *testing.T) {
		assert.Equal(t, 512, tapContext(0))
		assert.Equal(t, 1024, tapContext(512))
		assert.Equal(t, 8192, tapContext(5000))
	})
}
