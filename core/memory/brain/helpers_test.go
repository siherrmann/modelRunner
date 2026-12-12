package brain

import (
	"math/rand"
	"strconv"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/core/learn/adapter"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

type fakeTarget struct {
	rank         int
	set, cleared int
	last         *adapter.File
	lastID       string
}

func (f *fakeTarget) LoRARank() int { return f.rank }
func (f *fakeTarget) SetAdapter(af *adapter.File, id string) error {
	f.set++
	f.last, f.lastID = af, id
	return nil
}
func (f *fakeTarget) ClearAdapter() error { f.cleared++; f.last = nil; return nil }

func smallAdapter(r *rand.Rand, rank int, alpha float64) *adapter.File {
	f := &adapter.File{Meta: map[string]string{"rank": strconv.Itoa(rank), "alpha": strconv.FormatFloat(alpha, 'f', -1, 64)}, Tensors: map[string]*adapter.Tensor{}}
	A := &adapter.Tensor{Shape: []int{rank, 4}, Data: make([]float32, rank*4)}
	B := &adapter.Tensor{Shape: []int{3, rank}, Data: make([]float32, 3*rank)}
	for i := range A.Data {
		A.Data[i] = float32(r.NormFloat64())
	}
	for i := range B.Data {
		B.Data[i] = float32(r.NormFloat64())
	}
	f.Tensors["blk.0.attn_q.lora_A"], f.Tensors["blk.0.attn_q.lora_B"] = A, B
	return f
}

func loadMultiLayer(t *testing.T, path string, opts llm.RunnerOptions) *llm.ModelRunner {
	t.Helper()
	mr, err := llm.NewModelRunner(path, opts)
	require.NoError(t, err)
	t.Cleanup(func() { _ = mr.Close() })
	return mr
}
