package llm

import (
	"math/rand"
	"strconv"
	"testing"

	"github.com/siherrmann/gpuer/core/learn/adapter"
	"github.com/stretchr/testify/require"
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

func TestAdapterSlotsApplyAndPerRequestEnable(t *testing.T) {
	roleA, roleB, roleC := adapter.PrincipalRole("group:a"), adapter.PrincipalRole("user:bob"), adapter.PrincipalRole("group:c")
	r := rand.New(rand.NewSource(1))
	ft := &fakeTarget{rank: 12}
	s := newAdapterSlotsFor(ft, "fp")
	require.NoError(t, s.Install(roleA, smallAdapter(r, 8, 16), "r1", adapter.Manifest{}))
	require.NoError(t, s.Install(roleB, smallAdapter(r, 4, 4), "u1", adapter.Manifest{}))
	require.NoError(t, s.Apply())
	require.Equal(t, 1, ft.set)
	require.Equal(t, 12, ft.last.Rank()) // composed: 8 + 4
	require.NoError(t, s.Apply())
	require.Equal(t, 1, ft.set, "unchanged set must not upload again")
	// per request: reader only, then restored
	err := s.With([]string{roleA}, func() error {
		require.Equal(t, 2, ft.set)
		require.Equal(t, 12, ft.last.Rank())
		return nil
	})
	require.NoError(t, err)
	require.Equal(t, 3, ft.set) // restored
	// nothing enabled -> cleared (exact no-op)
	require.NoError(t, s.Use())
	require.Equal(t, 1, ft.cleared)
	// capacity: the sum of enabled ranks must fit
	require.NoError(t, s.Install(roleC, smallAdapter(r, 8, 16), "g1", adapter.Manifest{}))
	require.Error(t, s.Use(roleA, roleC))
	require.Error(t, s.Install("bogus", smallAdapter(r, 4, 4), "x", adapter.Manifest{}))
	// scale 0 disables
	require.NoError(t, s.Set(roleA, true, 0))
	infos := s.Info()
	for _, in := range infos {
		if in.Role == roleA {
			require.False(t, in.Enabled)
		}
	}
}
