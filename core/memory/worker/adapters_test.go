package worker

import (
	"math/rand"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/siherrmann/gpuer/core/learn/adapter"
	"github.com/stretchr/testify/require"
)

func TestAdapterRegistryLifecycle(t *testing.T) {
	dir := t.TempDir()
	reg := NewAdapterRegistry(filepath.Join(dir, "adapters"))
	reg.PrincipalRoot = func(pid string) string { return filepath.Join(dir, "state", strings.ReplaceAll(pid, ":", "-")) }
	role := adapter.PrincipalRole("user:alice")
	r := rand.New(rand.NewSource(2))
	write := func(rank int) string {
		p := filepath.Join(dir, "a"+strconv.Itoa(rank)+".safetensors")
		require.NoError(t, adapter.Write(p, smallAdapter(r, rank, float64(2*rank))))
		return p
	}
	m := adapter.Manifest{ModelFingerprint: "fpA", TrainDataHash: "dh", Targets: []string{"attn_q"}}
	c1, err := reg.Commit(role, write(4), m, "gemma", "first")
	require.NoError(t, err)
	_, _, ok := reg.Active(role)
	require.False(t, ok, "a candidate is not active")
	require.NoError(t, reg.ActivateCheckpoint(role, c1.ID, "gate passed"))
	f, man, err := reg.Load(role, "fpA")
	require.NoError(t, err)
	require.Equal(t, 4, f.Rank())
	require.Equal(t, adapter.StatusPromoted, man.Status)
	_, _, err = reg.Load(role, "fpOTHER")
	require.Error(t, err, "wrong model")
	// second checkpoint, rejected by the gate: active stays
	c2, err := reg.Commit(role, write(4), m, "gemma", "second")
	require.NoError(t, err)
	require.Equal(t, c1.ID, c2.Parent)
	require.NoError(t, reg.Reject(role, c2.ID, "regression", map[string]any{"gain": 0.01}))
	ck, _, _ := reg.Active(role)
	require.Equal(t, c1.ID, ck.ID)
	// third, promoted, then rolled back
	c3, err := reg.Commit(role, write(4), m, "gemma", "third")
	require.NoError(t, err)
	require.NoError(t, reg.ActivateCheckpoint(role, c3.ID, "ok"))
	id, err := reg.RollbackCheckpoint(role, "bad in production")
	require.NoError(t, err)
	require.Equal(t, c1.ID, id, "the rejected checkpoint is skipped")
	m3, _ := reg.Manifest(role, c3.ID)
	require.Equal(t, adapter.StatusRolledBack, m3.Status)
	// a principal's adapters live in its own directory and go away with it
	cu, err := reg.Commit(adapter.PrincipalRole("user:bob"), write(4), adapter.Manifest{ModelFingerprint: "fpA"}, "gemma", "user")
	require.NoError(t, err)
	require.NoError(t, reg.ActivateCheckpoint(adapter.PrincipalRole("user:bob"), cu.ID, "x"))
	ud, _ := reg.RoleDir(adapter.PrincipalRole("user:bob"))
	require.Contains(t, ud, filepath.Join(dir, "state", "user-bob"))
	require.NoError(t, reg.Delete(adapter.PrincipalRole("user:bob")))
	_, _, ok = reg.Active(adapter.PrincipalRole("user:bob"))
	require.False(t, ok)
}

// smallAdapter is a fabricated LoRA file of the given rank (the registry tests need known checkpoints; there is no real-data equivalent).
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

func TestAdapterRegistry_RoleDir(t *testing.T) {
	role := adapter.PrincipalRole("user:alice")
	t.Run("the state directory of the principal", func(t *testing.T) {
		dir := t.TempDir()
		reg := &AdapterRegistry{Root: t.TempDir(), PrincipalRoot: func(string) string { return dir }}
		got, err := reg.RoleDir(role)
		require.NoError(t, err)
		require.Equal(t, filepath.Join(dir, "adapters", "principal"), got)
	})
	t.Run("a principal without a state directory is refused", func(t *testing.T) {
		reg := &AdapterRegistry{Root: t.TempDir(), PrincipalRoot: func(string) string { return "" }}
		_, err := reg.RoleDir(role)
		require.ErrorContains(t, err, "user:alice")
	})
}
