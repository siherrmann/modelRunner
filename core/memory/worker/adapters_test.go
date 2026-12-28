package worker

import (
	"math/rand"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/siherrmann/gpuer/core/learn/adapter"
	"github.com/stretchr/testify/assert"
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

const aliceRole = "principal:user:alice"

// aliceRegistry is a registry with n activated versions of alice's adapter (the newest is active) and their ids.
func aliceRegistry(t *testing.T, n int) (*AdapterRegistry, []string) {
	t.Helper()
	reg := NewAdapterRegistry(t.TempDir())
	var ids []string
	for i := 0; i < n; i++ {
		p := filepath.Join(t.TempDir(), "a.safetensors")
		require.NoError(t, adapter.Write(p, smallAdapter(rand.New(rand.NewSource(int64(i))), 4, 8)))
		ck, err := reg.Commit(aliceRole, p, adapter.Manifest{ModelFingerprint: "fp"}, "model", "")
		require.NoError(t, err)
		require.NoError(t, reg.ActivateCheckpoint(aliceRole, ck.ID, "ok"))
		ids = append(ids, ck.ID)
	}
	return reg, ids
}

func TestAdapterRegistry_Store(t *testing.T) {
	t.Run("every operation refuses a role that is no principal", func(t *testing.T) {
		reg := NewAdapterRegistry(t.TempDir())
		_, storeErr := reg.Store("reader")
		_, manErr := reg.Manifest("reader", "x")
		_, commitErr := reg.Commit("reader", "x", adapter.Manifest{}, "", "")
		_, rollErr := reg.RollbackCheckpoint("reader", "")
		_, _, loadErr := reg.Load("reader", "")
		_, _, listErr := reg.ListCheckpoint("reader")
		for name, err := range map[string]error{"store": storeErr, "manifest": manErr, "commit": commitErr, "rollback": rollErr, "load": loadErr, "list": listErr,
			"activate": reg.ActivateCheckpoint("reader", "x", ""), "delete": reg.Delete("reader"), "write": reg.writeManifest(adapter.Manifest{Role: "reader"})} {
			assert.ErrorContains(t, err, "invalid role", name)
		}
		_, _, ok := reg.Active("reader")
		assert.False(t, ok)
	})
}

func TestAdapterRegistry_Manifest(t *testing.T) {
	t.Run("a damaged manifest is an error", func(t *testing.T) {
		reg, ids := aliceRegistry(t, 1)
		p, err := reg.manifestPath(aliceRole, ids[0])
		require.NoError(t, err)
		require.NoError(t, os.WriteFile(p, []byte("{"), 0o600))
		_, err = reg.Manifest(aliceRole, ids[0])
		assert.Error(t, err)
	})
}

func TestAdapterRegistry_writeManifest(t *testing.T) {
	t.Run("a failed write keeps the old manifest", func(t *testing.T) {
		reg, ids := aliceRegistry(t, 1)
		p, err := reg.manifestPath(aliceRole, ids[0])
		require.NoError(t, err)
		dirAt(t, p+".tmp")
		assert.Error(t, reg.SetStatus(aliceRole, ids[0], adapter.StatusRejected, "x", nil))
		m, err := reg.Manifest(aliceRole, ids[0])
		require.NoError(t, err)
		assert.Equal(t, adapter.StatusPromoted, m.Status)
	})
	t.Run("a file in place of the directory is an error", func(t *testing.T) {
		reg := NewAdapterRegistry(t.TempDir())
		d, err := reg.RoleDir(aliceRole)
		require.NoError(t, err)
		fileAt(t, d, "manifests")
		assert.Error(t, reg.writeManifest(adapter.Manifest{ID: "x", Role: aliceRole}))
	})
}

func TestAdapterRegistry_Commit(t *testing.T) {
	t.Run("a file that is no adapter is refused", func(t *testing.T) {
		reg := NewAdapterRegistry(t.TempDir())
		_, err := reg.Commit(aliceRole, fileAt(t, t.TempDir(), "a.safetensors"), adapter.Manifest{}, "", "")
		assert.Error(t, err)
		ms, _, err := reg.ListCheckpoint(aliceRole)
		require.NoError(t, err)
		assert.Empty(t, ms)
	})
	t.Run("the manifest takes rank, alpha and parent from the checkpoint", func(t *testing.T) {
		reg, ids := aliceRegistry(t, 2)
		m, err := reg.Manifest(aliceRole, ids[1])
		require.NoError(t, err)
		assert.Equal(t, 4, m.Rank)
		assert.Equal(t, 8.0, m.Alpha)
		assert.Equal(t, ids[0], m.Parent)
		assert.Equal(t, aliceRole, m.Role)
	})
}

func TestAdapterRegistry_SetStatus(t *testing.T) {
	t.Run("without an evaluation the old one stays", func(t *testing.T) {
		reg, ids := aliceRegistry(t, 1)
		require.NoError(t, reg.SetStatus(aliceRole, ids[0], adapter.StatusRejected, "a", map[string]any{"gain": 0.5}))
		require.NoError(t, reg.SetStatus(aliceRole, ids[0], adapter.StatusCandidate, "b", nil))
		m, err := reg.Manifest(aliceRole, ids[0])
		require.NoError(t, err)
		assert.Equal(t, adapter.StatusCandidate, m.Status)
		assert.Equal(t, "b", m.Reason)
		assert.Equal(t, map[string]any{"gain": 0.5}, m.Eval)
	})
	t.Run("an unknown checkpoint is an error", func(t *testing.T) {
		reg, _ := aliceRegistry(t, 1)
		assert.ErrorIs(t, reg.SetStatus(aliceRole, "missing", adapter.StatusRejected, "", nil), os.ErrNotExist)
	})
}

func TestAdapterRegistry_ActivateCheckpoint(t *testing.T) {
	t.Run("the replaced version is marked", func(t *testing.T) {
		reg, ids := aliceRegistry(t, 2)
		m, err := reg.Manifest(aliceRole, ids[0])
		require.NoError(t, err)
		assert.Equal(t, adapter.StatusRolledBack, m.Status)
		assert.Contains(t, m.Reason, ids[1])
	})
	t.Run("an unknown checkpoint is refused and the active one stays active", func(t *testing.T) {
		reg, ids := aliceRegistry(t, 1)
		assert.Error(t, reg.ActivateCheckpoint(aliceRole, "missing", ""))
		ck, _, ok := reg.Active(aliceRole)
		assert.True(t, ok)
		assert.Equal(t, ids[0], ck.ID)
		m, err := reg.Manifest(aliceRole, ids[0])
		require.NoError(t, err)
		assert.Equal(t, adapter.StatusPromoted, m.Status)
	})
}

func TestAdapterRegistry_RollbackCheckpoint(t *testing.T) {
	t.Run("without an active checkpoint it fails", func(t *testing.T) {
		_, err := NewAdapterRegistry(t.TempDir()).RollbackCheckpoint(aliceRole, "x")
		assert.ErrorContains(t, err, "no active checkpoint")
	})
	t.Run("the first version falls back to the base model", func(t *testing.T) {
		reg, ids := aliceRegistry(t, 1)
		id, err := reg.RollbackCheckpoint(aliceRole, "bad")
		require.NoError(t, err)
		assert.Empty(t, id)
		_, _, ok := reg.Active(aliceRole)
		assert.False(t, ok)
		m, err := reg.Manifest(aliceRole, ids[0])
		require.NoError(t, err)
		assert.Equal(t, adapter.StatusRolledBack, m.Status)
	})
}

func TestAdapterRegistry_Load(t *testing.T) {
	t.Run("without an active checkpoint there is nothing to load", func(t *testing.T) {
		_, _, err := NewAdapterRegistry(t.TempDir()).Load(aliceRole, "fp")
		assert.ErrorIs(t, err, os.ErrNotExist)
	})
	t.Run("a modified adapter file is refused", func(t *testing.T) {
		reg, ids := aliceRegistry(t, 1)
		st, err := reg.Store(aliceRole)
		require.NoError(t, err)
		ck, err := st.Get(ids[0])
		require.NoError(t, err)
		require.NoError(t, os.WriteFile(st.Path(ck), []byte("tampered"), 0o600))
		_, _, err = reg.Load(aliceRole, "fp")
		assert.Error(t, err)
	})
}

func TestAdapterRegistry_UpdateManifest(t *testing.T) {
	t.Run("the change is saved", func(t *testing.T) {
		reg, ids := aliceRegistry(t, 1)
		require.NoError(t, reg.UpdateManifest(aliceRole, ids[0], func(m *adapter.Manifest) { m.Reason = "gate report" }))
		m, err := reg.Manifest(aliceRole, ids[0])
		require.NoError(t, err)
		assert.Equal(t, "gate report", m.Reason)
	})
	t.Run("an unknown checkpoint is not changed", func(t *testing.T) {
		reg, _ := aliceRegistry(t, 1)
		called := false
		assert.Error(t, reg.UpdateManifest(aliceRole, "missing", func(*adapter.Manifest) { called = true }))
		assert.False(t, called)
	})
}

func TestAdapterRegistry_ListCheckpoint(t *testing.T) {
	t.Run("all versions and the active one", func(t *testing.T) {
		reg, ids := aliceRegistry(t, 3)
		ms, active, err := reg.ListCheckpoint(aliceRole)
		require.NoError(t, err)
		var got []string
		for _, m := range ms {
			got = append(got, m.ID)
		}
		assert.ElementsMatch(t, ids, got)
		assert.Equal(t, ids[2], active)
	})
	t.Run("a version without a manifest is still listed", func(t *testing.T) {
		reg, ids := aliceRegistry(t, 1)
		p, err := reg.manifestPath(aliceRole, ids[0])
		require.NoError(t, err)
		require.NoError(t, os.Remove(p))
		ms, _, err := reg.ListCheckpoint(aliceRole)
		require.NoError(t, err)
		assert.Equal(t, []adapter.Manifest{{ID: ids[0], Role: aliceRole}}, ms)
	})
	t.Run("an unreadable index is an error", func(t *testing.T) {
		reg, _ := aliceRegistry(t, 1)
		d, err := reg.RoleDir(aliceRole)
		require.NoError(t, err)
		require.NoError(t, os.Remove(filepath.Join(d, "index.jsonl")))
		dirAt(t, d, "index.jsonl")
		_, _, err = reg.ListCheckpoint(aliceRole)
		assert.Error(t, err)
	})
}
