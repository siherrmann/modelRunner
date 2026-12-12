package modelrunner

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/siherrmann/gpuer/core/learn/adapter"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/store"
	"github.com/siherrmann/modelrunner/model"
)

// commitVersion commits a small adapter as a candidate version of the
// principal pid to the registry of mr's memory and returns its id.
func commitVersion(t *testing.T, mr *ModelRunner, pid string) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "a.safetensors")
	f := &adapter.File{Meta: map[string]string{"rank": "2", "alpha": "4"}, Tensors: map[string]*adapter.Tensor{
		"blk.0.attn_q.lora_A": {Shape: []int{2, 4}, Data: make([]float32, 8)},
		"blk.0.attn_q.lora_B": {Shape: []int{3, 2}, Data: make([]float32, 6)},
	}}
	require.NoError(t, adapter.Write(p, f))
	m, err := mr.memory()
	require.NoError(t, err)
	var id string
	require.NoError(t, m.do(func(mgr *store.Manager) error {
		ck, err := m.registry(mgr).Commit(adapter.PrincipalRole(store.NormPrincipal(pid)), p, adapter.Manifest{ModelFingerprint: "fp"}, "base", "test")
		id = ck.ID
		return err
	}))
	return id
}

// writeTool writes a coder .tool file with one command, open NAME, and
// returns its path.
func writeTool(t *testing.T) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "file.tool")
	require.NoError(t, os.WriteFile(p, []byte("bin file\nver 1\ndoc the side panel\n\ncmd open : open a file\narg name text req pos\nout raw\nchk exit==0\nuse file open a.go\nask Open {name}\n"), 0o600))
	return p
}

func TestModelRunner_CreateCheckpoint(t *testing.T) {
	ctx := context.Background()
	t.Run("too little real data keeps the current version", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		addTinyLLM(t, mr, "llm")
		c, err := mr.CreateCheckpoint(ctx, &model.Checkpoint{Principal: "team", Model: "llm"})
		require.NoError(t, err)
		assert.Equal(t, "group:team", c.Principal)
		assert.Equal(t, "kept", c.Status)
		assert.Empty(t, c.ID)
		assert.Contains(t, c.Gate, "keep: ")
	})
	t.Run("a checkpoint without a model is invalid", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		_, err := mr.CreateCheckpoint(ctx, &model.Checkpoint{Principal: "team"})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
	t.Run("a missing tool file is invalid", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		_, err := mr.CreateCheckpoint(ctx, &model.Checkpoint{Principal: "team", Model: "llm", Tools: []string{filepath.Join(t.TempDir(), "none.tool")}})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
	t.Run("an unknown principal is not found", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		addTinyLLM(t, mr, "llm")
		_, err := mr.CreateCheckpoint(ctx, &model.Checkpoint{Principal: "nobody", Model: "llm"})
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
}

func TestModelRunner_GetCheckpoint(t *testing.T) {
	ctx := context.Background()
	mr, _ := memoryRunner(t, seedTeam)
	id := commitVersion(t, mr, "team")
	t.Run("a committed version is a candidate", func(t *testing.T) {
		c, err := mr.GetCheckpoint(ctx, "team", id)
		require.NoError(t, err)
		assert.Equal(t, id, c.ID)
		assert.Equal(t, "group:team", c.Principal)
		assert.Equal(t, adapter.StatusCandidate, c.Status)
		assert.Equal(t, 2, c.Rank)
		assert.False(t, c.Active)
	})
	t.Run("an unknown version is not found", func(t *testing.T) {
		_, err := mr.GetCheckpoint(ctx, "team", "v999")
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
	t.Run("an id that leaves the registry is invalid", func(t *testing.T) {
		_, err := mr.GetCheckpoint(ctx, "team", "../x")
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
}

func TestModelRunner_ListCheckpoint(t *testing.T) {
	ctx := context.Background()
	t.Run("the versions with the active one marked", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		a := commitVersion(t, mr, "team")
		b := commitVersion(t, mr, "team")
		require.NoError(t, mr.ActivateCheckpoint(ctx, "team", a))
		cs, err := mr.ListCheckpoint(ctx, model.CheckpointFilter{Principal: "team"})
		require.NoError(t, err)
		require.Len(t, cs, 2)
		active := map[string]bool{}
		for _, c := range cs {
			active[c.ID] = c.Active
		}
		assert.Equal(t, map[string]bool{a: true, b: false}, active)
	})
	t.Run("a principal without versions has none", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		cs, err := mr.ListCheckpoint(ctx, model.CheckpointFilter{Principal: "team"})
		require.NoError(t, err)
		assert.Empty(t, cs)
	})
	t.Run("an unknown principal is not found", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		_, err := mr.ListCheckpoint(ctx, model.CheckpointFilter{Principal: "nobody"})
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
}

func TestModelRunner_ActivateCheckpoint(t *testing.T) {
	ctx := context.Background()
	mr, _ := memoryRunner(t, seedTeam)
	id := commitVersion(t, mr, "team")
	t.Run("a version becomes the active one", func(t *testing.T) {
		require.NoError(t, mr.ActivateCheckpoint(ctx, "team", id))
		c, err := mr.GetCheckpoint(ctx, "team", id)
		require.NoError(t, err)
		assert.True(t, c.Active)
		assert.Equal(t, adapter.StatusPromoted, c.Status)
	})
	t.Run("an unknown version is not found", func(t *testing.T) {
		assert.ErrorIs(t, mr.ActivateCheckpoint(ctx, "team", "v999"), model.ErrNotFound)
	})
}

func TestModelRunner_RollbackCheckpoint(t *testing.T) {
	ctx := context.Background()
	t.Run("the version before the active one is active again, then none", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		a := commitVersion(t, mr, "team")
		require.NoError(t, mr.ActivateCheckpoint(ctx, "team", a))
		b := commitVersion(t, mr, "team")
		require.NoError(t, mr.ActivateCheckpoint(ctx, "team", b))
		c, err := mr.RollbackCheckpoint(ctx, "team")
		require.NoError(t, err)
		assert.Equal(t, a, c.ID)
		assert.True(t, c.Active)
		c, err = mr.RollbackCheckpoint(ctx, "team")
		require.NoError(t, err)
		assert.Empty(t, c.ID)
		assert.Equal(t, "group:team", c.Principal)
	})
	t.Run("without an active version there is nothing to roll back", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		_, err := mr.RollbackCheckpoint(ctx, "team")
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
}

func Test_principalMonitor_checkpoint(t *testing.T) {
	mr, _ := memoryRunner(t, seedTeam)
	id := commitVersion(t, mr, "team")
	m, err := mr.memory()
	require.NoError(t, err)
	require.NoError(t, m.do(func(mgr *store.Manager) error {
		p, err := m.monitor(mgr, "team")
		require.NoError(t, err)
		t.Run("a version of the registry", func(t *testing.T) {
			c, err := p.checkpoint(id)
			require.NoError(t, err)
			assert.Equal(t, id, c.ID)
		})
		t.Run("an id with a path is invalid", func(t *testing.T) {
			_, err := p.checkpoint("a/b")
			assert.ErrorIs(t, err, model.ErrInvalid)
		})
		t.Run("a missing version is not found", func(t *testing.T) {
			_, err := p.checkpoint("v999")
			assert.ErrorIs(t, err, model.ErrNotFound)
		})
		return nil
	}))
}

func Test_checkpointFrom(t *testing.T) {
	created := time.UnixMilli(1234)
	m := adapter.Manifest{ID: "v1", Rank: 4, Status: adapter.StatusPromoted, Created: created, Reason: "gate passed"}
	m.Train.Epochs = 2
	t.Run("the active version", func(t *testing.T) {
		c := checkpointFrom("group:team", m, "v1")
		assert.Equal(t, model.Checkpoint{ID: "v1", Principal: "group:team", Rank: 4, Epochs: 2, Status: adapter.StatusPromoted, Active: true, Created: 1234, Gate: "gate passed"}, c)
	})
	t.Run("another version", func(t *testing.T) {
		assert.False(t, checkpointFrom("group:team", m, "v2").Active)
	})
}

func Test_toolGrammar(t *testing.T) {
	t.Run("without files the task is the prompt and there is no grammar", func(t *testing.T) {
		prompt, valid, err := toolGrammar(nil)
		require.NoError(t, err)
		assert.Equal(t, "list", prompt("list"))
		assert.Nil(t, valid)
	})
	t.Run("the tool files give the system prompt and the call grammar", func(t *testing.T) {
		prompt, valid, err := toolGrammar([]string{writeTool(t)})
		require.NoError(t, err)
		assert.Contains(t, prompt("open a.go"), "Task: open a.go")
		assert.True(t, valid("file open a.go"))
		assert.False(t, valid("file close a.go"))
	})
	t.Run("a missing file fails", func(t *testing.T) {
		_, _, err := toolGrammar([]string{filepath.Join(t.TempDir(), "none.tool")})
		assert.Error(t, err)
	})
}
