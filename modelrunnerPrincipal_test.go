package modelrunner

import (
	"bytes"
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
	"github.com/siherrmann/modelrunner/model"
)

func TestModelRunner_CreatePrincipal(t *testing.T) {
	ctx := context.Background()
	t.Run("a group is created with its first admin", func(t *testing.T) {
		mr, _ := memoryRunner(t, nil)
		p, err := mr.CreatePrincipal(ctx, &model.Principal{ID: "ops", Admin: "carol"})
		require.NoError(t, err)
		assert.Equal(t, "group:ops", p.ID)
		assert.Equal(t, "carol", p.Admin)
		require.Len(t, p.Members, 1)
		assert.Equal(t, "admin", p.Members[0].Role)
	})
	t.Run("an existing group exists", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		_, err := mr.CreatePrincipal(ctx, &model.Principal{ID: "group:team", Admin: "carol"})
		assert.ErrorIs(t, err, model.ErrExists)
	})
	t.Run("a person is not created", func(t *testing.T) {
		mr, _ := memoryRunner(t, nil)
		_, err := mr.CreatePrincipal(ctx, &model.Principal{ID: "user:carol", Admin: "carol"})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
	t.Run("a group without an admin is invalid", func(t *testing.T) {
		mr, _ := memoryRunner(t, nil)
		_, err := mr.CreatePrincipal(ctx, &model.Principal{ID: "ops"})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
	t.Run("without a memory directory the call is invalid", func(t *testing.T) {
		_, err := testRunner(t).CreatePrincipal(ctx, &model.Principal{ID: "ops", Admin: "carol"})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
	t.Run("a directory without a store is not found", func(t *testing.T) {
		_, err := openMemory(t, t.TempDir()).CreatePrincipal(ctx, &model.Principal{ID: "ops", Admin: "carol"})
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
}

func TestModelRunner_DeletePrincipal(t *testing.T) {
	ctx := context.Background()
	t.Run("a group is deleted with its store", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		require.NoError(t, mr.DeletePrincipal(ctx, "team"))
		_, err := mr.GetPrincipal(ctx, "team")
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
	t.Run("an unknown group is not found", func(t *testing.T) {
		mr, _ := memoryRunner(t, nil)
		assert.ErrorIs(t, mr.DeletePrincipal(ctx, "group:nobody"), model.ErrNotFound)
	})
}

func TestModelRunner_GetPrincipal(t *testing.T) {
	ctx := context.Background()
	mr, _ := memoryRunner(t, seedTeam)
	t.Run("a group has its members and its size", func(t *testing.T) {
		p, err := mr.GetPrincipal(ctx, "team")
		require.NoError(t, err)
		assert.Equal(t, "group:team", p.ID)
		assert.Equal(t, "alice", p.Admin)
		assert.Len(t, p.Members, 2)
		assert.Equal(t, int64(2), p.Blocks)
		assert.Equal(t, int64(64), p.Tokens)
	})
	t.Run("a person has the size of its stream", func(t *testing.T) {
		p, err := mr.GetPrincipal(ctx, "user:alice")
		require.NoError(t, err)
		assert.Equal(t, int64(4), p.Blocks)
	})
	t.Run("an unknown principal is not found", func(t *testing.T) {
		_, err := mr.GetPrincipal(ctx, "group:nobody")
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
}

func TestModelRunner_ListPrincipal(t *testing.T) {
	ctx := context.Background()
	mr, _ := memoryRunner(t, seedTeam)
	t.Run("all principals without a user", func(t *testing.T) {
		ps, err := mr.ListPrincipal(ctx, model.PrincipalFilter{})
		require.NoError(t, err)
		var ids []string
		for _, p := range ps {
			ids = append(ids, p.ID)
		}
		assert.Contains(t, ids, "group:team")
		assert.Contains(t, ids, "user:alice")
	})
	t.Run("the principals of a user", func(t *testing.T) {
		ps, err := mr.ListPrincipal(ctx, model.PrincipalFilter{User: "bob"})
		require.NoError(t, err)
		var ids []string
		for _, p := range ps {
			ids = append(ids, p.ID)
		}
		assert.Contains(t, ids, "group:team")
		assert.NotContains(t, ids, "user:alice")
	})
	t.Run("a user of no principal has none", func(t *testing.T) {
		ps, err := mr.ListPrincipal(ctx, model.PrincipalFilter{User: "nobody"})
		require.NoError(t, err)
		assert.NotNil(t, ps)
		for _, p := range ps {
			assert.NotEqual(t, "group:team", p.ID)
		}
	})
}

func TestModelRunner_ExportPrincipal(t *testing.T) {
	ctx := context.Background()
	mr, _ := memoryRunner(t, seedTeam)
	t.Run("a group is written as a tar stream", func(t *testing.T) {
		var b bytes.Buffer
		require.NoError(t, mr.ExportPrincipal(ctx, "team", &b))
		assert.Greater(t, b.Len(), 512)
	})
	t.Run("a person is written as a tar stream", func(t *testing.T) {
		var b bytes.Buffer
		require.NoError(t, mr.ExportPrincipal(ctx, "user:alice", &b))
		assert.Greater(t, b.Len(), 512)
	})
	t.Run("an unknown group is not found", func(t *testing.T) {
		var b bytes.Buffer
		assert.ErrorIs(t, mr.ExportPrincipal(ctx, "group:nobody", &b), model.ErrNotFound)
	})
}

func Test_principalOf(t *testing.T) {
	mr, _ := memoryRunner(t, seedTeam)
	m, err := mr.memory()
	require.NoError(t, err)
	require.NoError(t, m.do(func(mgr *store.Manager) error {
		t.Run("a known principal", func(t *testing.T) {
			p, err := principalOf(mgr, "group:team")
			require.NoError(t, err)
			assert.Equal(t, "group:team", p.ID)
		})
		t.Run("an unknown principal is no principal", func(t *testing.T) {
			_, err := principalOf(mgr, "group:nobody")
			assert.ErrorIs(t, err, models.ErrNoPrincipal)
		})
		return nil
	}))
}

func Test_principalFrom(t *testing.T) {
	mr, _ := memoryRunner(t, seedTeam)
	m, err := mr.memory()
	require.NoError(t, err)
	require.NoError(t, m.do(func(mgr *store.Manager) error {
		t.Run("members, former members and the first admin", func(t *testing.T) {
			pi := models.PrincipalInfo{ID: "group:team", Kind: models.KindGroup,
				Members: []models.Member{{User: "bob", Role: models.MemberReader}, {User: "alice", Role: models.MemberAdmin}, {User: "dan", Role: models.MemberAdmin}},
				Former:  []models.Member{{User: "eve", Role: models.MemberWriter, Gone: 5}}}
			p := principalFrom(mgr, pi)
			assert.Equal(t, "alice", p.Admin)
			assert.Len(t, p.Members, 3)
			require.Len(t, p.Former, 1)
			assert.Equal(t, int64(5), p.Former[0].Gone)
			assert.Equal(t, int64(2), p.Blocks)
		})
		t.Run("a principal without a store has size 0", func(t *testing.T) {
			p := principalFrom(mgr, models.PrincipalInfo{ID: "group:ghost"})
			assert.Zero(t, p.Blocks)
		})
		return nil
	}))
}

func Test_memberFrom(t *testing.T) {
	t.Run("the member of the principal with its train flag", func(t *testing.T) {
		mb := memberFrom("group:team", models.Member{User: "bob", Role: models.MemberWriter, Train: false, ID: 3, Added: 7})
		assert.Equal(t, "group:team", mb.Principal)
		assert.Equal(t, "bob", mb.User)
		assert.Equal(t, "writer", mb.Role)
		require.NotNil(t, mb.Train)
		assert.False(t, *mb.Train)
		assert.Equal(t, uint32(3), mb.ID)
		assert.Equal(t, int64(7), mb.Added)
	})
}
