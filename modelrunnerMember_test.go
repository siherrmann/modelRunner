package modelrunner

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/store"
	"github.com/siherrmann/modelrunner/model"
)

func TestModelRunner_CreateMember(t *testing.T) {
	ctx := context.Background()
	t.Run("a member is added and trains by default", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		mb, err := mr.CreateMember(ctx, &model.Member{Principal: "team", User: "carol", Role: model.ROLE_WRITER})
		require.NoError(t, err)
		assert.Equal(t, "group:team", mb.Principal)
		assert.Equal(t, "writer", mb.Role)
		require.NotNil(t, mb.Train)
		assert.True(t, *mb.Train)
	})
	t.Run("a member may be kept out of training", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		off := false
		mb, err := mr.CreateMember(ctx, &model.Member{Principal: "team", User: "carol", Role: model.ROLE_READER, Train: &off})
		require.NoError(t, err)
		assert.False(t, *mb.Train)
	})
	t.Run("a member already there exists", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		_, err := mr.CreateMember(ctx, &model.Member{Principal: "team", User: "bob", Role: model.ROLE_WRITER})
		assert.ErrorIs(t, err, model.ErrExists)
	})
	t.Run("a member without a role is invalid", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		_, err := mr.CreateMember(ctx, &model.Member{Principal: "team", User: "carol"})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
	t.Run("an unknown role is invalid", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		_, err := mr.CreateMember(ctx, &model.Member{Principal: "team", User: "carol", Role: "boss"})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
	t.Run("an unknown group is not found", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		_, err := mr.CreateMember(ctx, &model.Member{Principal: "nobody", User: "carol", Role: model.ROLE_READER})
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
}

func TestModelRunner_UpdateMember(t *testing.T) {
	ctx := context.Background()
	t.Run("the role and the train flag change", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		off := false
		mb, err := mr.UpdateMember(ctx, &model.Member{Principal: "team", User: "bob", Role: model.ROLE_ADMIN, Train: &off})
		require.NoError(t, err)
		assert.Equal(t, "admin", mb.Role)
		assert.False(t, *mb.Train)
	})
	t.Run("without a role only the train flag changes", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		off := false
		mb, err := mr.UpdateMember(ctx, &model.Member{Principal: "team", User: "bob", Train: &off})
		require.NoError(t, err)
		assert.Equal(t, "reader", mb.Role)
		assert.False(t, *mb.Train)
	})
	t.Run("a user who is no member is not found", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		_, err := mr.UpdateMember(ctx, &model.Member{Principal: "team", User: "carol", Role: model.ROLE_ADMIN})
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
	t.Run("the last admin is not demoted", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		_, err := mr.UpdateMember(ctx, &model.Member{Principal: "team", User: "alice", Role: model.ROLE_READER})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
}

func TestModelRunner_DeleteMember(t *testing.T) {
	ctx := context.Background()
	t.Run("a removed member is a former member", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		require.NoError(t, mr.DeleteMember(ctx, "team", "bob"))
		p, err := mr.GetPrincipal(ctx, "team")
		require.NoError(t, err)
		assert.Len(t, p.Members, 1)
		require.Len(t, p.Former, 1)
		assert.Equal(t, "bob", p.Former[0].User)
	})
	t.Run("the last admin is not removed", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		assert.ErrorIs(t, mr.DeleteMember(ctx, "team", "alice"), model.ErrInvalid)
	})
}

func TestModelRunner_ListMember(t *testing.T) {
	ctx := context.Background()
	t.Run("members first, then the former ones", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		_, err := mr.CreateMember(ctx, &model.Member{Principal: "team", User: "carol", Role: model.ROLE_WRITER})
		require.NoError(t, err)
		require.NoError(t, mr.DeleteMember(ctx, "team", "bob"))
		ms, err := mr.ListMember(ctx, model.MemberFilter{Principal: "team"})
		require.NoError(t, err)
		require.Len(t, ms, 3)
		assert.Zero(t, ms[0].Gone)
		assert.Zero(t, ms[1].Gone)
		assert.Equal(t, "bob", ms[2].User)
		assert.NotZero(t, ms[2].Gone)
	})
	t.Run("a filter without a principal is invalid", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		_, err := mr.ListMember(ctx, model.MemberFilter{})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
}

func Test_memberOf(t *testing.T) {
	mr, _ := memoryRunner(t, seedTeam)
	m, err := mr.memory()
	require.NoError(t, err)
	require.NoError(t, m.do(func(mgr *store.Manager) error {
		t.Run("a current member", func(t *testing.T) {
			mb, err := memberOf(mgr, "group:team", "bob")
			require.NoError(t, err)
			assert.Equal(t, "reader", mb.Role)
		})
		t.Run("a user who is no member is not found", func(t *testing.T) {
			_, err := memberOf(mgr, "group:team", "carol")
			assert.ErrorIs(t, err, model.ErrNotFound)
		})
		return nil
	}))
}
