package modelrunner

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/model"
)

func TestModelRunner_CreateRollback(t *testing.T) {
	ctx := context.Background()
	t.Run("a dry run reports what a contributor rollback removes and removes nothing", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		r, err := mr.CreateRollback(ctx, &model.Rollback{Principal: "team", Contributor: "alice", DryRun: true})
		require.NoError(t, err)
		assert.Equal(t, 2, r.Removed)
		assert.Equal(t, int64(64), r.Tokens)
		assert.Empty(t, r.ID)
		p, err := mr.GetPrincipal(ctx, "team")
		require.NoError(t, err)
		assert.Equal(t, int64(2), p.Blocks)
	})
	t.Run("a contributor rollback removes what the member wrote", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		r, err := mr.CreateRollback(ctx, &model.Rollback{Principal: "team", Contributor: "alice", Reason: "test"})
		require.NoError(t, err)
		assert.Equal(t, 2, r.Removed)
		assert.NotEmpty(t, r.ID)
		assert.NotZero(t, r.Created)
		p, err := mr.GetPrincipal(ctx, "team")
		require.NoError(t, err)
		assert.Zero(t, p.Blocks)
	})
	t.Run("a rollback to epoch 0 empties the principal", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		zero := uint64(0)
		r, err := mr.CreateRollback(ctx, &model.Rollback{Principal: "user:alice", ToEpoch: &zero})
		require.NoError(t, err)
		assert.Equal(t, 4, r.Removed)
	})
	t.Run("a reader may not roll a group back", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		_, err := mr.CreateRollback(ctx, &model.Rollback{Principal: "team", Contributor: "alice", User: "bob"})
		assert.Error(t, err)
	})
	t.Run("a rollback without a principal is invalid", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		_, err := mr.CreateRollback(ctx, &model.Rollback{Contributor: "alice"})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
}

func TestModelRunner_ListRollback(t *testing.T) {
	ctx := context.Background()
	t.Run("the finished rollbacks of a principal", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		zero := uint64(0)
		_, err := mr.CreateRollback(ctx, &model.Rollback{Principal: "team", ToEpoch: &zero, Reason: "reset"})
		require.NoError(t, err)
		rs, err := mr.ListRollback(ctx, model.RollbackFilter{Principal: "team"})
		require.NoError(t, err)
		require.Len(t, rs, 1)
		assert.Equal(t, "group:team", rs[0].Principal)
		assert.Equal(t, "reset", rs[0].Reason)
		require.NotNil(t, rs[0].ToEpoch)
		assert.Equal(t, uint64(0), *rs[0].ToEpoch)
		assert.Equal(t, 2, rs[0].Removed)
	})
	t.Run("a principal without rollbacks has none", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		rs, err := mr.ListRollback(ctx, model.RollbackFilter{Principal: "team"})
		require.NoError(t, err)
		assert.Empty(t, rs)
	})
	t.Run("an unknown principal is not found", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		_, err := mr.ListRollback(ctx, model.RollbackFilter{Principal: "nobody"})
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
}

func TestModelRunner_ResumeRollback(t *testing.T) {
	ctx := context.Background()
	t.Run("nothing interrupted is nothing to do", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		assert.NoError(t, mr.ResumeRollback(ctx))
	})
	t.Run("a directory without a store is not found", func(t *testing.T) {
		assert.ErrorIs(t, openMemory(t, t.TempDir()).ResumeRollback(ctx), model.ErrNotFound)
	})
}
