package store

import (
	"bytes"
	"io"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

func TestContext_Promote(t *testing.T) {
	yes := func(models.PromotionRequest) bool { return true }
	m, c := teamContext(t)
	add := func(to string, tok int32) models.Ref {
		r, _, err := c.AddTo(to, mkBlock(nil, 1, 4, tok), models.SourceMeta{Source: "s"})
		require.NoError(t, err)
		return r
	}
	own, team := add("", 10), add("team", 50)
	t.Run("the request shows what goes where", func(t *testing.T) {
		var got models.PromotionRequest
		_, err := c.Promote([]models.Ref{own}, "crew", func(r models.PromotionRequest) bool { got = r; return false })
		assert.ErrorIs(t, err, models.ErrNotAppro)
		assert.Equal(t, "alice", got.User)
		assert.Equal(t, "user:alice", got.From)
		require.Len(t, got.Blocks, 1)
		assert.Equal(t, own, got.Blocks[0].Ref)
	})
	t.Run("blocks of two principals", func(t *testing.T) {
		_, err := c.Promote([]models.Ref{own, team}, "crew", yes)
		assert.ErrorIs(t, err, models.ErrDenied)
	})
	t.Run("a principal into itself", func(t *testing.T) {
		_, err := c.Promote([]models.Ref{team}, "team", yes)
		assert.ErrorIs(t, err, models.ErrDenied)
	})
	t.Run("only an admin promotes the blocks of a group", func(t *testing.T) {
		require.NoError(t, m.CreateMember(models.Principal{User: "alice"}, "team", "bob", models.MemberWriter, false))
		_, err := contextOf(t, m, "bob", "team").Promote([]models.Ref{team}, "global", yes)
		assert.ErrorIs(t, err, models.ErrDenied)
		n, err := c.Promote([]models.Ref{team}, "global", yes)
		require.NoError(t, err)
		assert.Equal(t, 1, n)
	})
	t.Run("a block that is gone", func(t *testing.T) {
		gone := add("", 90)
		_, err := c.ForgetRefsIn("", []models.Ref{gone})
		require.NoError(t, err)
		_, err = c.Promote([]models.Ref{gone}, "crew", yes)
		assert.Error(t, err)
	})
}

func TestManager_DeleteUser(t *testing.T) {
	t.Run("an unknown user", func(t *testing.T) {
		m, _ := open(t, testCfg())
		_, err := m.DeleteUser(admin(), "nobody")
		assert.ErrorIs(t, err, models.ErrNoScope)
	})
	t.Run("a closed manager", func(t *testing.T) {
		m, _ := open(t, testCfg())
		contextOf(t, m, "alice")
		require.NoError(t, m.Close())
		_, err := m.DeleteUser(admin(), "alice")
		assert.ErrorIs(t, err, models.ErrClosed)
	})
}

func TestManager_DeletePrincipal(t *testing.T) {
	t.Run("a person is not deleted as a group", func(t *testing.T) {
		m, _ := teamContext(t)
		_, err := m.DeletePrincipal(admin(), "user:alice")
		assert.ErrorContains(t, err, "personal principal")
		_, err = m.GetPrincipal("user:alice")
		assert.NoError(t, err)
	})
}

func TestManager_exportPrincipal(t *testing.T) {
	t.Run("a principal without a store", func(t *testing.T) {
		m, _ := open(t, testCfg())
		assert.ErrorIs(t, m.exportPrincipal("group:none", io.Discard), models.ErrNoScope)
	})
}

func TestManager_ExportPrincipal(t *testing.T) {
	cfg := testCfg()
	m, _ := open(t, cfg)
	r := rand.New(rand.NewSource(9))
	require.NoError(t, m.CreatePrincipal(admin(), "exp", "alice"))
	ac, err := m.Context(models.Principal{User: "alice"})
	require.NoError(t, err)
	addTopic(t, ac, "exp", &cfg, r, 1, 10, 3)

	t.Run("a group by its id or bare name", func(t *testing.T) {
		for _, id := range []string{"group:exp", "exp"} {
			var buf bytes.Buffer
			require.NoError(t, m.ExportPrincipal(admin(), id, &buf))
			assert.Positive(t, buf.Len(), id)
		}
	})
	t.Run("a person", func(t *testing.T) {
		var buf bytes.Buffer
		require.NoError(t, m.ExportPrincipal(models.Principal{User: "alice"}, "user:alice", &buf))
		assert.Positive(t, buf.Len())
	})
	t.Run("another member's principal is denied", func(t *testing.T) {
		var buf bytes.Buffer
		assert.ErrorIs(t, m.ExportPrincipal(models.Principal{User: "bob"}, "group:exp", &buf), models.ErrDenied)
		assert.ErrorIs(t, m.ExportPrincipal(models.Principal{User: "bob"}, "user:alice", &buf), models.ErrDenied)
	})
	t.Run("an invalid id", func(t *testing.T) {
		assert.ErrorIs(t, m.ExportPrincipal(admin(), "user:", io.Discard), models.ErrBadID)
	})
}
