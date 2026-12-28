package store

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

func TestManager_CreatePrincipal(t *testing.T) {
	alice := models.Principal{User: "alice"}
	t.Run("a bad name", func(t *testing.T) {
		m, _ := open(t, testCfg())
		assert.ErrorIs(t, m.CreatePrincipal(alice, "a/b", ""), models.ErrBadID)
	})
	t.Run("somebody has to be the admin", func(t *testing.T) {
		m, _ := open(t, testCfg())
		assert.ErrorIs(t, m.CreatePrincipal(models.Principal{}, "team", ""), models.ErrDenied)
		assert.ErrorIs(t, m.CreatePrincipal(admin(), "team", "../x"), models.ErrDenied)
	})
	t.Run("only the system admin names somebody else", func(t *testing.T) {
		m, _ := open(t, testCfg())
		assert.ErrorIs(t, m.CreatePrincipal(alice, "team", "bob"), models.ErrDenied)
		require.NoError(t, m.CreatePrincipal(admin(), "team", "bob"))
		assert.True(t, m.CanAdmin("bob", "group:team"))
	})
	t.Run("a closed manager", func(t *testing.T) {
		m, _ := open(t, testCfg())
		require.NoError(t, m.Close())
		assert.ErrorIs(t, m.CreatePrincipal(alice, "team", ""), models.ErrClosed)
	})
}

func TestManager_CreateMember(t *testing.T) {
	m, _ := teamContext(t)
	alice := models.Principal{User: "alice"}
	t.Run("a bad role or name", func(t *testing.T) {
		assert.ErrorIs(t, m.CreateMember(alice, "team", "bob", models.MemberRole("king"), false), models.ErrBadID)
		assert.ErrorIs(t, m.CreateMember(alice, "team", "../x", models.MemberReader, false), models.ErrBadID)
	})
	t.Run("an unknown group", func(t *testing.T) {
		assert.ErrorIs(t, m.CreateMember(admin(), "none", "bob", models.MemberReader, false), models.ErrNoPrincipal)
	})
	t.Run("a person has no members", func(t *testing.T) {
		assert.ErrorContains(t, m.CreateMember(admin(), "user:alice", "bob", models.MemberReader, false), "personal principal")
	})
}

func TestManager_SetRole(t *testing.T) {
	m, _ := teamContext(t)
	alice := models.Principal{User: "alice"}
	t.Run("not a member", func(t *testing.T) {
		assert.ErrorIs(t, m.SetRole(alice, "team", "bob", models.MemberWriter), models.ErrNoPrincipal)
	})
	t.Run("the training flag stays", func(t *testing.T) {
		require.NoError(t, m.CreateMember(alice, "team", "bob", models.MemberWriter, true))
		require.NoError(t, m.SetRole(alice, "team", "bob", models.MemberAdmin))
		assert.True(t, m.CanAdmin("bob", "group:team"))
		assert.True(t, m.MayTrain("bob", "group:team"))
	})
}

func TestManager_SetTrain(t *testing.T) {
	t.Run("not a member", func(t *testing.T) {
		m, _ := teamContext(t)
		assert.ErrorIs(t, m.SetTrain(models.Principal{User: "alice"}, "team", "bob", true), models.ErrNoPrincipal)
	})
}

func TestManager_DeleteMember(t *testing.T) {
	m, _ := teamContext(t)
	alice := models.Principal{User: "alice"}
	require.NoError(t, m.CreateMember(alice, "team", "bob", models.MemberWriter, false))
	require.NoError(t, m.CreateMember(alice, "team", "carol", models.MemberReader, false))
	t.Run("a writer removes nobody else", func(t *testing.T) {
		assert.ErrorIs(t, m.DeleteMember(models.Principal{User: "bob"}, "team", "carol"), models.ErrDenied)
		assert.True(t, m.CanRead("carol", "group:team"))
	})
	t.Run("a member may leave", func(t *testing.T) {
		require.NoError(t, m.DeleteMember(models.Principal{User: "carol"}, "team", "carol"))
		assert.False(t, m.CanRead("carol", "group:team"))
	})
	t.Run("not a member", func(t *testing.T) {
		assert.ErrorIs(t, m.DeleteMember(alice, "team", "dave"), models.ErrNoPrincipal)
	})
	t.Run("an unknown group", func(t *testing.T) {
		assert.ErrorIs(t, m.DeleteMember(admin(), "none", "bob"), models.ErrNoPrincipal)
	})
}

func TestManager_PrincipalDir(t *testing.T) {
	m, _ := teamContext(t)
	t.Run("created on demand below the root", func(t *testing.T) {
		d, err := m.PrincipalDir("team")
		require.NoError(t, err)
		assert.DirExists(t, d)
		assert.Equal(t, PrincipalDirOf(m.Root(), "group:team"), d)
	})
	t.Run("a bad id", func(t *testing.T) {
		_, err := m.PrincipalDir("user:../x")
		assert.ErrorIs(t, err, models.ErrBadID)
	})
}

func TestManager_PrincipalScope(t *testing.T) {
	t.Run("an unknown principal gets no store", func(t *testing.T) {
		m, _ := teamContext(t)
		_, err := m.PrincipalScope("none")
		assert.ErrorIs(t, err, models.ErrNoPrincipal)
	})
}
