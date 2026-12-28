package store

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

func TestManager_Context(t *testing.T) {
	m, _ := teamContext(t)
	t.Run("a group named twice is one part", func(t *testing.T) {
		assert.Equal(t, []string{"group:team", "user:alice"}, contextOf(t, m, "alice", "team", "group:team").Principals())
	})
	t.Run("a group whose store cannot be opened", func(t *testing.T) {
		m, _ := open(t, testCfg())
		require.NoError(t, m.CreatePrincipal(models.Principal{User: "alice"}, "team", ""))
		require.NoError(t, m.Close())
		_, err := m.Context(models.Principal{User: "alice", Acting: []string{"team"}})
		assert.ErrorIs(t, err, models.ErrClosed)
	})
}

func TestContext_User(t *testing.T) {
	t.Run("named and anonymous", func(t *testing.T) {
		m, c := teamContext(t)
		assert.Equal(t, "alice", c.User())
		assert.Empty(t, contextOf(t, m, "").User())
	})
}

func TestContext_Principals(t *testing.T) {
	t.Run("groups in acting order, then the person", func(t *testing.T) {
		m, c := teamContext(t)
		assert.Equal(t, []string{"group:team", "group:crew", "user:alice"}, c.Principals())
		assert.Empty(t, contextOf(t, m, "").Principals())
	})
}

func TestContext_Groups(t *testing.T) {
	t.Run("the group scopes only", func(t *testing.T) {
		m, c := teamContext(t)
		team, err := m.PrincipalScope("team")
		require.NoError(t, err)
		crew, err := m.PrincipalScope("crew")
		require.NoError(t, err)
		assert.Equal(t, []*Scope{team, crew}, c.Groups())
	})
}

func TestContext_ScopeOf(t *testing.T) {
	m, c := teamContext(t)
	t.Run("global by both names", func(t *testing.T) {
		for _, n := range []string{"", "global"} {
			sc, err := c.ScopeOf(n)
			require.NoError(t, err)
			assert.Same(t, m.Global(), sc)
		}
	})
	t.Run("the person and a group", func(t *testing.T) {
		sc, err := c.ScopeOf("user:alice")
		require.NoError(t, err)
		assert.Same(t, c.UserScope(), sc)
		sc, err = c.ScopeOf("team")
		require.NoError(t, err)
		assert.Same(t, c.Groups()[0], sc)
	})
	t.Run("a principal that is not acting", func(t *testing.T) {
		_, err := c.ScopeOf("user:bob")
		assert.ErrorIs(t, err, models.ErrDenied)
	})
	t.Run("a member that was removed meanwhile", func(t *testing.T) {
		require.NoError(t, m.CreateMember(models.Principal{User: "alice"}, "team", "bob", models.MemberReader, false))
		bob := contextOf(t, m, "bob", "team")
		_, err := bob.ScopeOf("team")
		require.NoError(t, err)
		require.NoError(t, m.DeleteMember(models.Principal{User: "alice"}, "team", "bob"))
		_, err = bob.ScopeOf("team")
		assert.ErrorIs(t, err, models.ErrDenied)
	})
	t.Run("a context without the global scope", func(t *testing.T) {
		_, err := (&Context{m: m}).ScopeOf("global")
		assert.ErrorIs(t, err, models.ErrDenied)
	})
}

func TestContext_ScopeOfRef(t *testing.T) {
	t.Run("only blocks of the acting principals", func(t *testing.T) {
		m, c := teamContext(t)
		ref, _, err := c.AddTo("team", mkBlock(nil, 1, 4, 10), models.SourceMeta{Source: "s"})
		require.NoError(t, err)
		sc, err := c.ScopeOfRef(ref)
		require.NoError(t, err)
		assert.Same(t, c.Groups()[0], sc)
		_, err = contextOf(t, m, "bob").ScopeOfRef(ref)
		assert.ErrorIs(t, err, models.ErrDenied)
	})
}

func TestContext_WriteScope(t *testing.T) {
	m, c := teamContext(t)
	t.Run("the person by default", func(t *testing.T) {
		sc, err := c.WriteScope("")
		require.NoError(t, err)
		assert.Same(t, c.UserScope(), sc)
	})
	t.Run("global needs the role", func(t *testing.T) {
		_, err := c.WriteScope("global")
		assert.ErrorIs(t, err, models.ErrDenied)
		w, err := m.Context(models.Principal{User: "eve", Roles: []string{models.RoleGlobalWriter}})
		require.NoError(t, err)
		sc, err := w.WriteScope("global")
		require.NoError(t, err)
		assert.Same(t, m.Global(), sc)
	})
	t.Run("nobody writes anonymously", func(t *testing.T) {
		_, err := contextOf(t, m, "").WriteScope("")
		assert.ErrorIs(t, err, models.ErrDenied)
		_, err = contextOf(t, m, "").WriteScope("team")
		assert.ErrorIs(t, err, models.ErrDenied)
	})
}

func TestContext_Writer(t *testing.T) {
	t.Run("the member writes, except into the global scope", func(t *testing.T) {
		_, c := teamContext(t)
		assert.NotZero(t, c.Member())
		assert.Equal(t, c.Member(), c.Writer("team"))
		assert.Zero(t, c.Writer("global"))
	})
}

func TestContext_ForgetUserSource(t *testing.T) {
	t.Run("only the person's own copy goes", func(t *testing.T) {
		_, c := teamContext(t)
		own, _, err := c.AddTo("", mkBlock(nil, 1, 4, 10), models.SourceMeta{Source: "s"})
		require.NoError(t, err)
		team, _, err := c.AddTo("team", mkBlock(nil, 1, 4, 10), models.SourceMeta{Source: "s"})
		require.NoError(t, err)
		n, err := c.ForgetUserSource("s")
		require.NoError(t, err)
		assert.Equal(t, 1, n)
		assert.False(t, c.UserScope().Live(own))
		assert.True(t, c.Groups()[0].Live(team))
	})
}

func TestContext_ForgetSourceIn(t *testing.T) {
	t.Run("a reader may not delete", func(t *testing.T) {
		m, c := teamContext(t)
		_, _, err := c.AddTo("team", mkBlock(nil, 1, 4, 10), models.SourceMeta{Source: "s"})
		require.NoError(t, err)
		require.NoError(t, m.CreateMember(models.Principal{User: "alice"}, "team", "bob", models.MemberReader, false))
		_, err = contextOf(t, m, "bob", "team").ForgetSourceIn("team", "s")
		assert.ErrorIs(t, err, models.ErrDenied)
		n, err := c.ForgetSourceIn("team", "s")
		require.NoError(t, err)
		assert.Equal(t, 1, n)
	})
}

func TestContext_ForgetRefsIn(t *testing.T) {
	_, c := teamContext(t)
	ref, _, err := c.AddTo("team", mkBlock(nil, 1, 4, 10), models.SourceMeta{Source: "s"})
	require.NoError(t, err)
	t.Run("a target without write access", func(t *testing.T) {
		_, err := c.ForgetRefsIn("other", []models.Ref{ref})
		assert.ErrorIs(t, err, models.ErrDenied)
	})
	t.Run("a block of another scope than the target", func(t *testing.T) {
		_, err := c.ForgetRefsIn("crew", []models.Ref{ref})
		assert.ErrorIs(t, err, models.ErrDenied)
		assert.True(t, c.Groups()[0].Live(ref))
	})
	t.Run("the block goes", func(t *testing.T) {
		n, err := c.ForgetRefsIn("team", []models.Ref{ref})
		require.NoError(t, err)
		assert.Equal(t, 1, n)
		assert.False(t, c.Groups()[0].Live(ref))
	})
}

func TestContext_GlobalWriter(t *testing.T) {
	t.Run("with the role", func(t *testing.T) {
		m, _ := teamContext(t)
		c, err := m.Context(models.Principal{User: "eve", Roles: []string{models.RoleGlobalWriter}})
		require.NoError(t, err)
		sc, err := c.GlobalWriter()
		require.NoError(t, err)
		assert.Same(t, m.Global(), sc)
	})
	t.Run("without the role", func(t *testing.T) {
		_, c := teamContext(t)
		_, err := c.GlobalWriter()
		assert.ErrorIs(t, err, models.ErrDenied)
	})
}
