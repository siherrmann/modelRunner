package filler

import (
	"errors"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// FAIL_MARK makes failTok refuse to encode a text that contains it.
const FAIL_MARK = "#fail#"

// errTok is the error of failTok.
var errTok = errors.New("tokenizer failed")

// byteTok is the toy tokenizer of the tests: one token per byte (id = byte + 1000), decoding is the inverse.
type byteTok struct{}

func (byteTok) Encode(s string) ([]int32, error) {
	out := make([]int32, len(s))
	for i := 0; i < len(s); i++ {
		out[i] = int32(s[i]) + 1000
	}
	return out, nil
}

func (byteTok) Decode(toks []int32) (string, error) {
	b := make([]byte, len(toks))
	for i, t := range toks {
		b[i] = byte(t - 1000)
	}
	return string(b), nil
}

// failTok encodes like byteTok but fails on every text containing FAIL_MARK and on every decode.
type failTok struct{}

func (failTok) Encode(s string) ([]int32, error) {
	if strings.Contains(s, FAIL_MARK) {
		return nil, errTok
	}
	return byteTok{}.Encode(s)
}

func (failTok) Decode([]int32) (string, error) { return "", errTok }

// newFiller opens a store in a temporary directory and returns a filler on it with the byte tokenizer.
func newFiller(t *testing.T, chunk int) *Filler {
	t.Helper()
	dir := t.TempDir()
	mgr, err := store.OpenManager(dir, store.Config{Tokenizer: "test", Dim: 64})
	require.NoError(t, err)
	t.Cleanup(func() { _ = mgr.Close() })
	mem := store.NewMemories(mgr, dir, func(toks []int32) string { s, _ := byteTok{}.Decode(toks); return s })
	return &Filler{Mgr: mgr, Mem: mem, Enc: byteTok{}, Dec: byteTok{}, ChunkTokens: chunk, TurnTokens: func(u, a string) int { return len(u) + len(a) }}
}

func mustDecode(t []int32) string { s, _ := byteTok{}.Decode(t); return s }

// blocks counts the blocks of a memory's scope.
func blocks(pm *store.Memory) int64 {
	sn := pm.LexView()
	defer sn.Close()
	return sn.Blocks()
}

// newTeam creates the group "team" (admin boss) with alice as writer and bob as reader.
func newTeam(t *testing.T, f *Filler) {
	t.Helper()
	root := models.Principal{Roles: []string{models.RoleAdmin}}
	require.NoError(t, f.Mgr.CreatePrincipal(root, "team", "boss"))
	require.NoError(t, f.Mgr.CreateMember(root, "team", "alice", models.MemberWriter, true))
	require.NoError(t, f.Mgr.CreateMember(root, "team", "bob", models.MemberReader, true))
}

// userSession opens the write session of user with or without a structure index.
func userSession(t *testing.T, f *Filler, user string, withIndex bool, acting ...string) *Session {
	t.Helper()
	ctx, err := f.Mgr.Context(models.Principal{User: user, Acting: acting})
	require.NoError(t, err)
	pm := f.Mem.Person(user)
	require.NoError(t, pm.Stream.Load(ctx.UserScope()))
	upm, err := f.Mem.AttachPerson(user, ctx.UserScope(), withIndex)
	require.NoError(t, err)
	return f.Session(ctx, upm, pm.Stream)
}

// tokens encodes s with the byte tokenizer.
func tokens(s string) []int32 { t, _ := byteTok{}.Encode(s); return t }

// globalScope returns the global scope through a global-writer context.
func globalScope(t *testing.T, f *Filler) (*store.Context, *store.Scope) {
	t.Helper()
	c, err := f.Mgr.Context(models.Principal{Roles: []string{models.RoleGlobalWriter}})
	require.NoError(t, err)
	sc, err := c.WriteScope("global")
	require.NoError(t, err)
	return c, sc
}

// atom builds one source atom.
func atom(scope, origin string, seq int, text string) models.SourceAtom {
	return models.SourceAtom{Hash: origin + "#" + text, Text: text, Scope: scope, Origin: origin, Seq: seq}
}
