package worker

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestClozeConfig_fill(t *testing.T) {
	t.Run("defaults", func(t *testing.T) {
		var c ClozeConfig
		c.fill()
		assert.Equal(t, ClozeConfig{MaxItems: 96, MinWords: 24, TargetWords: 14}, c)
	})
}

func TestUserAuthored(t *testing.T) {
	for name, tc := range map[string]struct {
		text string
		want []string
	}{
		"a document is one span":                  {"plain text", []string{"plain text"}},
		"only the user's side of an exchange":     {"User: one\nAssistant: two\n\nUser: three\nAssistant: four", []string{"one", "three"}},
		"a question that was not answered yet":    {"User: one\nAssistant: two\n\nUser: three", []string{"one", "three"}},
		"a block that starts inside an answer":    {"rest of an answer\nUser: next\nAssistant: ok", []string{"next"}},
		"a block that holds only an answer":       {"Assistant: model words", nil},
		"an answer is never taken for a question": {"Assistant: one\nAssistant: two\n\nUser: q\nAssistant: a", []string{"q"}},
	} {
		t.Run(name, func(t *testing.T) { assert.Equal(t, tc.want, UserAuthored(tc.text)) })
	}
}

func TestBuildFrozen(t *testing.T) {
	t.Run("a unit that is too short gives no item", func(t *testing.T) {
		f := BuildFrozen("p", []PrincipalUnit{{Ref: 1, Train: true, Text: strings.Repeat("w ", 23)}, {Ref: 2, Train: true, Text: strings.Repeat("w ", 24)}}, 1, ClozeConfig{})
		require.Len(t, f.Items, 1)
		assert.Equal(t, uint64(2), f.Items[0].Unit)
	})
	t.Run("at most half of a unit is masked and nothing is lost", func(t *testing.T) {
		f := BuildFrozen("p", []PrincipalUnit{{Ref: 1, Train: true, Text: "a b c d e f"}}, 1, ClozeConfig{MinWords: 2})
		require.Len(t, f.Items, 1)
		assert.Equal(t, ClozeItem{Unit: 1, Prefix: "a b c", Target: " d e f"}, f.Items[0])
	})
}

func TestFrozenSet_Save(t *testing.T) {
	f := frozenOf(t, 1, 1)
	t.Run("an empty set is refused", func(t *testing.T) {
		dir := t.TempDir()
		assert.ErrorContains(t, (&FrozenSet{ID: "x"}).Save(dir), "no items")
		assert.Empty(t, FrozenIDs(dir))
	})
	t.Run("a file in place of the directory is an error", func(t *testing.T) {
		dir := t.TempDir()
		fileAt(t, dir, "frozen")
		assert.Error(t, f.Save(dir))
	})
	t.Run("a failed write leaves no set", func(t *testing.T) {
		dir := t.TempDir()
		dirAt(t, dir, "frozen", f.ID+".json.tmp")
		assert.Error(t, f.Save(dir))
		assert.Empty(t, FrozenIDs(dir))
	})
}

func TestLoadFrozen(t *testing.T) {
	t.Run("a missing set", func(t *testing.T) {
		_, err := LoadFrozen(t.TempDir(), "x")
		assert.ErrorIs(t, err, os.ErrNotExist)
	})
	t.Run("a damaged file", func(t *testing.T) {
		dir := t.TempDir()
		fileAt(t, dir, "frozen", "x.json")
		_, err := LoadFrozen(dir, "x")
		assert.Error(t, err)
	})
}

func TestLatestFrozen(t *testing.T) {
	t.Run("the newest file, not the greatest id", func(t *testing.T) {
		dir := t.TempDir()
		old, newer := frozenOf(t, 9, 1), frozenOf(t, 1, 2)
		require.NoError(t, old.Save(dir))
		require.NoError(t, newer.Save(dir))
		past := time.Now().Add(-time.Hour)
		p := filepath.Join(dir, "frozen", old.ID+".json")
		require.NoError(t, os.Chmod(p, 0o600))
		require.NoError(t, os.Chtimes(p, past, past))
		assert.Equal(t, []string{old.ID, newer.ID}, FrozenIDs(dir))
		f, err := LatestFrozen(dir)
		require.NoError(t, err)
		assert.Equal(t, newer.ID, f.ID)
	})
	t.Run("none", func(t *testing.T) {
		f, err := LatestFrozen(t.TempDir())
		require.NoError(t, err)
		assert.Nil(t, f)
	})
}

func TestDropFrozenAfter(t *testing.T) {
	t.Run("a set of the epoch itself stays", func(t *testing.T) {
		dir := t.TempDir()
		f := frozenOf(t, 5, 1)
		require.NoError(t, f.Save(dir))
		gone, err := DropFrozenAfter(dir, 5)
		require.NoError(t, err)
		assert.Empty(t, gone)
		gone, err = DropFrozenAfter(dir, 4)
		require.NoError(t, err)
		assert.Equal(t, []string{f.ID}, gone)
	})
	t.Run("a set whose epoch cannot be read is an error", func(t *testing.T) {
		dir := t.TempDir()
		fileAt(t, dir, "frozen", "x.json")
		_, err := DropFrozenAfter(dir, 5)
		assert.Error(t, err)
	})
}

func TestDropFrozenWith(t *testing.T) {
	dir := t.TempDir()
	f, keep := frozenOf(t, 5, 1), frozenOf(t, 5, 2)
	require.NoError(t, f.Save(dir))
	require.NoError(t, keep.Save(dir))
	t.Run("removes exactly this set although it is read-only", func(t *testing.T) {
		ok, err := DropFrozenWith(dir, f.ID)
		require.NoError(t, err)
		assert.True(t, ok)
		assert.Equal(t, []string{keep.ID}, FrozenIDs(dir))
	})
	t.Run("a set that is gone already is no error", func(t *testing.T) {
		ok, err := DropFrozenWith(dir, f.ID)
		require.NoError(t, err)
		assert.False(t, ok)
	})
}
