package p2b

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestCollectFiles(t *testing.T) {
	t.Run("sorted text files of a usable size outside of skipped directories", func(t *testing.T) {
		dir := t.TempDir()
		body := strings.Repeat("text ", 60)
		writeTree(t, dir, map[string]string{"b.go": body, "a/x.MD": body, "a/y.txt": body, "a/z.png": body, "small.md": "tiny",
			"big.txt": strings.Repeat("x", 300000), "vendor/v.go": body, ".git/g.txt": body, "a/node_modules/n.md": body})
		assert.Equal(t, []string{filepath.Join(dir, "a", "x.MD"), filepath.Join(dir, "a", "y.txt"), filepath.Join(dir, "b.go")}, CollectFiles(dir))
	})
	t.Run("a missing root has no files", func(t *testing.T) {
		assert.Empty(t, CollectFiles(filepath.Join(t.TempDir(), "none")))
	})
}

func TestLoadCorpus(t *testing.T) {
	t.Run("the units tile the token stream and name their files", func(t *testing.T) {
		c := LoadCorpus(topicTree(t), 1)
		require.Greater(t, c.N(), 60)
		assert.Equal(t, 10, c.NFiles)
		assert.Equal(t, "part0/sub/doc0.md", c.Files[0])
		end := int32(0)
		for i := 0; i < c.N(); i++ {
			assert.Equal(t, end, c.Start[i])
			end = c.End[i]
		}
		assert.Equal(t, len(c.Toks), int(end))
		// the coined word of document 4, paragraph 7 is found in units of that document only
		want, n := coin(407), 0
		for i := 0; i < c.N(); i++ {
			for _, w := range c.Terms[i] {
				if c.Words[w] == want {
					n++
					assert.Equal(t, topicFile(4), c.Files[c.Src[i]])
				}
			}
		}
		assert.Positive(t, n)
	})
	t.Run("an empty tree is an empty corpus", func(t *testing.T) {
		c := LoadCorpus(t.TempDir(), 1)
		assert.Zero(t, c.N())
		assert.Empty(t, c.Files)
	})
	t.Run("feeding stops above the size limit", func(t *testing.T) {
		c := LoadCorpus(topicTree(t), 0)
		assert.Equal(t, 1, c.NFiles, "the file that passes the limit is the last one")
	})
}

func TestCorpus_Save(t *testing.T) {
	c := wordCorpus([]string{"a.go"}, []int32{0}, []string{"alpha", "beta"})
	t.Run("a saved corpus is read back", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "c.gob")
		require.NoError(t, c.Save(p))
		got, err := LoadCached(p)
		require.NoError(t, err)
		assert.Equal(t, c, got)
	})
	t.Run("a path that cannot be written is an error", func(t *testing.T) {
		assert.Error(t, c.Save(filepath.Join(t.TempDir(), "none", "c.gob")))
	})
}

func TestLoadCached(t *testing.T) {
	t.Run("a missing cache is an error", func(t *testing.T) {
		_, err := LoadCached(filepath.Join(t.TempDir(), "none"))
		assert.ErrorIs(t, err, os.ErrNotExist)
	})
	t.Run("a damaged cache is an error", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "c.gob")
		require.NoError(t, os.WriteFile(p, []byte("no gob"), 0o600))
		c, err := LoadCached(p)
		assert.Error(t, err)
		assert.Nil(t, c)
	})
}

func TestOpen(t *testing.T) {
	root := t.TempDir()
	writeTree(t, root, map[string]string{"a.md": strings.Repeat("harbour orchard foundry ", 40)})
	t.Run("without a cache the tree is fed", func(t *testing.T) {
		assert.Equal(t, []string{"a.md"}, Open(root, 1, "").Files)
	})
	t.Run("the cache is written once and then used", func(t *testing.T) {
		cache := filepath.Join(t.TempDir(), "c.gob")
		Open(root, 1, cache)
		c, err := LoadCached(cache)
		require.NoError(t, err)
		c.Files = []string{"from the cache"}
		require.NoError(t, c.Save(cache))
		assert.Equal(t, []string{"from the cache"}, Open(root, 1, cache).Files)
	})
	t.Run("a cache of another root or size is replaced", func(t *testing.T) {
		cache := filepath.Join(t.TempDir(), "c.gob")
		require.NoError(t, (&Corpus{Root: "elsewhere", MaxMB: 1, Files: []string{"old"}}).Save(cache))
		assert.Equal(t, []string{"a.md"}, Open(root, 1, cache).Files)
		assert.Equal(t, []string{"a.md"}, Open(root, 2, cache).Files)
		c, err := LoadCached(cache)
		require.NoError(t, err)
		assert.Equal(t, 2, c.MaxMB)
	})
	t.Run("a cache that cannot be written does not hide the corpus", func(t *testing.T) {
		assert.Equal(t, []string{"a.md"}, Open(root, 1, filepath.Join(t.TempDir(), "none", "c.gob")).Files)
	})
}

func TestTopics(t *testing.T) {
	fine, coarse := []int32{0, 1, 2, 3}, []int32{1, 0, 1, 0}
	t.Run("the first level with large enough groups", func(t *testing.T) {
		assert.Equal(t, [][]int32{{1, 3}, {0, 2}}, Topics([][]int32{fine, coarse}, 2))
	})
	t.Run("no level is large enough", func(t *testing.T) {
		assert.Nil(t, Topics([][]int32{fine, coarse}, 3))
	})
}
