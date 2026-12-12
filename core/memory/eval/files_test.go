package eval

import (
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestReadFiles(t *testing.T) {
	t.Run("the readable files in order", func(t *testing.T) {
		d := t.TempDir()
		putFile(t, d, "a.txt", "A")
		putFile(t, d, "b.txt", "B")
		assert.Equal(t, []string{"B", "A"}, ReadFiles([]string{filepath.Join(d, "b.txt"), filepath.Join(d, "none"), filepath.Join(d, "a.txt")}))
	})
	t.Run("nothing", func(t *testing.T) {
		assert.Empty(t, ReadFiles(nil))
	})
}

func TestGlob(t *testing.T) {
	t.Run("sorted matches", func(t *testing.T) {
		d := t.TempDir()
		putFile(t, d, "b.md", "x")
		putFile(t, d, "a.md", "x")
		putFile(t, d, "c.txt", "x")
		assert.Equal(t, []string{filepath.Join(d, "a.md"), filepath.Join(d, "b.md")}, Glob(filepath.Join(d, "*.md")))
	})
	t.Run("a bad pattern matches nothing", func(t *testing.T) {
		assert.Empty(t, Glob("["))
	})
}
