package eval

import (
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/brain"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

func TestRepoRoot(t *testing.T) {
	t.Run("the nearest ancestor whose go.mod declares modelrunner", func(t *testing.T) {
		root := fakeRepo(t)
		sub := filepath.Join(root, "core", "memory", "store")
		got, err := RepoRoot(sub)
		require.NoError(t, err)
		assert.Equal(t, root, got)
		got, err = RepoRoot(root)
		require.NoError(t, err)
		assert.Equal(t, root, got)
	})

	t.Run("a go.mod of another module is passed over", func(t *testing.T) {
		root := fakeRepo(t)
		putFile(t, root, "core/memory/tool/go.mod", "module example.com/tool\n\ngo 1.22\n")
		got, err := RepoRoot(filepath.Join(root, "core", "memory", "tool"))
		require.NoError(t, err)
		assert.Equal(t, root, got)
	})

	t.Run("a sibling project is not inside the repository", func(t *testing.T) {
		root := fakeRepo(t)
		_, err := RepoRoot(filepath.Join(filepath.Dir(root), "coder", "core"))
		assert.ErrorIs(t, err, os.ErrNotExist)
	})

	t.Run("this package lies in the real repository", func(t *testing.T) {
		got, err := RepoRoot(".")
		require.NoError(t, err)
		assert.FileExists(t, filepath.Join(got, "core", "memory", "eval", "env.go"))
	})
}

func TestDefaultOptions(t *testing.T) {
	t.Run("the parameters of the final measurement", func(t *testing.T) {
		o := DefaultOptions()
		assert.Equal(t, ".", o.Root)
		assert.Equal(t, int64(1), o.Seed)
		assert.Equal(t, []string{"needle", "global", "isolation"}, o.Cases)
		assert.Equal(t, []int64{1, 2, 3}, o.ToolSeeds)
		assert.Equal(t, 10_000_000, o.ScaleTokens)
	})
}

func TestNewEnv(t *testing.T) {
	t.Run("the defaults", func(t *testing.T) {
		var out strings.Builder
		env := NewEnv(&out)
		assert.Equal(t, &out, env.Out)
		assert.Equal(t, DefaultOptions(), env.Opts)
	})
	t.Run("no output", func(t *testing.T) {
		assert.Equal(t, io.Discard, NewEnv(nil).Out)
	})
}

func TestEnv_Printf(t *testing.T) {
	t.Run("to the output", func(t *testing.T) {
		var out strings.Builder
		NewEnv(&out).Printf("%s=%d", "a", 1)
		assert.Equal(t, "a=1", out.String())
	})
}

func TestEnv_HasModel(t *testing.T) {
	t.Run("a path and a loader", func(t *testing.T) {
		env := NewEnv(nil)
		assert.False(t, env.HasModel())
		env.Model = "m"
		assert.False(t, env.HasModel())
		env.Load = func(string, int) (*llm.ModelRunner, error) { return nil, nil }
		assert.True(t, env.HasModel())
	})
}

func TestEnv_slots(t *testing.T) {
	t.Run("the option", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Slots = 512
		assert.Equal(t, 512, env.slots())
	})
	t.Run("the default", func(t *testing.T) {
		assert.Equal(t, 4096, NewEnv(nil).slots())
	})
}

func TestEnv_Pipe(t *testing.T) {
	t.Run("loaded once", func(t *testing.T) {
		env, _ := modelEnv(t)
		env.Opts.Slots = 333
		var loads int
		load := env.Load
		env.Load = func(p string, slots int) (*llm.ModelRunner, error) {
			loads++
			assert.Equal(t, 333, slots)
			return load(p, slots)
		}
		a, err := env.Pipe()
		require.NoError(t, err)
		b, err := env.Pipe()
		require.NoError(t, err)
		assert.Same(t, a, b)
		assert.Equal(t, 1, loads)
	})
	t.Run("no model", func(t *testing.T) {
		_, err := NewEnv(nil).Pipe()
		assert.ErrorContains(t, err, "--model is required")
	})
	t.Run("the load fails", func(t *testing.T) {
		env := NewEnv(nil)
		env.Model = "m"
		env.Load = func(string, int) (*llm.ModelRunner, error) { return nil, errors.New("bad model") }
		_, err := env.Pipe()
		assert.ErrorContains(t, err, "bad model")
	})
}

func TestEnv_Close(t *testing.T) {
	t.Run("releases the loaded model", func(t *testing.T) {
		env, _ := modelEnv(t)
		_, err := env.Pipe()
		require.NoError(t, err)
		env.Close()
		assert.Nil(t, env.pipe)
		env.Close()
	})
}

func TestEnv_OpenBrain(t *testing.T) {
	t.Run("opens the memory and attaches the pool", func(t *testing.T) {
		env, _ := modelEnv(t)
		pipe, err := env.Pipe()
		require.NoError(t, err)
		var attached int
		env.Attach = func(*brain.Endless) { attached++ }
		dir := filepath.Join(t.TempDir(), "a", "b")
		e, err := env.OpenBrain(pipe, dir)
		require.NoError(t, err)
		defer e.Close()
		assert.Equal(t, 1, attached)
		assert.DirExists(t, dir)
	})
	t.Run("the directory cannot be made", func(t *testing.T) {
		_, err := NewEnv(nil).OpenBrain(nil, filepath.Join(fileAt(t), "d"))
		assert.Error(t, err)
	})
	t.Run("the memory cannot be opened without a model", func(t *testing.T) {
		_, err := NewEnv(nil).OpenBrain(nil, t.TempDir())
		assert.ErrorContains(t, err, "no model runner")
	})
}

func TestEnv_FreshDir(t *testing.T) {
	t.Run("an empty directory name below the scratch root", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Data = t.TempDir()
		putFile(t, env.Opts.Data, "x/old", "1")
		d := env.FreshDir("x")
		assert.Equal(t, filepath.Join(env.Opts.Data, "x"), d)
		assert.NoDirExists(t, d)
	})
}

func TestEnv_TempDir(t *testing.T) {
	t.Run("new directories below the scratch root", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Data = filepath.Join(t.TempDir(), "data")
		a, err := env.TempDir("p-")
		require.NoError(t, err)
		b, err := env.TempDir("p-")
		require.NoError(t, err)
		assert.NotEqual(t, a, b)
		assert.True(t, strings.HasPrefix(filepath.Base(a), "p-1-"))
		assert.DirExists(t, b)
	})
}

func TestEnv_path(t *testing.T) {
	env := NewEnv(nil)
	env.Opts.Root = "/repo"
	t.Run("relative below the root", func(t *testing.T) {
		assert.Equal(t, filepath.Join("/repo", "a/b"), env.path("a/b"))
	})
	t.Run("absolute as is", func(t *testing.T) {
		abs, err := filepath.Abs("/x/y")
		require.NoError(t, err)
		assert.Equal(t, abs, env.path(abs))
	})
}

func TestEnv_NewResult(t *testing.T) {
	t.Run("prints to the run output", func(t *testing.T) {
		var out strings.Builder
		r := NewEnv(&out).NewResult("s")
		assert.Equal(t, "s", r.Suite)
		r.Print("hi")
		assert.Equal(t, "hi", out.String())
	})
}

func TestEnv_data(t *testing.T) {
	t.Run("the option", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Data = "/d"
		assert.Equal(t, "/d", env.data())
	})
	t.Run("below the system temp directory", func(t *testing.T) {
		assert.Equal(t, filepath.Join(os.TempDir(), "memory-eval"), NewEnv(nil).data())
	})
}
