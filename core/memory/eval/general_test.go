package eval

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// writeTree builds a small polyglot project: three Python packages with relative imports and declarations, a JavaScript folder, Markdown documents.
func writeTree(t *testing.T, root string) {
	t.Helper()
	put := func(rel, text string) {
		p := filepath.Join(root, filepath.FromSlash(rel))
		require.NoError(t, os.MkdirAll(filepath.Dir(p), 0o755))
		require.NoError(t, os.WriteFile(p, []byte(text), 0o644))
	}
	pad := strings.Repeat("# filler line of the module to make it long enough to be kept\n", 6)
	for _, pkg := range []string{"core", "model", "helper"} {
		for i := 0; i < 4; i++ {
			imp := ""
			if pkg == "core" {
				imp = "from ..model.thing import Thing\nfrom ..helper.tools import tool\n"
			}
			put(fmt.Sprintf("proj/%s/mod%d.py", pkg, i), imp+pad+fmt.Sprintf("\ndef %s_function_%d(x):\n    return x\n", pkg, i))
		}
	}
	for i := 0; i < 3; i++ {
		put(fmt.Sprintf("proj/web/part%d.js", i), pad+fmt.Sprintf("import x from '../core/mod%d';\nfunction renderPart%dWidget() {}\n", i, i))
	}
	for i := 0; i < 3; i++ {
		put(fmt.Sprintf("proj/docs/doc%d.md", i), fmt.Sprintf("# The story of document number %d and its parts\n\n%s\nText about parts.\n", i, strings.Repeat("Some prose about the project and its parts. ", 8)))
	}
}

// The tree questions have truth from the tree: counts, declarations, relative imports and titles.
func TestTreeQuestionsTruth(t *testing.T) {
	root := t.TempDir()
	writeTree(t, root)
	files, err := loadTree(root, nil)
	require.NoError(t, err)
	require.Len(t, files, 12+3+3)
	qs := TreeQuestions(files, 10, 1)
	kinds := map[string]int{}
	for _, q := range qs {
		kinds[q.Kind]++
		switch q.Kind {
		case "size":
			require.Contains(t, q.Text, "How many")
			require.Contains(t, []string{"4", "3"}, q.Gold[0])
		case "deps":
			if strings.Contains(q.Text, "proj/core") {
				require.ElementsMatch(t, []string{"proj/model", "proj/helper"}, q.Gold)
			}
			if strings.Contains(q.Text, "proj/web") {
				require.Equal(t, []string{"proj/core"}, q.Gold)
			}
		case "define":
			require.Equal(t, 1, strings.Count(q.Text, "defined"))
			require.Contains(t, q.Gold[0], "proj/")
		case "doc-of-title":
			require.True(t, strings.HasSuffix(q.Gold[0], ".md"))
		}
	}
	require.Greater(t, kinds["size"], 0)
	require.Greater(t, kinds["deps"], 0)
	require.Greater(t, kinds["define"], 0)
	require.Greater(t, kinds["doc-of-title"], 0)
	// the same call gives the same questions
	require.Equal(t, qs, TreeQuestions(files, 10, 1))
}

// The generalisation suite on a tiny model: the machinery, not the accuracy.
func TestGeneralSuiteOnATinyModel(t *testing.T) {
	if testing.Short() {
		t.Skip("short")
	}
	env, _ := tinyEnv(t)
	root := t.TempDir()
	writeTree(t, root)
	o := &env.Opts
	o.Corpus2, o.PerKind, o.AnsNew = root, 3, 4
	res := RunSuite(context.Background(), env, generalSuite{})
	require.NotEqual(t, Error, res.Verdict, res.Error)
	require.NotEqual(t, Skipped, res.Verdict, res.Skip)
	for _, n := range []string{"general.all", "general.size", "general.define", "general.doc-of-title", "general.deps"} {
		metric(t, res, n)
	}
}

func Test_generalSuite_Name(t *testing.T) {
	t.Run("the suite name", func(t *testing.T) {
		assert.Equal(t, "general", generalSuite{}.Name())
	})
}

func Test_generalSuite_Doc(t *testing.T) {
	t.Run("mentions the second corpus", func(t *testing.T) {
		assert.Contains(t, generalSuite{}.Doc(), "polyglot")
	})
}

func Test_generalSuite_NeedsModel(t *testing.T) {
	t.Run("needs a model", func(t *testing.T) {
		assert.True(t, generalSuite{}.NeedsModel())
	})
}

func Test_generalSuite_Thresholds(t *testing.T) {
	t.Run("half of the main targets", func(t *testing.T) {
		ts := generalSuite{}.Thresholds()
		require.Len(t, ts, 4)
		assert.Equal(t, "general.deps", ts[0].Metric)
	})
}

func Test_loadTree(t *testing.T) {
	root := t.TempDir()
	long := strings.Repeat("some text of the file ", 20)
	putFile(t, root, "p/keep.py", long)
	putFile(t, root, "p/._apple.py", long)
	putFile(t, root, "p/small.py", "x = 1\n")
	putFile(t, root, "p/huge.md", strings.Repeat("y", 201<<10))
	putFile(t, root, "p/binary.txt", long+"\x00")
	putFile(t, root, "p/test_thing.py", long)
	putFile(t, root, "p/image.png", long)
	putFile(t, root, "top.md", long)
	putFile(t, root, "self/inside.md", long)
	putFile(t, root, "p/node_modules/dep.js", long)
	putFile(t, root, "p/._hidden/x.md", long)
	putFile(t, root, "a/b/c/d/e/f/g/h/i/deep.md", long)
	putFile(t, root, "a/b/c/d/e/f/g/ok.md", long)
	t.Run("the text files of the projects", func(t *testing.T) {
		files, err := loadTree(root, map[string]bool{"self": true})
		require.NoError(t, err)
		var rels []string
		for _, f := range files {
			rels = append(rels, f.rel)
		}
		assert.Equal(t, []string{"a/b/c/d/e/f/g/ok.md", "p/keep.py"}, rels)
	})
	t.Run("a missing root", func(t *testing.T) {
		files, err := loadTree(filepath.Join(root, "none"), nil)
		require.NoError(t, err)
		assert.Empty(t, files)
	})
}

func Test_isTestFile(t *testing.T) {
	for _, c := range []struct {
		rel  string
		want bool
	}{
		{"a/x_test.py", true}, {"a/test_x.py", true}, {"a/x.test.js", true}, {"a/x.spec.ts", true}, {"a/conftest.py", true}, {"a/Test_X.PY", true}, {"a/x.py", false},
	} {
		t.Run(c.rel, func(t *testing.T) {
			assert.Equal(t, c.want, isTestFile(c.rel))
		})
	}
}

func Test_pyRelDir(t *testing.T) {
	have := map[string]bool{"proj/model/thing.py": true, "proj/core/a.py": true, "proj/model/sub/x.py": true}
	for _, c := range []struct {
		name, dir string
		dots      int
		module    string
		want      string
		ok        bool
	}{
		{"the directory itself", "proj/core", 1, "", "proj/core", true},
		{"a module file of the parent", "proj/core", 2, "model.thing", "proj/model", true},
		{"a sub package", "proj/core", 2, "model.sub", "proj/model/sub", true},
		{"a symbol of the directory", "proj/core", 1, "missing", "proj/core", true},
		{"above the root", ".", 3, "x", "", false},
	} {
		t.Run(c.name, func(t *testing.T) {
			d, ok := pyRelDir(c.dir, c.dots, c.module, have)
			assert.Equal(t, c.ok, ok)
			assert.Equal(t, c.want, d)
		})
	}
}

func Test_jsRelDir(t *testing.T) {
	dirs := map[string][]treeFile{"proj/core": nil, "proj/web": nil}
	for _, c := range []struct {
		name, ref, want string
		ok              bool
	}{
		{"a directory", "../core", "proj/core", true},
		{"a file of a directory", "../core/mod1", "proj/core", true},
		{"nothing known", "../none/x", "", false},
	} {
		t.Run(c.name, func(t *testing.T) {
			d, ok := jsRelDir("proj/web", c.ref, nil, dirs)
			assert.Equal(t, c.ok, ok)
			assert.Equal(t, c.want, d)
		})
	}
}

func Test_dirHas(t *testing.T) {
	have := map[string]bool{"a/b/c.py": true}
	t.Run("a file below", func(t *testing.T) {
		assert.True(t, dirHas(have, "a/b"))
		assert.True(t, dirHas(have, "a"))
	})
	t.Run("a prefix that is no directory", func(t *testing.T) {
		assert.False(t, dirHas(have, "a/b/c"))
		assert.False(t, dirHas(have, "a/bb"))
	})
}

func Test_corpus2Root(t *testing.T) {
	t.Run("the option", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Corpus2 = "/c2"
		assert.Equal(t, "/c2", corpus2Root(env))
	})
	t.Run("the parent of the repository", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Root = "/x/repo"
		assert.Equal(t, filepath.FromSlash("/x"), corpus2Root(env))
	})
}

func Test_generalSuite_Setup(t *testing.T) {
	t.Run("the questions about the second corpus", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Corpus2 = t.TempDir()
		writeTree(t, env.Opts.Corpus2)
		env.Opts.PerKind = 3
		fx, err := generalSuite{}.Setup(context.Background(), env)
		require.NoError(t, err)
		d := fx.Data.(*generalData)
		assert.Equal(t, len(d.qs), fx.Items)
		assert.Equal(t, env.Opts.Corpus2, d.root)
		fx2, err := generalSuite{}.Setup(context.Background(), env)
		require.NoError(t, err)
		assert.Equal(t, fx.Hash, fx2.Hash)
	})
	t.Run("the sibling projects of the real repository, without it", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Root = repoRoot(t)
		fx, err := generalSuite{}.Setup(context.Background(), env)
		var sk *skipError
		if errors.As(err, &sk) {
			t.Skipf("no projects next to the repository: %v", err)
		}
		require.NoError(t, err)
		d := fx.Data.(*generalData)
		assert.Equal(t, filepath.Dir(env.Opts.Root), d.root)
		assert.NotEmpty(t, d.files)
		for _, f := range d.files {
			assert.False(t, strings.HasPrefix(f.rel, "modelrunner/"), f.rel)
		}
	})
	t.Run("no second corpus", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Corpus2 = t.TempDir()
		_, err := generalSuite{}.Setup(context.Background(), env)
		var sk *skipError
		require.ErrorAs(t, err, &sk)
		assert.Contains(t, sk.why, "no second corpus")
	})
	t.Run("too few questions", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Corpus2 = t.TempDir()
		putFile(t, env.Opts.Corpus2, "p/a.md", strings.Repeat("text ", 60))
		_, err := generalSuite{}.Setup(context.Background(), env)
		var sk *skipError
		require.ErrorAs(t, err, &sk)
		assert.Contains(t, sk.why, "yields only 0 questions")
	})
}

func Test_skip2(t *testing.T) {
	t.Run("a skip error", func(t *testing.T) {
		err := skip2("no %s", "corpus")
		var sk *skipError
		require.ErrorAs(t, err, &sk)
		assert.Equal(t, "skipped: no corpus", err.Error())
	})
}

func Test_generalSuite_Run(t *testing.T) {
	t.Run("without a model", func(t *testing.T) {
		_, err := generalSuite{}.Run(context.Background(), NewEnv(nil), Fixture{Data: &generalData{}})
		assert.ErrorContains(t, err, "--model is required")
	})
	t.Run("the overview questions on the second corpus", func(t *testing.T) {
		env, _ := modelEnv(t)
		env.Opts.Corpus2 = t.TempDir()
		writeTree(t, env.Opts.Corpus2)
		env.Opts.PerKind = 3
		r := RunSuite(context.Background(), env, generalSuite{})
		require.NotEqual(t, Error, r.Verdict, r.Error)
		require.NotEqual(t, Skipped, r.Verdict, r.Skip)
		for _, n := range []string{"general.all", "general.size", "general.define", "general.doc-of-title", "general.deps"} {
			_, ok := metricOf(r, n)
			assert.True(t, ok, n)
		}
	})
	t.Run("the memory cannot be opened", func(t *testing.T) {
		env, _ := modelEnv(t)
		env.Opts.Corpus2 = t.TempDir()
		writeTree(t, env.Opts.Corpus2)
		env.Opts.PerKind = 3
		fx, err := generalSuite{}.Setup(context.Background(), env)
		require.NoError(t, err)
		env.Opts.Data = fileAt(t)
		_, err = generalSuite{}.Run(context.Background(), env, fx)
		assert.Error(t, err)
	})
	t.Run("a canceled run", func(t *testing.T) {
		env, _ := modelEnv(t)
		env.Opts.Corpus2 = t.TempDir()
		writeTree(t, env.Opts.Corpus2)
		env.Opts.PerKind = 3
		fx, err := generalSuite{}.Setup(context.Background(), env)
		require.NoError(t, err)
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err = generalSuite{}.Run(ctx, env, fx)
		assert.Error(t, err)
	})
}

func TestTreeQuestions(t *testing.T) {
	root := t.TempDir()
	writeTree(t, root)
	files, err := loadTree(root, nil)
	require.NoError(t, err)
	t.Run("at most perKind questions per kind", func(t *testing.T) {
		kinds := map[string]int{}
		for _, q := range TreeQuestions(files, 1, 2) {
			kinds[q.Kind]++
		}
		assert.Equal(t, map[string]int{"define": 1, "deps": 1, "size": 1, "doc-of-title": 1}, kinds)
	})
	t.Run("no files", func(t *testing.T) {
		assert.Empty(t, TreeQuestions(nil, 5, 1))
	})
}
