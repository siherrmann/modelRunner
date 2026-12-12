package eval

import (
	"go/ast"
	"go/parser"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestLoadRepo(t *testing.T) {
	root := fakeRepo(t)
	t.Run("documents, Go files, test files, modules and imports", func(t *testing.T) {
		r, err := LoadRepo(root, []string{"core/memory", "core/modalities"}, []string{"*.md", "tests/*.md", "["})
		require.NoError(t, err)
		assert.Equal(t, map[string]string{Module: "."}, r.Modules)
		require.Len(t, r.Docs, 1, "tests/short.md is too short")
		assert.Equal(t, "README.md", r.Docs[0].Rel)
		assert.Equal(t, "The endless memory project overview", r.Docs[0].Sections[0].Head)
		var rels []string
		for _, f := range r.Go {
			rels = append(rels, f.Rel)
		}
		assert.Contains(t, rels, "core/memory/store/storeengine.go")
		assert.NotContains(t, rels, "core/memory/store/gen.pb.go")
		assert.NotContains(t, rels, "core/memory/store/broken.go")
		assert.NotContains(t, rels, "core/memory/mocks/skip.go")
		assert.IsIncreasing(t, rels)
		tf := r.TestFile["core/memory/store/storeengine_test.go"]
		require.NotNil(t, tf)
		assert.Equal(t, []string{"TestOpenStoreEngine", "BenchmarkWrite"}, tf.Tests)
		var agent *GoFile
		for _, f := range r.Go {
			if f.Rel == "core/modalities/llm/llmagent.go" {
				agent = f
			}
		}
		require.NotNil(t, agent)
		assert.Equal(t, []string{"core/memory/brain", "core/memory/store"}, agent.Imports)
		assert.Equal(t, "llm", agent.Pkg)
		require.Len(t, r.ByName["WriteBlocks"], 1)
		w := r.ByName["WriteBlocks"][0]
		assert.Equal(t, "StoreEngine", w.Recv)
		assert.Equal(t, "func", w.Kind)
		assert.Equal(t, []string{"CompactSegments"}, w.Calls)
		assert.Equal(t, "SegmentIndex", r.ByName["Lookup"][0].Recv, "the receiver of a generic type")
		assert.Equal(t, "type", r.ByName["StoreEngine"][0].Kind)
		assert.Empty(t, r.ByName["counter"], "variables are no declarations of the repository")
	})
	t.Run("a missing Go directory", func(t *testing.T) {
		r, err := LoadRepo(root, []string{"none"}, []string{"*.md"})
		require.NoError(t, err)
		assert.Empty(t, r.Go)
	})
	t.Run("no material", func(t *testing.T) {
		_, err := LoadRepo(t.TempDir(), []string{"x"}, []string{"*.md"})
		assert.ErrorContains(t, err, "no material")
	})
}

func TestRepo_resolve(t *testing.T) {
	r := &Repo{Modules: map[string]string{"example.com/a": ".", "example.com/a/sub": "sub", "other.org/b": "b"}}
	for _, c := range []struct {
		ip, want string
		ok       bool
	}{
		{"example.com/a/x/y", "x/y", true},
		{"example.com/a/sub/z", "sub/z", true},
		{"example.com/a/sub", "sub", true},
		{"other.org/b", "b", true},
		{"fmt", "", false},
	} {
		t.Run(c.ip, func(t *testing.T) {
			d, ok := r.resolve(c.ip)
			assert.Equal(t, c.ok, ok)
			assert.Equal(t, c.want, d)
		})
	}
}

func Test_path2(t *testing.T) {
	for _, c := range []struct{ a, b, want string }{{".", "x", "x"}, {"", "x", "x"}, {"a", "", "a"}, {"a", "b", "a/b"}} {
		t.Run(c.a+"+"+c.b, func(t *testing.T) {
			assert.Equal(t, c.want, path2(c.a, c.b))
		})
	}
}

func Test_exprName(t *testing.T) {
	for _, c := range []struct{ src, want string }{{"*T", "T"}, {"T", "T"}, {"T[int]", "T"}, {"*T[int]", "T"}, {"map[int]T", ""}} {
		t.Run(c.src, func(t *testing.T) {
			e, err := parser.ParseExpr(c.src)
			require.NoError(t, err)
			assert.Equal(t, c.want, exprName(e))
		})
	}
	t.Run("a selector", func(t *testing.T) {
		assert.Equal(t, "", exprName(&ast.SelectorExpr{X: ast.NewIdent("p"), Sel: ast.NewIdent("T")}))
	})
}

func Test_splitSections(t *testing.T) {
	t.Run("headings and bodies, not inside fences", func(t *testing.T) {
		ss := splitSections("intro\n# One\nbody one\n```\n# not a heading\n```\n## Two  \nbody two\r\n")
		require.Len(t, ss, 2)
		assert.Equal(t, Section{Head: "One", Level: 1, Body: "body one\n```\n# not a heading\n```\n"}, ss[0])
		assert.Equal(t, Section{Head: "Two", Level: 2, Body: "body two\n\n"}, ss[1])
	})
	t.Run("no heading", func(t *testing.T) {
		assert.Empty(t, splitSections("just text\n"))
	})
}

// smallRepo is a hand-built repository: a, b and c in three directories, the calls a -> c and b -> c.
func smallRepo() *Repo {
	c := &Decl{Name: "Compute", Kind: "func", File: "z/c.go", Dir: "z"}
	a := &Decl{Name: "Alpha1", Kind: "func", File: "x/a.go", Dir: "x", Calls: []string{"Compute", "Compute", "fmt", "Missing", "TypeName"}}
	b := &Decl{Name: "Beta22", Kind: "func", File: "y/b.go", Dir: "y", Calls: []string{"Compute", "Beta22"}}
	ty := &Decl{Name: "TypeName", Kind: "type", File: "z/c.go", Dir: "z"}
	r := &Repo{Go: []*GoFile{
		{Rel: "x/a.go", Dir: "x", Imports: []string{"z", "x", "y", "z"}, Decls: []*Decl{a}},
		{Rel: "x/a2.go", Dir: "x"},
		{Rel: "y/b.go", Dir: "y", Imports: []string{"z"}, Decls: []*Decl{b}},
		{Rel: "z/c.go", Dir: "z", Decls: []*Decl{c, ty}},
	}, ByName: map[string][]*Decl{}}
	for _, f := range r.Go {
		for _, d := range f.Decls {
			r.ByName[d.Name] = append(r.ByName[d.Name], d)
		}
	}
	return r
}

func TestRepo_Dirs(t *testing.T) {
	t.Run("the files per directory", func(t *testing.T) {
		ds := smallRepo().Dirs()
		assert.Len(t, ds, 3)
		assert.Len(t, ds["x"], 2)
	})
}

func TestRepo_DirImports(t *testing.T) {
	t.Run("sorted distinct imports without the directory itself", func(t *testing.T) {
		assert.Equal(t, map[string][]string{"x": {"y", "z"}, "y": {"z"}}, smallRepo().DirImports())
	})
}

func TestRepo_Callers(t *testing.T) {
	t.Run("unambiguous callees with their callers", func(t *testing.T) {
		r := smallRepo()
		cs := r.Callers()
		require.Len(t, cs, 1, "short names, types, unknown names and self calls are no edges")
		callers := cs[r.ByName["Compute"][0]]
		require.Len(t, callers, 2, "a repeated call counts once")
		assert.Equal(t, "Alpha1", callers[0].Name)
		assert.Equal(t, "Beta22", callers[1].Name)
	})
	t.Run("an ambiguous callee", func(t *testing.T) {
		r := smallRepo()
		r.ByName["Compute"] = append(r.ByName["Compute"], &Decl{Name: "Compute", Kind: "func"})
		assert.Empty(t, r.Callers())
	})
}

func Test_modulePath(t *testing.T) {
	for _, c := range []struct {
		name, goMod, want string
	}{
		{"the module line", "module " + Module + "\n\ngo 1.24\n", Module},
		{"a quoted module path", "// x\nmodule \"example.com/a\"\n", "example.com/a"},
		{"no module line", "go 1.24\n", ""},
	} {
		t.Run(c.name, func(t *testing.T) {
			assert.Equal(t, c.want, modulePath([]byte(c.goMod)))
		})
	}
}
