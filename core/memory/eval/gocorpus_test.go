package eval

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/store"
)

const src = `package p

import "sync"

var mu sync.Mutex

// Alpha does things.
func Alpha() int {
	return Betaaa() + Gammaa()
}

func Betaaa() int { return 1 }

func Gammaa() int {
	mu.Lock()
	defer mu.Unlock()
	return Betaaa()
}
`

func TestGroundTruthFromAST(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "a.go"), []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	c, err := LoadGoRepo(dir, nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	if len(c.Files) != 1 || len(c.Decls) != 4 { // var + 3 funcs
		t.Fatalf("files %d decls %d", len(c.Files), len(c.Decls))
	}
	edges := c.CallEdges()
	// Alpha->Betaaa, Alpha->Gammaa, Gammaa->Betaaa (names are >= 5 chars and unique)
	if len(edges) != 3 {
		t.Fatalf("call edges %d", len(edges))
	}
	if refs := c.Imports["sync"]; len(refs) != 1 {
		t.Fatalf("imports %v", c.Imports)
	}
	// every declaration range covers its name token
	for _, d := range c.Decls {
		if d.Start >= d.End {
			t.Fatalf("empty range for %s", d.Name)
		}
	}
}

func TestGoCorpus_tokAt(t *testing.T) {
	t.Run("the first token starting at or after a byte", func(t *testing.T) {
		c := &GoCorpus{Text: "ab cd ef"}
		c.Spans = store.TokenizeSpans(c.Text)
		require.NotEmpty(t, c.Spans)
		assert.Equal(t, 0, c.tokAt(0))
		assert.Equal(t, len(c.Spans), c.tokAt(len(c.Text)+1))
	})
}

func TestLoadGoRepo(t *testing.T) {
	dir := t.TempDir()
	putFile(t, dir, "a/a.go", src)
	putFile(t, dir, "a/a_test.go", "package p\n")
	putFile(t, dir, "b/b.go", "package b\n\n// T is a type.\ntype T[X any] struct{}\n\nfunc (t *T[X]) Method() {}\n\nfunc Decl()\n\nconst C = 1\n")
	putFile(t, dir, "bad/bad.go", "package bad\nfunc (\n")
	putFile(t, dir, "skipme/s.go", "package s\n")
	putFile(t, dir, ".hidden/h.go", "package h\n")
	t.Run("the files and declarations with their token ranges", func(t *testing.T) {
		c, err := LoadGoRepo(dir, map[string]bool{"skipme": true}, 0)
		require.NoError(t, err)
		require.Len(t, c.Files, 2, "test files, unparsable files and skipped directories are left out")
		assert.Equal(t, filepath.Join(dir, "a/a.go"), c.Files[0].Path)
		assert.Less(t, c.Files[0].Tok1, c.Files[1].Tok0+1)
		m := c.ByName["Method"]
		require.Len(t, m, 1)
		assert.Equal(t, "T", m[0].Recv)
		assert.Equal(t, "type", c.ByName["T"][0].Kind)
		assert.Equal(t, "func", c.ByName["Decl"][0].Kind)
		var consts int
		for _, d := range c.Decls {
			if d.Kind == "const" {
				consts++
				assert.Equal(t, "", d.Name, "only type specs are named")
			}
		}
		assert.Equal(t, 1, consts)
	})
	t.Run("at most maxFiles files", func(t *testing.T) {
		c, err := LoadGoRepo(dir, nil, 1)
		require.NoError(t, err)
		assert.Len(t, c.Files, 1)
	})
	t.Run("a missing root", func(t *testing.T) {
		c, err := LoadGoRepo(filepath.Join(dir, "none"), nil, 0)
		require.NoError(t, err)
		assert.Empty(t, c.Files)
	})
}

func TestGoCorpus_CallEdges(t *testing.T) {
	t.Run("unique callees of five or more characters", func(t *testing.T) {
		a := &GoDecl{Name: "Alpha", Kind: "func", Calls: []string{"Betaa", "Gam", "Alpha", "Typed", "Twice"}}
		b := &GoDecl{Name: "Betaa", Kind: "func"}
		g := &GoDecl{Name: "Gam", Kind: "func"}
		ty := &GoDecl{Name: "Typed", Kind: "type"}
		t1, t2 := &GoDecl{Name: "Twice", Kind: "func"}, &GoDecl{Name: "Twice", Kind: "func"}
		v := &GoDecl{Kind: "var", Calls: []string{"Betaa"}}
		c := &GoCorpus{Decls: []*GoDecl{a, b, g, ty, t1, t2, v}, ByName: map[string][]*GoDecl{"Alpha": {a}, "Betaa": {b}, "Gam": {g}, "Typed": {ty}, "Twice": {t1, t2}}}
		assert.Equal(t, map[[2]*GoDecl]bool{{a, b}: true}, c.CallEdges())
	})
}
