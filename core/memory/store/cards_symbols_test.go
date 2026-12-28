package store

import (
	"go/parser"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const symbolSrc = `// Package shop sells things. It has more to say.
package shop

import (
	"fmt"
	alias "example.com/lib"
)

// Total adds the prices. Nothing else.
func Total(a, b int) int {
	fmt.Println(a)
	return addPrices(a, b) + alias.Convert(a)
}

func addPrices(a, b int) int { return a + b }

// Close closes the shop
func (s *Shop[T]) Close() error { return s.release() }

func (p pair[A, B]) First() A { return p.a }

type Shop[T any] struct{}
`

// symbolIndex indexes sources given by name.
func symbolIndex(t *testing.T, files map[string]string) *SymbolIndex {
	t.Helper()
	x := NewSymbolIndex()
	for n, src := range files {
		fs := ExtractSymbols(n, src)
		require.NotNil(t, fs, n)
		x.Add(fs)
	}
	return x
}

// symNames renders references as "file:key".
func symNames(rs []SymRef) (out []string) {
	for _, r := range rs {
		out = append(out, r.File+":"+SymKey(r.Symbol))
	}
	return out
}

func TestSymbol_Exported(t *testing.T) {
	cases := []struct {
		name string
		sym  Symbol
		want bool
	}{
		{"exported function", Symbol{Name: "Open"}, true},
		{"private function", Symbol{Name: "open"}, false},
		{"exported method of an exported type", Symbol{Name: "Open", Recv: "Shop"}, true},
		{"exported method of a private type", Symbol{Name: "Open", Recv: "shop"}, false},
		{"no name", Symbol{}, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) { assert.Equal(t, c.want, c.sym.Exported()) })
	}
}

func TestSymKey(t *testing.T) {
	t.Run("function and method", func(t *testing.T) {
		assert.Equal(t, "Open", SymKey(Symbol{Name: "Open"}))
		assert.Equal(t, "Shop.Open", SymKey(Symbol{Name: "Open", Recv: "Shop"}))
	})
}

func TestExtractSymbols(t *testing.T) {
	t.Run("package, imports, signatures, documentation and calls", func(t *testing.T) {
		fs := ExtractSymbols("shop/shop.go", symbolSrc)
		require.NotNil(t, fs)
		assert.Equal(t, "shop", fs.Pkg)
		assert.Equal(t, "Package shop sells things.", fs.PkgDoc)
		assert.Equal(t, []string{"fmt", "example.com/lib"}, fs.Imports)
		require.Len(t, fs.Syms, 4, "the type is no symbol")
		assert.Equal(t, Symbol{Name: "Total", Sig: "func Total(a, b int) int", Doc: "Total adds the prices.", Line: 10}, fs.Syms[0])
		assert.Equal(t, "Shop", fs.Syms[2].Recv)
		assert.Equal(t, "Close closes the shop", fs.Syms[2].Doc)
		assert.Equal(t, "pair", fs.Syms[3].Recv)
		assert.Equal(t, map[string][]string{
			"Total": {"Convert", "Println", "addPrices"}, "addPrices": nil, "Shop.Close": {"release"}, "pair.First": nil,
		}, fs.Calls)
	})
	t.Run("a long signature is cut", func(t *testing.T) {
		fs := ExtractSymbols("a.go", "package a\nfunc F("+strings.Repeat("argument int, ", 20)+") {}\n")
		require.NotNil(t, fs)
		assert.Len(t, fs.Syms[0].Sig, 143)
		assert.True(t, strings.HasSuffix(fs.Syms[0].Sig, "..."))
	})
	t.Run("a declaration without a body calls nothing", func(t *testing.T) {
		fs := ExtractSymbols("a.go", "package a\nfunc Asm(x int)\n")
		require.NotNil(t, fs)
		assert.Len(t, fs.Syms, 1)
		assert.Empty(t, fs.Calls)
	})
	t.Run("another language", func(t *testing.T) { assert.Nil(t, ExtractSymbols("a.py", symbolSrc)) })
	t.Run("a text that does not parse", func(t *testing.T) { assert.Nil(t, ExtractSymbols("a.go", "package a\nfunc {")) })
}

func Test_recvName(t *testing.T) {
	for src, want := range map[string]string{"T": "T", "*T": "T", "T[A]": "T", "*T[A, B]": "T", "[]T": ""} {
		t.Run(src, func(t *testing.T) {
			e, err := parser.ParseExpr(src)
			require.NoError(t, err)
			assert.Equal(t, want, recvName(e))
		})
	}
}

func Test_firstSentence(t *testing.T) {
	t.Run("one sentence on one line", func(t *testing.T) {
		assert.Equal(t, "It opens a.b files.", firstSentence("It  opens\n a.b files. And more."))
	})
	t.Run("a text without an end", func(t *testing.T) { assert.Equal(t, "no end", firstSentence("no end\n")) })
	t.Run("a long sentence is cut", func(t *testing.T) { assert.Len(t, firstSentence(strings.Repeat("word ", 60)), 160) })
	t.Run("the cut keeps characters whole", func(t *testing.T) {
		assert.Equal(t, "a"+strings.Repeat("ü", 79), firstSentence("a"+strings.Repeat("ü", 100)))
	})
}

func TestSymbolIndex_Add(t *testing.T) {
	t.Run("nothing and test files are ignored", func(t *testing.T) {
		x := symbolIndex(t, map[string]string{"a_test.go": "package a\nfunc TestIt() {}\n"})
		x.Add(nil)
		assert.Empty(t, x.Files())
	})
	t.Run("a new version replaces the old one", func(t *testing.T) {
		x := symbolIndex(t, map[string]string{"a.go": "package a\nfunc OldName() {}\n"})
		require.Len(t, x.Defs("OldName"), 1)
		x.Add(ExtractSymbols("a.go", "package a\nfunc NewName() {}\n"))
		assert.Empty(t, x.Defs("OldName"))
		assert.Len(t, x.Defs("NewName"), 1)
	})
}

func TestSymbolIndex_Remove(t *testing.T) {
	t.Run("the declarations of the source go", func(t *testing.T) {
		x := symbolIndex(t, map[string]string{"a.go": "package a\nfunc Someone() {}\n", "b.go": "package a\nfunc Other() {}\n"})
		require.Len(t, x.Defs("Someone"), 1)
		x.Remove("a.go")
		x.Remove("unknown.go")
		assert.Empty(t, x.Defs("Someone"))
		assert.Len(t, x.Defs("Other"), 1)
	})
}

func Test_dirOfName(t *testing.T) {
	t.Run("directory of a source name", func(t *testing.T) {
		assert.Equal(t, "a/b", dirOfName("a/b/c.go"))
		assert.Empty(t, dirOfName("c.go"))
	})
}

func TestSymbolIndex_Callers(t *testing.T) {
	x := symbolIndex(t, map[string]string{
		"p/a.go": "package p\nfunc Convert() { Convert(); tiny() }\nfunc tiny() {}\nfunc Double() {}\n",
		"p/b.go": "package p\nfunc UseIt() { Convert(); Double(); tiny() }\n",
		"q/c.go": "package q\nfunc (s *S) Run() { p.Convert() }\nfunc Double() {}\n",
	})
	t.Run("functions and methods that call it, without itself", func(t *testing.T) {
		got := x.Callers("Convert")
		assert.Equal(t, []string{"p/b.go:UseIt", "q/c.go:S.Run"}, symNames(got))
		require.Len(t, got, 2)
		assert.Equal(t, "q", got[1].Dir)
	})
	t.Run("a short name is not resolved", func(t *testing.T) { assert.Empty(t, x.Callers("tiny")) })
	t.Run("a name declared twice is not resolved", func(t *testing.T) { assert.Empty(t, x.Callers("Double")) })
}

func TestSymbolIndex_Defs(t *testing.T) {
	t.Run("every declaration in source order", func(t *testing.T) {
		x := symbolIndex(t, map[string]string{"b.go": "package p\nfunc Same() {}\n", "a.go": "package p\nfunc (t T) Same() {}\n"})
		assert.Equal(t, []string{"a.go:T.Same", "b.go:Same"}, symNames(x.Defs("Same")))
		assert.Empty(t, x.Defs("Unknown"))
	})
}

func TestSymbolIndex_Exported(t *testing.T) {
	t.Run("exported symbols directly in the directory", func(t *testing.T) {
		x := symbolIndex(t, map[string]string{
			"p/b.go":     "package p\nfunc Bee() {}\nfunc bee() {}\n",
			"p/a.go":     "package p\nfunc Ape() {}\n",
			"p/sub/c.go": "package sub\nfunc Cat() {}\n",
		})
		assert.Equal(t, []string{"p/a.go:Ape", "p/b.go:Bee"}, symNames(x.Exported("p")))
		assert.Empty(t, x.Exported("nowhere"))
	})
}

func TestSymbolIndex_Files(t *testing.T) {
	t.Run("the indexed sources by name", func(t *testing.T) {
		x := symbolIndex(t, map[string]string{"p/a.go": "package p\n"})
		require.Contains(t, x.Files(), "p/a.go")
		assert.Equal(t, "p", x.Files()["p/a.go"].Pkg)
	})
}

func TestCardIndex_SetSymbols(t *testing.T) {
	t.Run("attach and detach", func(t *testing.T) {
		ix, sym := NewCardIndex(), NewSymbolIndex()
		ix.SetSymbols(sym)
		assert.Same(t, sym, ix.Symbols())
		ix.SetSymbols(nil)
		assert.Nil(t, ix.Symbols())
	})
}

func TestCardIndex_Symbols(t *testing.T) {
	t.Run("none by default", func(t *testing.T) { assert.Nil(t, NewCardIndex().Symbols()) })
}

func TestCardView_Symbols(t *testing.T) {
	t.Run("the index of the viewed cards", func(t *testing.T) {
		ix, sym := NewCardIndex(), NewSymbolIndex()
		ix.SetSymbols(sym)
		assert.Same(t, sym, NewCardView(ix, nil).Symbols())
	})
	t.Run("no view and no index", func(t *testing.T) {
		assert.Nil(t, (*CardView)(nil).Symbols())
		assert.Nil(t, NewCardView(nil, nil).Symbols())
	})
}
