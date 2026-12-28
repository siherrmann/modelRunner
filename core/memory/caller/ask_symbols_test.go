package caller

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/store"
)

func TestCardsSymbolsFlag(t *testing.T) {
	files := map[string]string{
		"proj/a/a.go": "package a\n\n// OpenThing opens a thing.\nfunc OpenThing(n int) error { return CloseThing(n) }\n",
		"proj/b/b.go": "package b\n\nfunc CloseThing(n int) error { return nil }\n\nfunc UseThings() { _ = CloseThing(1) }\n",
	}
	ix := store.NewCardIndex()
	sx := store.NewSymbolIndex()
	for n, s := range files {
		ix.Add(store.ExtractCard(n, 1, s, int64(len(s)/4), 0))
		sx.Add(store.ExtractSymbols(n, s))
	}
	ix.SetSymbols(sx)
	v := []*store.CardView{store.NewCardView(ix, nil)}
	q := "Name a function in the project that calls CloseThing."
	store.CardSymbols = false
	off := CardsFor(v, q)
	require.NotContains(t, off, "Functions that call")
	store.CardSymbols = true
	defer func() { store.CardSymbols = false }()
	on := CardsFor(v, q)
	require.Contains(t, on, "Functions that call CloseThing")
	require.Contains(t, on, "OpenThing (in proj/a/a.go)")
	require.Contains(t, on, "UseThings (in proj/b/b.go)")
	require.Equal(t, off, func() string { store.CardSymbols = false; return CardsFor(v, q) }())
}

// symbolViews indexes the cards and the symbols of Go sources and switches the symbol lines on for the test.
func symbolViews(t *testing.T, files map[string]string) []cardSource {
	t.Helper()
	ix, sx := store.NewCardIndex(), store.NewSymbolIndex()
	for n, s := range files {
		ix.Add(store.ExtractCard(n, 1, s, int64(len(s)/4), 0))
		sx.Add(store.ExtractSymbols(n, s))
	}
	ix.SetSymbols(sx)
	old := store.CardSymbols
	store.CardSymbols = true
	t.Cleanup(func() { store.CardSymbols = old })
	return []cardSource{store.NewCardView(ix, nil)}
}

func Test_symbolLines(t *testing.T) {
	callers := ""
	for _, n := range []string{"A", "B", "C", "D", "E", "F", "G", "H", "I", "J"} {
		callers += "func Use" + n + "() { SharedHelper() }\n"
	}
	srcs := symbolViews(t, map[string]string{
		"top.go": "package p\n\nfunc SharedHelper() {}\n\nfunc LonelyHelper() {}\n\nfunc init2() {}\n",
		"b/b.go": "package b\n\n" + callers,
		"c/c.go": "package c\n\ntype Tool struct{}\n\nfunc (t *Tool) Close() { SingleUse() }\n\nfunc SingleUse() {}\n",
		"d/d.go": "package d\n\ntype Door struct{}\n\nfunc (d Door) Close() {}\n",
	})
	t.Run("a long list of callers is cut and counted", func(t *testing.T) {
		l := symbolLines(srcs, "SharedHelper", ask{})
		assert.Contains(t, l, "Declaration of SharedHelper: func SharedHelper() (file top.go, directory (top level)).")
		assert.Contains(t, l, "(exact call graph, 10 in total)")
		assert.Contains(t, l, "UseH (in b/b.go), and 2 more.")
		assert.NotContains(t, l, "UseI")
	})
	t.Run("a method that calls it is named with its type", func(t *testing.T) {
		assert.Contains(t, symbolLines(srcs, "SingleUse", ask{}), "Tool.Close (in c/c.go).")
	})
	t.Run("a function nobody calls", func(t *testing.T) {
		assert.Contains(t, symbolLines(srcs, "LonelyHelper", ask{}), "No function of the stored sources calls LonelyHelper")
	})
	t.Run("a name with two declarations claims neither a signature nor callers", func(t *testing.T) {
		assert.Equal(t, "Close is declared 2 times (files: c/c.go, d/d.go).", symbolLines(srcs, "Close", ask{}))
	})
	t.Run("a name that is no function, or no symbol index", func(t *testing.T) {
		assert.Empty(t, symbolLines(srcs, "Nothing", ask{}))
		assert.Empty(t, symbolLines([]cardSource{cardsOf(projFiles)[0]}, "OpenThing", ask{}))
	})
}

func Test_dirSymbolLine(t *testing.T) {
	many := "package m\n\ntype Box struct{}\n\nfunc (b *Box) Open() {}\n\nfunc hidden() {}\n"
	for c := 'A'; c < 'A'+15; c++ {
		many += "func F" + string(c) + "() {}\n"
	}
	srcs := symbolViews(t, map[string]string{"m/m.go": many, "s/s.go": "package s\n\nfunc One() {}\n", "h/h.go": "package h\n\nfunc none() {}\n"})
	t.Run("the exported functions of the directory", func(t *testing.T) {
		assert.Equal(t, "\nExported functions declared directly in s (1): One.", dirSymbolLine(srcs[0], "s"))
	})
	t.Run("a long list is cut and counted", func(t *testing.T) {
		l := dirSymbolLine(srcs[0], "m")
		assert.Contains(t, l, "declared directly in m (16): Box.Open, FA,")
		assert.Contains(t, l, "FM, and 2 more.")
		assert.NotContains(t, l, "hidden")
	})
	t.Run("nothing exported, or no symbol index", func(t *testing.T) {
		assert.Empty(t, dirSymbolLine(srcs[0], "h"))
		assert.Empty(t, dirSymbolLine(cardsOf(projFiles)[0], "proj/store"))
	})
}
