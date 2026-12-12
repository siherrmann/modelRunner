package caller

import (
	"testing"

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
