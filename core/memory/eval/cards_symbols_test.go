package eval

import (
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/store"
)

// TestSymbolIndexMatchesRepoCallers (W17 part 4): the call graph the card renderer shows (store.SymbolIndex, go/ast over the stored text) is the same graph the
// evaluation derives its truth from (Repo.Callers): every unambiguous callee has exactly the same set of calling functions.
func TestSymbolIndexMatchesRepoCallers(t *testing.T) {
	root := repoRoot(t)
	r, err := LoadRepo(root, RepoDirs, nil)
	require.NoError(t, err)
	sx := store.NewSymbolIndex()
	for _, g := range r.Go {
		b, err := os.ReadFile(filepath.Join(root, g.Rel))
		require.NoError(t, err)
		sx.Add(store.ExtractSymbols(g.Rel, string(b)))
	}
	want := map[string][]string{}
	for callee, cs := range r.Callers() {
		for _, c := range cs {
			want[callee.Name] = append(want[callee.Name], c.File+"|"+c.Name)
		}
	}
	got := map[string][]string{}
	for name := range want {
		for _, c := range sx.Callers(name) {
			got[name] = append(got[name], c.File+"|"+c.Name)
		}
	}
	n := 0
	for name, w := range want {
		g := got[name]
		sort.Strings(w)
		sort.Strings(g)
		require.Equal(t, strings.Join(w, ","), strings.Join(g, ","), name)
		n++
	}
	require.Greater(t, n, 50)
	// and nothing extra: callees only the symbol index knows
	for _, g := range r.Go {
		for _, s := range sx.Files()[g.Rel].Syms {
			if len(sx.Callers(s.Name)) > 0 {
				_, ok := want[s.Name]
				require.True(t, ok, s.Name)
			}
		}
	}
}
