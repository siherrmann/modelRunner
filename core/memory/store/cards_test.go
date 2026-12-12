package store

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

const goSrc = `package store

import (
	"github.com/org/proj/models"
	"github.com/org/proj/util/helper"
)

// OpenThing opens the thing.
func OpenThing(x int) int {
	return helper.WrapValue(x) + models.Count(x)
}
`

func TestExtractCardFacts(t *testing.T) {
	c := ExtractCard("proj/store/open.go", 1, goSrc, 77, 5)
	require.Equal(t, int64(len(goSrc)), c.Bytes)
	require.Equal(t, int64(strings.Count(goSrc, "\n")), c.Lines)
	require.Equal(t, int64(77), c.Tokens)
	require.Contains(t, c.Head, "package store")
	runs := map[string]uint16{}
	for _, r := range c.Refs {
		runs[r.Run] = r.N
	}
	require.Equal(t, uint16(1), runs["github.com/org/proj/models"])
	require.Equal(t, uint16(1), runs["github.com/org/proj/util/helper"])
	byHash := map[uint32]CardTerm{}
	for _, tm := range c.Terms {
		byHash[tm.H] = tm
	}
	// OpenThing: declared in a doc comment (first word of its line) and a "func" line (bare, not first word)
	ot := byHash[TermHash("OpenThing")]
	require.Equal(t, uint8(2), ot.TF)
	require.Equal(t, uint8(0), ot.Q)
	require.Equal(t, uint8(1), ot.L)
	// helper.Wrap: Wrap is behind a qualifier
	require.Equal(t, uint8(1), byHash[TermHash("WrapValue")].Q)
	require.NotContains(t, byHash, TermHash("int")) // short words are not salient
}

func TestCardCodecRoundTripAndTornRecords(t *testing.T) {
	a := ExtractCard("a/one.txt", 1, "First title\n\nsome words that are salient: Elephantine, Quokka_x\n", 10, 1)
	b := ExtractCard("a/two.txt", 2, "Second title\n\nElephantine again\n", 11, 2)
	enc := func(cs ...*SourceCard) []byte {
		var out []byte
		for _, c := range cs {
			out = append(out, encodeCard(c)...)
		}
		return out
	}
	dir := t.TempDir()
	p := filepath.Join(dir, "cards.dat")
	torn := encodeCard(b)
	data := append(append(enc(a), torn[:len(torn)/2]...), enc(b)...) // a crash tore a record in the middle, the process wrote the next one after the restart
	require.NoError(t, os.WriteFile(p, data, 0o644))
	var got []*SourceCard
	require.NoError(t, readCards(p, func(c *SourceCard) { got = append(got, c) }))
	require.Len(t, got, 2)
	require.Equal(t, a, got[0])
	require.Equal(t, b, got[1])
	// a flipped byte in the payload is skipped, the neighbours survive
	data = enc(a, b, a)
	data[len(enc(a))+10] ^= 0xFF
	require.NoError(t, os.WriteFile(p, data, 0o644))
	got = got[:0]
	require.NoError(t, readCards(p, func(c *SourceCard) { got = append(got, c) }))
	require.Len(t, got, 2)
	require.Equal(t, a, got[0])
	require.Equal(t, a, got[1])
	// no file: nothing
	require.NoError(t, readCards(filepath.Join(dir, "none.dat"), func(*SourceCard) { t.Fatal("no cards expected") }))
}

func buildIndex(files map[string]string) *CardIndex {
	ix := NewCardIndex()
	names := make([]string, 0, len(files))
	for n := range files {
		names = append(names, n)
	}
	sort.Strings(names)
	for _, n := range names {
		ix.Add(ExtractCard(n, 1, files[n], int64(len(files[n])/4), 0))
	}
	return ix
}

func TestCardIndexDirMentionsTitlesAndDefinitions(t *testing.T) {
	ix := buildIndex(map[string]string{
		"proj/store/open.go":      goSrc,
		"proj/store/open_test.go": "package store\n\nfunc TestOpen() { OpenThing(1); OpenThing(2); OpenThing(3) }\n",
		"proj/models/count.go":    "package models\n\n// Count counts.\nfunc Count(x int) int { return x }\n",
		"proj/util/helper/h.go":   "package helper\n\n// WrapValue wraps.\nfunc WrapValue(x int) int { return x }\n",
		"proj/docs/design.md":     "> status: draft\n\n# The design of the thing store\n\nSee proj/util/helper for details.\n",
		"proj/docs/other.md":      "# Something else\n\nprose\n",
	})
	in, ok := ix.Dir("proj/store", nil)
	require.True(t, ok)
	require.Equal(t, []string{"open.go", "open_test.go"}, in.Files)
	require.Equal(t, map[string]int{".go": 2}, in.Exts)
	require.Equal(t, 2, in.Subtree)
	root, _ := ix.Dir("proj", nil)
	require.Equal(t, 0, len(root.Files))
	require.Equal(t, 6, root.Subtree)
	require.Len(t, root.SubDirs, 4)

	// the mention graph: the store names models and util/helper (qualified imports), the docs name util/helper in prose
	out := ix.Out("proj/store", nil)
	require.Len(t, out, 2)
	dirs := []string{out[0].Dir, out[1].Dir}
	sort.Strings(dirs)
	require.Equal(t, []string{"proj/models", "proj/util/helper"}, dirs)
	require.Equal(t, 1, out[0].Qualified)
	docs := ix.Out("proj/docs", nil)
	require.Len(t, docs, 1)
	require.Equal(t, "proj/util/helper", docs[0].Dir)
	require.Equal(t, 0, docs[0].Qualified) // a bare mention, not a reference by identity

	// resolution
	d, ok := ix.ResolveDir("github.com/org/proj/models")
	require.True(t, ok)
	require.Equal(t, "proj/models", d)
	_, ok = ix.ResolveDir("store") // not a top-level directory
	require.False(t, ok)
	d, ok = ix.ResolveDir("proj")
	require.True(t, ok)
	require.Equal(t, "proj", d)

	// the title index: a heading behind a preface is found, the exact title ranks first
	hits := ix.Titles("The design of the thing store", nil, 3)
	require.NotEmpty(t, hits)
	require.Equal(t, "proj/docs/design.md", hits[0].Name)
	require.GreaterOrEqual(t, hits[0].Score, 1000.0)

	// definition: the declaring file (doc comment + bare) beats the test that calls the name three times
	w := ix.Where("OpenThing", nil, 3)
	require.Equal(t, "proj/store/open.go", w[0].Name)
	require.Equal(t, 1, len(ix.Where("WrapValue", nil, 1)))
	require.Equal(t, "proj/util/helper/h.go", ix.Where("WrapValue", nil, 3)[0].Name) // used qualified in open.go, declared in h.go

	// a source name resolves by base name and by path suffix
	require.Equal(t, []string{"proj/store/open.go"}, ix.ResolveSource("open.go", nil))
	require.Equal(t, []string{"proj/store/open_test.go"}, ix.ResolveSource("store/open_test.go", nil))
	require.Equal(t, []string{"proj/store/open.go", "proj/store/open_test.go"}, ix.Named("open", nil, 5))

	// liveness: a source that is not live disappears from every answer
	live := func(n string) bool { return n != "proj/store/open.go" }
	in, _ = ix.Dir("proj/store", live)
	require.Equal(t, []string{"open_test.go"}, in.Files)
	require.Empty(t, ix.Out("proj/store", live))
	require.NotEqual(t, "proj/store/open.go", ix.Where("OpenThing", live, 1)[0].Name)
	require.Equal(t, 5, ix.Totals(live).Sources)

	// a newer card of the same name replaces the older one (its terms go with it)
	ix.Add(ExtractCard("proj/util/helper/h.go", 2, "package helper\n\nfunc Other() {}\n", 3, 0))

	for _, h := range ix.Mentions("WrapValue", nil) {
		require.NotEqual(t, "proj/util/helper/h.go", h.Name)
	}
}

func TestCardsPersistThroughTheIngestHookAndFollowLiveness(t *testing.T) {
	dir := t.TempDir()
	cfg := testCfg()
	open := func() (*Manager, *Memories) {
		m, err := OpenManager(dir, cfg)
		require.NoError(t, err)
		ms := NewMemories(m, dir, func(toks []int32) string {
			var sb strings.Builder
			for _, t := range toks {
				fmt.Fprintf(&sb, "w%d ", t)
			}
			return sb.String()
		})
		require.NoError(t, ms.OpenGlobalIndex())
		return m, ms
	}
	weave := func(d models.Document) ([]*models.Block, error) {
		return []*models.Block{mkBlock(nil, 1, blockTok, int32(1000+len(d.Text)*37+int(d.Version)))}, nil
	}
	m, ms := open()
	docs := []models.Document{
		{ID: "pkg/a/one.txt", Version: 1, Text: "Alpha title\n\nThe Quokkaville plan names pkg/b."},
		{ID: "pkg/b/two.txt", Version: 1, Text: "Beta title\n\nQuokkaville is mentioned here as well."},
	}
	_, err := Documents(m.Global(), docs, weave, 1)
	require.NoError(t, err)
	view := func(ms *Memories) (*CardView, func()) {
		sn := ms.Global().LexView()
		return sn.Cards(), sn.Close
	}
	cv, done := view(ms)
	require.Equal(t, 2, cv.Totals().Sources)
	require.Len(t, cv.Mentions("Quokkaville"), 2)
	done()
	require.NoError(t, m.Close())

	// reopen: the index is read from the file at the first question
	m, ms = open()
	cv, done = view(ms)
	require.Equal(t, 2, cv.Totals().Sources)
	d, ok := cv.ResolveDir("pkg/b")
	require.True(t, ok)
	require.Equal(t, "pkg/b", d)
	done()
	// forgetting a source hides its card at once
	_, err = m.Global().ForgetSource("pkg/a/one.txt")
	require.NoError(t, err)
	cv, done = view(ms)
	require.Equal(t, 1, cv.Totals().Sources)
	require.Len(t, cv.Mentions("Quokkaville"), 1)
	in, _ := cv.Dir("pkg/a")
	require.Empty(t, in.Files)
	done()
	// a new version replaces the old card; the old text's terms are gone
	_, err = Documents(m.Global(), []models.Document{{ID: "pkg/b/two.txt", Version: 2, Text: "Beta title\n\nNothing about the village anymore."}}, weave, 1)
	require.NoError(t, err)
	cv, done = view(ms)
	require.Empty(t, cv.Mentions("Quokkaville"))
	done()
	require.NoError(t, m.Close())
}

// A document whose card is missing (the process died between the store commit and the card append, or the store is older than the cards) gets its card from
// the stored blocks at the first question.
func TestMissingCardsAreBuiltFromTheStoredBlocks(t *testing.T) {
	dir := t.TempDir()
	cfg := testCfg()
	text := func(toks []int32) string {
		var sb strings.Builder
		for _, t := range toks {
			fmt.Fprintf(&sb, "pkg/word%d ", t)
		}
		return sb.String()
	}
	weave := func(d models.Document) ([]*models.Block, error) {
		return []*models.Block{mkBlock(nil, 1, blockTok, int32(1000+len(d.Text)*37))}, nil
	}
	m, err := OpenManager(dir, cfg)
	require.NoError(t, err)
	ms := NewMemories(m, dir, text)
	require.NoError(t, ms.OpenGlobalIndex())
	_, err = Documents(m.Global(), []models.Document{{ID: "x/a.txt", Version: 1, Text: "alpha document text here"}, {ID: "x/b.txt", Version: 1, Text: "beta document"}}, weave, 1)
	require.NoError(t, err)
	require.NoError(t, m.Close())
	require.NoError(t, os.Remove(filepath.Join(dir, "global-cards.dat")))

	m, err = OpenManager(dir, cfg)
	require.NoError(t, err)
	defer m.Close()
	ms = NewMemories(m, dir, text)
	require.NoError(t, ms.OpenGlobalIndex())
	sn := ms.Global().LexView()
	cv := sn.Cards()
	require.Equal(t, 2, cv.Totals().Sources)
	in, ok := cv.Dir("x")
	require.True(t, ok)
	require.Equal(t, []string{"a.txt", "b.txt"}, in.Files)
	sn.Close()
	// and the repaired cards are on disk: a second open finds them without the blocks
	fi, err := os.Stat(filepath.Join(dir, "global-cards.dat"))
	require.NoError(t, err)
	require.Greater(t, fi.Size(), int64(0))
}
