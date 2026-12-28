package store

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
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

// refCard is a card that only names other sources.
func refCard(name string, runs ...string) *SourceCard {
	c := &SourceCard{Name: name}
	for _, r := range runs {
		c.Refs = append(c.Refs, CardRef{Run: r, N: 1})
	}
	return c
}

// refIndex is an index of a project whose directories are named by references.
func refIndex() *CardIndex {
	ix := NewCardIndex()
	for _, n := range []string{"proj/core/worker.py", "proj/model/x.py", "proj/api/deep/h.py", "proj/top.py", "one/a/b/f.py", "two/a/b/f.py"} {
		ix.Add(&SourceCard{Name: n})
	}
	return ix
}

func TestExtractCard(t *testing.T) {
	t.Run("a text without a final newline counts its last line", func(t *testing.T) {
		assert.Equal(t, int64(2), ExtractCard("a", 1, "one\ntwo", 0, 0).Lines)
		assert.Equal(t, int64(2), ExtractCard("a", 1, "one\ntwo\n", 0, 0).Lines)
		assert.Zero(t, ExtractCard("a", 1, "", 0, 0).Lines)
	})
	t.Run("only the first part of a huge text is scanned for words, the counters stay exact", func(t *testing.T) {
		text := "Frontword\n" + strings.Repeat("ab \n", cardMaxScan/4) + "Tailword\n"
		c := ExtractCard("huge", 1, text, 0, 0)
		assert.Equal(t, int64(len(text)), c.Bytes)
		assert.Equal(t, int64(cardMaxScan/4+2), c.Lines)
		ix := NewCardIndex()
		ix.Add(c)
		assert.Len(t, ix.Mentions("Frontword", nil), 1)
		assert.Empty(t, ix.Mentions("Tailword", nil))
	})
	t.Run("the most frequent references are kept when there are too many", func(t *testing.T) {
		var sb strings.Builder
		for i := 0; i < cardMaxRefs+20; i++ {
			fmt.Fprintf(&sb, "lib/part%d\n", i)
		}
		sb.WriteString("lib/part147 lib/part147\n")
		c := ExtractCard("a", 1, sb.String(), 0, 0)
		require.Len(t, c.Refs, cardMaxRefs)
		assert.Equal(t, CardRef{Run: "lib/part147", N: 3}, c.Refs[0])
	})
	t.Run("the word table keeps names before plain words", func(t *testing.T) {
		var sb strings.Builder
		for i := 0; i < cardMaxTerms; i++ {
			fmt.Fprintf(&sb, "Name_%04d ", i)
		}
		sb.WriteString("plainx plainx plainx")
		c := ExtractCard("a", 1, sb.String(), 0, 0)
		require.Len(t, c.Terms, cardMaxTerms)
		for _, tm := range c.Terms {
			assert.NotEqual(t, TermHash("plainx"), tm.H)
		}
	})
	t.Run("a long number is no word", func(t *testing.T) {
		assert.Empty(t, ExtractCard("a", 1, "1234567 is short", 0, 0).Terms)
	})
}

func Test_allDigits(t *testing.T) {
	t.Run("digits only", func(t *testing.T) { assert.True(t, allDigits("0123456789")) })
	t.Run("a letter among digits", func(t *testing.T) { assert.False(t, allDigits("12a4")) })
}

func Test_refOf(t *testing.T) {
	cases := []struct{ name, raw, want string }{
		{"path", "a/b/c", "a/b/c"},
		{"path in a sentence end", "a/b/c.", "a/b/c"},
		{"parent path keeps its dots", "../model/x", "../model/x"},
		{"two parents", "../../x/y", "../../x/y"},
		{"current directory", "./a/b", "./a/b"},
		{"dotted name", "core.worker.run", "core.worker.run"},
		{"relative dotted name", "..model.x", "..model.x"},
		{"ellipsis in front", "...and.more", ""},
		{"empty path element", "a//b", ""},
		{"path of numbers", "12/34", ""},
		{"version number", "1.2.3", ""},
		{"abbreviation", "e.g", ""},
		{"plain word", "word", ""},
		{"too long", strings.Repeat("a/", cardMaxRun) + "b", ""},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) { assert.Equal(t, c.want, refOf(c.raw, strings.Trim(c.raw, "./-"))) })
	}
}

func Test_refClass(t *testing.T) {
	t.Run("paths, relative names, module paths and calls in this order", func(t *testing.T) {
		assert.Equal(t, 0, refClass("a/b"))
		assert.Equal(t, 0, refClass("../a/b"))
		assert.Equal(t, 1, refClass("..a.b"))
		assert.Equal(t, 2, refClass("a.b.c"))
		assert.Equal(t, 3, refClass("a.b"))
	})
}

func Test_cutRunes(t *testing.T) {
	t.Run("a short text stays", func(t *testing.T) { assert.Equal(t, "äb", cutRunes("äb", 3)) })
	t.Run("a cut never splits a character", func(t *testing.T) {
		assert.Equal(t, "a", cutRunes("aäb", 2))
		assert.Equal(t, "aä", cutRunes("aäb", 3))
	})
}

func Test_decodeCard(t *testing.T) {
	card := ExtractCard("dir/a.txt", 3, "Title line\n\nnames lib/part and Elephantine words\n", 12, 99)
	payload := func(c *SourceCard) []byte {
		rec := encodeCard(c)[len(cardSync):]
		n, k := binary.Uvarint(rec)
		return rec[k : k+int(n)]
	}
	t.Run("round trip", func(t *testing.T) {
		got, ok := decodeCard(payload(card))
		assert.True(t, ok)
		assert.Equal(t, card, got)
	})
	t.Run("every cut payload is refused", func(t *testing.T) {
		assert.Equal(t, -1, firstBadCut(payload(card), func(b []byte) error {
			if _, ok := decodeCard(b); !ok {
				return errShort
			}
			return nil
		}))
	})
	t.Run("a card without a name is refused", func(t *testing.T) {
		_, ok := decodeCard(payload(&SourceCard{}))
		assert.False(t, ok)
	})
	t.Run("a version above 32 bits is refused", func(t *testing.T) {
		p := binary.AppendUvarint([]byte{1, 'a'}, 1<<33)
		_, ok := decodeCard(append(p, 0, 0, 0, 0, 0, 0, 0))
		assert.False(t, ok)
	})
}

func Test_readCards(t *testing.T) {
	a, b := encodeCard(&SourceCard{Name: "a"}), encodeCard(&SourceCard{Name: "b"})
	read := func(t *testing.T, data ...[]byte) []string {
		t.Helper()
		p := filepath.Join(t.TempDir(), "cards.dat")
		require.NoError(t, os.WriteFile(p, bytes.Join(data, nil), 0o600))
		var names []string
		require.NoError(t, readCards(p, func(c *SourceCard) { names = append(names, c.Name) }))
		return names
	}
	t.Run("an impossible length is skipped", func(t *testing.T) {
		bad := binary.AppendUvarint(append([]byte(nil), cardSync[:]...), 1<<40)
		assert.Equal(t, []string{"a", "b"}, read(t, a, bad, b))
	})
	t.Run("the file ends inside a length", func(t *testing.T) {
		assert.Equal(t, []string{"a"}, read(t, a, cardSync[:], []byte{0x80}))
	})
	t.Run("the file ends inside a payload", func(t *testing.T) {
		assert.Equal(t, []string{"a"}, read(t, a, b[:len(b)-2]))
	})
	t.Run("an unusable path is an error", func(t *testing.T) {
		assert.Error(t, readCards("bad\x00name", func(*SourceCard) {}))
	})
}

func TestCardIndex_Len(t *testing.T) {
	t.Run("a newer card of a name does not count twice", func(t *testing.T) {
		ix := NewCardIndex()
		assert.Zero(t, ix.Len())
		ix.Add(&SourceCard{Name: "a", Version: 1})
		ix.Add(&SourceCard{Name: "a", Version: 2})
		ix.Add(&SourceCard{Name: "b"})
		assert.Equal(t, 2, ix.Len())
	})
}

func Test_extOf(t *testing.T) {
	t.Run("extension of a base name", func(t *testing.T) {
		assert.Equal(t, ".go", extOf("a.b.go"))
		assert.Empty(t, extOf("Makefile"))
		assert.Empty(t, extOf(".gitignore"))
	})
}

func TestCardIndex_Dir(t *testing.T) {
	ix := NewCardIndex()
	ix.Add(&SourceCard{Name: "d/a.go", Bytes: 10, Lines: 2, Tokens: 5, TimeMs: 300})
	ix.Add(&SourceCard{Name: "d/b.md", Bytes: 20, Lines: 3, Tokens: 6, TimeMs: 100})
	ix.Add(&SourceCard{Name: "d/sub/c.go", Tokens: 7, TimeMs: 900})
	t.Run("counters of the direct files and totals of the subtree", func(t *testing.T) {
		in, ok := ix.Dir("d", nil)
		require.True(t, ok)
		assert.Equal(t, int64(30), in.Bytes)
		assert.Equal(t, int64(5), in.Lines)
		assert.Equal(t, int64(11), in.Tokens)
		assert.Equal(t, int64(100), in.FirstMs)
		assert.Equal(t, int64(300), in.LastMs)
		assert.Equal(t, ".go", in.Dominant, "a tie goes to the first extension")
		assert.Equal(t, []DirBrief{{Path: "d/sub", Files: 1}}, in.SubDirs)
		assert.Equal(t, 3, in.Subtree)
		assert.Equal(t, int64(18), in.SubTok)
	})
	t.Run("an unknown directory", func(t *testing.T) {
		_, ok := ix.Dir("nowhere", nil)
		assert.False(t, ok)
	})
	t.Run("a directory whose sources are all gone", func(t *testing.T) {
		_, ok := ix.Dir("d", func(string) bool { return false })
		assert.False(t, ok)
	})
}

func TestCardIndex_subtree(t *testing.T) {
	t.Run("an unknown directory is empty", func(t *testing.T) {
		n, tok := refIndex().subtree("nowhere", nil)
		assert.Zero(t, n)
		assert.Zero(t, tok)
	})
}

func TestCardIndex_ResolveDir(t *testing.T) {
	ix := refIndex()
	t.Run("nothing but separators", func(t *testing.T) {
		_, ok := ix.ResolveDir("./")
		assert.False(t, ok)
	})
	t.Run("a path that ends in two directories is ambiguous", func(t *testing.T) {
		_, ok := ix.ResolveDir("a/b")
		assert.False(t, ok)
	})
	t.Run("a longer form of the same path is not", func(t *testing.T) {
		d, ok := ix.ResolveDir("github.com/two/a/b")
		assert.True(t, ok)
		assert.Equal(t, "two/a/b", d)
	})
}

func TestCardIndex_ResolveSource(t *testing.T) {
	ix := refIndex()
	t.Run("the exact name wins", func(t *testing.T) {
		assert.Equal(t, []string{"one/a/b/f.py"}, ix.ResolveSource("one/a/b/f.py", nil))
	})
	t.Run("a base name names every source that has it", func(t *testing.T) {
		assert.Equal(t, []string{"one/a/b/f.py", "two/a/b/f.py"}, ix.ResolveSource("`f.py`", nil))
	})
	t.Run("a source that is gone is not found by its exact name", func(t *testing.T) {
		assert.Empty(t, ix.ResolveSource("one/a/b/f.py", func(string) bool { return false }))
	})
	t.Run("an empty string names nothing", func(t *testing.T) { assert.Nil(t, ix.ResolveSource("''", nil)) })
}

func TestCardIndex_Named(t *testing.T) {
	t.Run("case does not matter and the limit holds", func(t *testing.T) {
		ix := refIndex()
		assert.Equal(t, []string{"one/a/b/f.py", "two/a/b/f.py"}, ix.Named("F.PY", nil, 0))
		assert.Equal(t, []string{"one/a/b/f.py"}, ix.Named("f.py", nil, 1))
		assert.Empty(t, ix.Named("nothing", nil, 0))
	})
}

func TestCardIndex_Out(t *testing.T) {
	t.Run("directories are ranked by qualified sources, sources, mentions and name", func(t *testing.T) {
		ix := NewCardIndex()
		for _, d := range []string{"alpha", "beta", "gamma", "delta", "epsi"} {
			ix.Add(&SourceCard{Name: "r/" + d + "/x.txt"})
		}
		ix.Add(refCard("r/app/one.go", "host/r/gamma", "r/beta", "r/alpha", "r/delta", "r/delta", "r/epsi"))
		ix.Add(refCard("r/app/sub/two.go", "r/beta"))
		ix.Add(refCard("r/app/readme.md", "r/alpha", "r/alpha", "r/alpha"))
		assert.Equal(t, []DirRefCount{
			{Dir: "r/gamma", Files: 1, Mentions: 1, Qualified: 1, Stored: true},
			{Dir: "r/beta", Files: 2, Mentions: 2, Stored: true},
			{Dir: "r/delta", Files: 1, Mentions: 2, Stored: true},
			{Dir: "r/alpha", Files: 1, Mentions: 1, Stored: true},
			{Dir: "r/epsi", Files: 1, Mentions: 1, Stored: true},
		}, ix.Out("r/app", nil), "the prose file does not speak for the directory")
	})
	t.Run("a directory below a known project that holds no sources is reported as not stored", func(t *testing.T) {
		ix := refIndex()
		ix.Add(refCard("proj/core/other.py", "github.com/o/proj/gone"))
		assert.Equal(t, []DirRefCount{{Dir: "proj/gone", Files: 1, Mentions: 1, Qualified: 1}}, ix.Out("proj/core", nil))
	})
	t.Run("a directory does not refer to itself, its parents or its children", func(t *testing.T) {
		ix := refIndex()
		ix.Add(refCard("proj/api/z.py", "proj/api", "proj/api/deep", "./deep/h"))
		assert.Empty(t, ix.Out("proj/api", nil))
	})
	t.Run("an unknown directory refers to nothing", func(t *testing.T) { assert.Empty(t, refIndex().Out("nowhere", nil)) })
}

func TestCardIndex_refDir(t *testing.T) {
	ix := refIndex()
	cases := []struct {
		name, src, run, want string
		qual, ok             bool
	}{
		{"parent path to a module", "proj/api/deep/h.py", "../../model/x", "proj/model", true, true},
		{"relative module name", "proj/api/deep/h.py", "..deep.h", "proj/api/deep", true, true},
		{"file of the own directory", "proj/api/deep/h.py", "./h.py", "proj/api/deep", true, true},
		{"relative path to a directory without sources", "proj/api/deep/h.py", "../missing/more", "proj/api/missing/more", true, true},
		{"relative path above the root", "proj/api/deep/h.py", "../../../../x/y", "", true, false},
		{"module path from a top-level directory", "x.py", "proj.core.worker", "proj/core", false, true},
		{"qualified path to a directory without sources", "x.py", "github.com/o/proj/gone", "proj/gone", true, true},
		{"file of a top-level directory", "x.py", "proj/notes.md", "proj", false, true},
		{"last element is a symbol", "x.py", "api/deep/Thing", "proj/api/deep", false, true},
		{"last two elements are a file and a symbol", "x.py", "ext/api/deep/file/Thing", "proj/api/deep", true, true},
		{"unknown path", "x.py", "lib/other/Thing", "", false, false},
		{"empty element", "x.py", "lib//Thing", "", false, false},
		{"empty reference", "x.py", "", "", false, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			d, qual, ok := ix.refDir(c.src, c.run)
			assert.Equal(t, c.ok, ok)
			if c.ok {
				assert.Equal(t, c.want, d)
				assert.Equal(t, c.qual, qual)
			}
		})
	}
}

func TestCardIndex_resolveRel(t *testing.T) {
	ix := refIndex()
	t.Run("the root itself is no directory", func(t *testing.T) {
		_, ok := ix.resolveRel("proj", "../top")
		assert.False(t, ok, "top is no directory and the reference has one element")
	})
	t.Run("a module of the parent directory", func(t *testing.T) {
		d, ok := ix.resolveRel("proj/core", "../top")
		assert.True(t, ok)
		assert.Equal(t, "proj", d)
	})
}

func TestCardIndex_descend(t *testing.T) {
	ix := refIndex()
	t.Run("an empty element ends the path", func(t *testing.T) {
		d, ok := ix.descend("proj", []string{"core", "", "x"})
		assert.True(t, ok)
		assert.Equal(t, "proj/core", d)
	})
	t.Run("one unknown element at the root is not a directory", func(t *testing.T) {
		_, ok := ix.descend("", []string{"unknown"})
		assert.False(t, ok)
	})
	t.Run("a stored directory is entered", func(t *testing.T) {
		d, ok := ix.descend("", []string{"proj", "api", "deep"})
		assert.True(t, ok)
		assert.Equal(t, "proj/api/deep", d)
	})
}

func Test_fileName(t *testing.T) {
	for name, want := range map[string]bool{"a.go": true, "x.html5": true, "noext": false, ".hidden": false, "end.": false, "a.toolong": false, "a.g-o": false} {
		t.Run(name, func(t *testing.T) { assert.Equal(t, want, fileName(name)) })
	}
}

func Test_joinRest(t *testing.T) {
	t.Run("elements behind a directory", func(t *testing.T) {
		assert.Empty(t, joinRest(nil))
		assert.Equal(t, "/a/b", joinRest([]string{"a", "b"}))
	})
}

func TestCardIndex_hasStem(t *testing.T) {
	ix := refIndex()
	t.Run("name with, without extension and in other case", func(t *testing.T) {
		assert.True(t, ix.hasStem("proj/core", "worker"))
		assert.True(t, ix.hasStem("proj/core", "Worker.pyc"))
		assert.False(t, ix.hasStem("proj/core", "work"))
	})
	t.Run("unknown directory", func(t *testing.T) { assert.False(t, ix.hasStem("nowhere", "worker")) })
}

func TestTermHit_Better(t *testing.T) {
	base := TermHit{Name: "m", TF: 5, Bare: 3, Lead: 1, Tokens: 100}
	cases := []struct {
		name  string
		worse TermHit
	}{
		{"declared at the start of a line", TermHit{Name: "a", TF: 9, Bare: 9, Tokens: 1}},
		{"used without a qualifier more often", TermHit{Name: "a", TF: 9, Bare: 2, Lead: 1, Tokens: 1}},
		{"used more often", TermHit{Name: "a", TF: 4, Bare: 3, Lead: 1, Tokens: 1}},
		{"shorter source", TermHit{Name: "a", TF: 5, Bare: 3, Lead: 1, Tokens: 200}},
		{"name decides a tie", TermHit{Name: "n", TF: 5, Bare: 3, Lead: 1, Tokens: 100}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			assert.True(t, base.Better(c.worse))
			assert.False(t, c.worse.Better(base))
		})
	}
}

func TestRankHits(t *testing.T) {
	t.Run("a file comes before its variants even when they use the name more", func(t *testing.T) {
		got := RankHits([]TermHit{{Name: "p/gate_test.go", TF: 9, Bare: 9}, {Name: "q/other.go", TF: 5, Bare: 5}, {Name: "p/gate.go", TF: 1, Bare: 1}})
		var names []string
		for _, h := range got {
			names = append(names, h.Name)
		}
		assert.Equal(t, []string{"p/gate.go", "p/gate_test.go", "q/other.go"}, names)
	})
	t.Run("the same stem in another directory is no variant", func(t *testing.T) {
		got := RankHits([]TermHit{{Name: "a/gate_test.go", TF: 9, Bare: 9}, {Name: "b/gate.go", TF: 1, Bare: 1}})
		assert.Equal(t, "a/gate_test.go", got[0].Name)
	})
}

func TestCardIndex_Where(t *testing.T) {
	t.Run("only the best k sources", func(t *testing.T) {
		ix := buildIndex(map[string]string{"a.txt": "Quokkaville\n", "b.txt": "x Quokkaville Quokkaville\n", "c.txt": "x Quokkaville\n"})
		assert.Len(t, ix.Where("Quokkaville", nil, 0), 3)
		top := ix.Where("Quokkaville", nil, 1)
		require.Len(t, top, 1)
		assert.Equal(t, "a.txt", top[0].Name)
	})
}

func TestCardIndex_TermDF(t *testing.T) {
	t.Run("live sources that hold the word", func(t *testing.T) {
		ix := buildIndex(map[string]string{"a.txt": "Quokkaville\n", "b.txt": "Quokkaville Quokkaville\n", "c.txt": "nothing here\n"})
		assert.Equal(t, 2, ix.TermDF("Quokkaville", nil))
		assert.Equal(t, 1, ix.TermDF("Quokkaville", func(n string) bool { return n == "b.txt" }))
		assert.Zero(t, ix.TermDF("Unknown", nil))
	})
}

func TestCardIndex_Titles(t *testing.T) {
	ix := buildIndex(map[string]string{
		"a.md": "# Store design\n",
		"b.md": "# The store design in detail\n",
		"c.md": "# Design of gardens\n",
	})
	names := func(hs []TitleHit) (out []string) {
		for _, h := range hs {
			out = append(out, h.Name)
		}
		return out
	}
	t.Run("a whole line, then a line that contains the words, then shared words", func(t *testing.T) {
		hs := ix.Titles("store DESIGN", nil, 0)
		require.Equal(t, []string{"a.md", "b.md", "c.md"}, names(hs))
		assert.GreaterOrEqual(t, hs[0].Score, 1000.0)
		assert.GreaterOrEqual(t, hs[1].Score, 100.0)
		assert.Equal(t, "# The store design in detail", hs[1].Head)
		assert.Less(t, hs[2].Score, 100.0)
	})
	t.Run("the limit cuts the list", func(t *testing.T) { assert.Equal(t, []string{"a.md"}, names(ix.Titles("store design", nil, 1))) })
	t.Run("a word no title has is ignored", func(t *testing.T) {
		assert.Equal(t, []string{"c.md"}, names(ix.Titles("unheard gardens", nil, 0)))
	})
	t.Run("sources that are gone are left out", func(t *testing.T) {
		assert.Equal(t, []string{"b.md"}, names(ix.Titles("store design", func(n string) bool { return n == "b.md" }, 0)))
	})
	t.Run("a query without words finds nothing", func(t *testing.T) { assert.Nil(t, ix.Titles("? !", nil, 0)) })
}

func TestCardIndex_Card(t *testing.T) {
	ix := refIndex()
	t.Run("the card of a live source", func(t *testing.T) {
		c, ok := ix.Card("proj/top.py", nil)
		require.True(t, ok)
		assert.Equal(t, "proj/top.py", c.Name)
	})
	t.Run("a dead or unknown source has none", func(t *testing.T) {
		_, ok := ix.Card("proj/top.py", func(string) bool { return false })
		assert.False(t, ok)
		_, ok = ix.Card("nothing", nil)
		assert.False(t, ok)
	})
}

func Test_headLines(t *testing.T) {
	t.Run("headings behind the first lines stand alone, lines far down are not looked at", func(t *testing.T) {
		text := "one\ntwo\nthree\nfour\n\nHeading\n\nfive\nsix\n" + strings.Repeat("\n", cardHeadScan) + "Late heading\n\n"
		assert.Equal(t, []string{"one", "two", "three", "Heading"}, headLines(text))
	})
}
