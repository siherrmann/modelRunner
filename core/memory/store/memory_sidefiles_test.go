package store

import (
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

// moved from brain (W2.5 b): enclosingTops lives with the titles side file.
func TestEnclosingTops(t *testing.T) {
	texts := []string{
		"package x\n\nfunc (s *S) Alpha(a int) error {\n\tx := 1\n",
		"\ty := call(x)\n\treturn nil\n}\n\nfunc Beta() {\n\tfoo()",
		"()\n\tbar()\n}\n",
	}
	tops := enclosingTops(texts)
	require.Equal(t, "", tops[0])
	require.Equal(t, "func (s *S) Alpha(a int) error {", tops[1], "the second block continues Alpha's body")
	require.Equal(t, "func Beta() {", tops[2])
}

func TestEnclosingTopsHeadings(t *testing.T) {
	texts := []string{
		"intro paragraph, line one\ncontinues here and there\n\n## 3. Index designs measured\n\nfirst words of section three ",
		"continue the section text here. more words.\n\nanother paragraph",
	}
	tops := enclosingTops(texts)
	require.Equal(t, "## 3. Index designs measured", tops[1], "a heading standing alone between blank lines is a top line; prose lines are not")
}

// TestTitleBookIsAnIndex: the book answers from the titles file (offsets, not copies of the titles), keeps the first title of a block, survives a
// reload, and re-indexes a file that was rewritten behind its back (a revert filters it).
func TestTitleBookIsAnIndex(t *testing.T) {
	dir := t.TempDir()
	m, err := OpenManager(dir, testCfg())
	require.NoError(t, err)
	defer m.Close()
	ms := NewMemories(m, dir, structText)
	gm := ms.Global()
	mk := func(n int, base int32) []*models.Block {
		var out []*models.Block
		for i := 0; i < n; i++ {
			out = append(out, &models.Block{Tokens: []int32{base + int32(i), base + 1000}})
		}
		return out
	}
	doc := models.Document{ID: "pkg/a.go", Meta: map[string]string{"title": "Alpha file"}}
	refs := []models.Ref{101, 102, 103}
	ms.NoteTitles(gm, doc, refs, mk(3, 10))
	ms.NoteTitles(gm, models.Document{ID: "pkg/b.go"}, []models.Ref{104, 105}, mk(2, 50))
	ms.NoteTitles(gm, models.Document{ID: "other"}, []models.Ref{102, 106}, mk(2, 70)) // 102 keeps its first title
	for ref, want := range map[models.Ref]string{101: "Alpha file", 102: "Alpha file", 104: "pkg/b.go", 106: "other"} {
		require.Equal(t, want, ms.Titles.Title(ref), "ref %d", ref)
	}
	require.Equal(t, "", ms.Titles.Title(999))
	f := ms.Titles.files[gm.File("titles.jsonl")]
	require.Equal(t, 1, len(f.runs), "the lines of consecutive refs are one run")
	require.Equal(t, uint32(6), f.runs[0].n)
	ms.NoteTitles(gm, models.Document{ID: "far"}, []models.Ref{200}, mk(1, 90))
	require.Equal(t, 2, len(f.runs), "a gap in the refs starts a new run")
	require.Equal(t, "far", ms.Titles.Title(200))
	require.Equal(t, "pkg/b.go", ms.Titles.Title(105), "a line in the middle of a run")
	// a second book over the same file (a restart) sees the same titles
	t2 := newTitleBook()
	t2.load(gm.File("titles.jsonl"), true)
	require.Equal(t, "Alpha file", t2.Title(103))
	require.Equal(t, "other", t2.Title(106))
	// the file is rewritten without ref 101 (what a revert does): the book finds the others at their new offsets
	require.NoError(t, cleanRefFiles(filepath.Dir(gm.File("titles.jsonl")), "global-", map[models.Ref]bool{101: true}))
	require.Equal(t, "Alpha file", ms.Titles.Title(102))
	require.Equal(t, "pkg/b.go", ms.Titles.Title(105))
	require.Equal(t, "", ms.Titles.Title(101))
}

// TestTitleBookRandomized: documents of 1..150 blocks (runs are cut at 64 lines) with gaps and out-of-order refs; every title is found, before and after
// a reload of the file.
func TestTitleBookRandomized(t *testing.T) {
	dir := t.TempDir()
	m, err := OpenManager(dir, testCfg())
	require.NoError(t, err)
	defer m.Close()
	ms := NewMemories(m, dir, structText)
	gm := ms.Global()
	r := rand.New(rand.NewSource(4))
	want := map[models.Ref]string{}
	next := models.Ref(1000)
	for d := 0; d < 60; d++ {
		n := 1 + r.Intn(150)
		var refs []models.Ref
		var blocks []*models.Block
		for i := 0; i < n; i++ {
			refs = append(refs, next)
			blocks = append(blocks, &models.Block{Tokens: []int32{int32(i), 7}})
			next++
		}
		if d%9 == 4 { // a document that lands below the refs written so far
			for i := range refs {
				refs[i] -= models.Ref(400 + r.Intn(3)*0)
			}
		}
		title := fmt.Sprintf("doc-%d", d)
		ms.NoteTitles(gm, models.Document{ID: title}, refs, blocks)
		for _, ref := range refs {
			if _, ok := want[ref]; !ok {
				want[ref] = title
			}
		}
		next += models.Ref(r.Intn(5))
	}
	check := func(what string, tb *TitleBook) {
		for ref, title := range want {
			if got := tb.Title(ref); got != title {
				t.Fatalf("%s: title of %d is %q, want %q", what, ref, got, title)
			}
		}
		if got := tb.Title(next + 10); got != "" {
			t.Fatalf("%s: unknown ref has title %q", what, got)
		}
	}
	check("live", ms.Titles)
	t2 := newTitleBook()
	t2.load(gm.File("titles.jsonl"), true)
	check("reloaded", t2)
	if f := t2.files[gm.File("titles.jsonl")]; len(f.runs) >= len(want)/4 {
		t.Fatalf("%d runs for %d blocks: the index is not compact", len(f.runs), len(want))
	}
}

func TestTitleFile_read(t *testing.T) {
	path := filepath.Join(t.TempDir(), "titles.jsonl")
	long := strings.Repeat("x", 20000)
	require.NoError(t, os.WriteFile(path, []byte(fmt.Sprintf("{\"r\":1,\"t\":%q}\n{\"r\":2,\"t\":\"two\"}\n{\"r\":3,\"t\":%q}", long, long)), 0o644))
	f := &titleFile{path: path}
	f.scan()
	t.Run("lines longer than the read buffer", func(t *testing.T) {
		for i, want := range []string{long, "two", long} {
			r, ok := f.read(uint64(i + 1))
			require.True(t, ok, "ref %d", i+1)
			require.Equal(t, want, r.Title)
		}
	})
	t.Run("an unknown ref", func(t *testing.T) {
		_, ok := f.read(4)
		require.False(t, ok)
	})
}

func Test_lineRef(t *testing.T) {
	cases := []struct {
		name, line string
		want       uint64
		ok         bool
	}{
		{"ref in front", `{"r":123,"t":"x"}`, 123, true},
		{"ref behind the title", `{"t":"x","r":5}`, 5, true},
		{"no number", `{"r":"x"}`, 0, false},
		{"no record", `garbage`, 0, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got, ok := lineRef([]byte(c.line))
			assert.Equal(t, c.ok, ok)
			assert.Equal(t, c.want, got)
		})
	}
}

func TestTitleFile_scan(t *testing.T) {
	t.Run("the first line of a ref wins over a later one", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "titles.jsonl")
		jsonLines(t, p, titleRec{Ref: 5, Title: "five"}, titleRec{Ref: 6, Title: "six"}, titleRec{Ref: 3, Title: "three"}, titleRec{Ref: 6, Title: "late"})
		b := newTitleBook()
		b.load(p, true)
		for ref, want := range map[models.Ref]string{3: "three", 5: "five", 6: "six", 7: ""} {
			assert.Equal(t, want, b.Title(ref))
		}
	})
}

func TestTitleBook_Of(t *testing.T) {
	p := filepath.Join(t.TempDir(), "titles.jsonl")
	jsonLines(t, p, titleRec{Ref: 5, Title: "doc", Ctx: "func A() {"})
	b := newTitleBook()
	b.load(p, true)
	t.Run("title and structure line", func(t *testing.T) {
		title, ctx := b.Of(5)
		assert.Equal(t, "doc", title)
		assert.Equal(t, "func A() {", ctx)
	})
	t.Run("a file that is gone", func(t *testing.T) {
		require.NoError(t, os.Remove(p))
		title, ctx := b.Of(5)
		assert.Empty(t, title)
		assert.Empty(t, ctx)
	})
}

func TestMemory_AppendSummaries(t *testing.T) {
	t.Run("a missing directory", func(t *testing.T) {
		pm := &Memory{Kind: models.User, Dir: filepath.Join(t.TempDir(), "none")}
		assert.Error(t, pm.AppendSummaries([]models.SummaryRec{{Text: "x"}}))
	})
}

func TestMemory_RunSummaries(t *testing.T) {
	run := func(t *testing.T, dir string) (*Memory, []models.SummaryRec, error, int) {
		pm := ramMem()
		pm.Dir = dir
		feedBlocks(pm, 0, synthBlocks(120))
		calls := 0
		recs, err := pm.RunSummaries(&fakeSum{}, 2, func() { calls++ })
		return pm, recs, err, calls
	}
	t.Run("the summaries are written down", func(t *testing.T) {
		pm, recs, err, calls := run(t, t.TempDir())
		require.NoError(t, err)
		require.NotEmpty(t, recs)
		assert.Equal(t, 1, calls)
		b, err := os.ReadFile(pm.File("summaries.jsonl"))
		require.NoError(t, err)
		assert.Len(t, splitLines(b), len(recs))
	})
	t.Run("a file that cannot be written", func(t *testing.T) {
		_, recs, err, _ := run(t, filepath.Join(t.TempDir(), "none"))
		assert.Error(t, err)
		assert.NotEmpty(t, recs)
	})
}

func TestMemories_OpenGlobalIndex(t *testing.T) {
	t.Run("a store filled without a structure is fed and its summaries come back", func(t *testing.T) {
		m, dir := open(t, testCfg())
		_, err := Documents(m.Global(), corpusDocs(5, 0, 7, 40), weaveToy, 1)
		require.NoError(t, err)
		refs := m.Global().allRefs()
		require.Greater(t, len(refs), 256)
		jsonLines(t, filepath.Join(dir, "global-summaries.jsonl"), models.SummaryRec{Text: "w105 w110 story", Members: []uint64{uint64(refs[0])}}, models.SummaryRec{})
		ms := NewMemories(m, dir, structText)
		require.NoError(t, ms.OpenGlobalIndex())
		s := ms.Global().ReadView()
		defer s.Close()
		assert.Equal(t, len(refs), s.Len())
		assert.Len(t, ms.Global().idx.bi.M.sumUnits, 1)
		x := ms.Global().idx
		require.NoError(t, ms.OpenGlobalIndex())
		assert.Same(t, x, ms.Global().idx, "the second call changes nothing")
	})
	t.Run("blocks written while no structure was open are fed later", func(t *testing.T) {
		dir := t.TempDir()
		e := openStructEnv(t, dir, testCfg())
		e.ingest(t, corpusDocs(5, 0, 7, 40))
		n := e.m.Global().Blocks()
		require.NoError(t, e.m.Close())
		m, err := OpenManager(dir, testCfg())
		require.NoError(t, err)
		_, err = Documents(m.Global(), corpusDocs(6, 7, 1, 4), weaveToy, 1)
		require.NoError(t, err)
		require.NoError(t, m.Close())
		e = openStructEnv(t, dir, testCfg())
		defer e.m.Close()
		s := e.pm.ReadView()
		defer s.Close()
		assert.Equal(t, int(n)+4, s.Len())
	})
}

func TestMemories_AttachPerson(t *testing.T) {
	t.Run("a document the person ingests gets a card", func(t *testing.T) {
		m, dir := open(t, testCfg())
		sc := contextOf(t, m, "alice").UserScope()
		pm, err := NewMemories(m, dir, structText).AttachPerson("alice", sc, true)
		require.NoError(t, err)
		_, err = Documents(sc, corpusDocs(5, 0, 1, 4), weaveToy, 1)
		require.NoError(t, err)
		_, ok := pm.cardIndex().Card("doc0", nil)
		assert.True(t, ok)
	})
}

func TestMemories_Group(t *testing.T) {
	t.Run("only for members", func(t *testing.T) {
		m, _ := teamContext(t)
		ms := NewMemories(m, m.Root(), structText)
		_, err := ms.Group(contextOf(t, m, "bob"), "group:team")
		assert.ErrorIs(t, err, models.ErrDenied)
		assert.Nil(t, ms.CachedGroup("group:team"))
	})
	t.Run("a group a member has opened stays closed to others", func(t *testing.T) {
		m, alice := teamContext(t)
		ms := NewMemories(m, m.Root(), structText)
		opened, err := ms.Group(alice, "group:team")
		require.NoError(t, err)
		again, err := ms.Group(alice, "group:team")
		require.NoError(t, err)
		assert.Same(t, opened, again)
		_, err = ms.Group(contextOf(t, m, "bob"), "group:team")
		assert.ErrorIs(t, err, models.ErrDenied)
	})
}
