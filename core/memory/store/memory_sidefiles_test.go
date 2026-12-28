package store

import (
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"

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
