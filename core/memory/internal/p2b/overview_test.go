package p2b

import (
	"strings"
	"testing"

	"github.com/siherrmann/gpuer/core/agg"
	"github.com/siherrmann/modelrunner/core/memory/internal/p2b/layer"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// smallCfg is a coded head configuration.
var smallCfg = OverviewCfg{KTerms: 16, KRefs: 16, KDir: 64, BloomP: 0.01}

// overviewOf builds the heads of the sources in the given order.
func overviewOf(cfg OverviewCfg, src ...[2]string) *Heads {
	var ids []string
	texts := map[string]string{}
	for _, s := range src {
		ids = append(ids, s[0])
		texts[s[0]] = s[1]
	}
	return BuildOverview(cfg, ids, texts)
}

func TestExtract(t *testing.T) {
	t.Run("words, path references with their suffixes and the token count", func(t *testing.T) {
		tf, refs, n := Extract("see a/bcd/efg. bcd is ok, (Word_1)")
		assert.Equal(t, map[string]int32{"see": 1, "bcd": 2, "efg": 1, "Word_1": 1}, tf)
		assert.Equal(t, map[string]int32{"bcd/efg": 1, "a/bcd/efg": 1}, refs)
		assert.Equal(t, 5, n)
	})
	t.Run("no text", func(t *testing.T) {
		tf, refs, n := Extract("")
		assert.Empty(t, tf)
		assert.Empty(t, refs)
		assert.Zero(t, n)
	})
}

func Test_splitID(t *testing.T) {
	for _, c := range []struct{ name, id, dir, base, ext string }{
		{"a nested file", "a/b/c.go", "a/b", "c.go", ".go"},
		{"a file at the root", "c.md", "", "c.md", ".md"},
		{"no extension", "a/Makefile", "a", "Makefile", ""},
		{"a dot file has no extension", "a/.env", "a", ".env", ""},
	} {
		t.Run(c.name, func(t *testing.T) {
			dir, base, ext := splitID(c.id)
			assert.Equal(t, []string{c.dir, c.base, c.ext}, []string{dir, base, ext})
		})
	}
}

func Test_topFromCounts(t *testing.T) {
	counts := map[uint64]uint64{1: 5, 2: 9, 3: 5, 4: 1}
	t.Run("the largest counts, ties by key, and the largest dropped count", func(t *testing.T) {
		assert.Equal(t, agg.Heavy{E: []agg.Entry{{Key: 2, Count: 9}, {Key: 1, Count: 5}}, D: 5}, topFromCounts(counts, 2))
	})
	t.Run("nothing is dropped when everything fits", func(t *testing.T) {
		h := topFromCounts(counts, 4)
		assert.Len(t, h.E, 4)
		assert.Zero(t, h.D)
	})
}

func Test_through(t *testing.T) {
	h := agg.Heavy{E: []agg.Entry{{Key: 7, Count: 70000}, {Key: 3, Count: 66000}}, D: 1}
	t.Run("counts saturate at the codec width and stay ordered", func(t *testing.T) {
		got := through(agg.TopK{K: 4, KeyBytes: 4, CountBytes: 2}, h, 2)
		assert.Equal(t, []agg.Entry{{Key: 3, Count: 65535}, {Key: 7, Count: 65535}}, got.E)
		assert.Equal(t, uint64(1), got.D)
	})
	t.Run("the exact configuration bypasses the codec", func(t *testing.T) {
		assert.Equal(t, h, through(agg.TopK{K: codecLimit + 1, KeyBytes: 4, CountBytes: 2}, h, 2))
	})
}

func TestOverviewCfg_NewSrcHead(t *testing.T) {
	t.Run("identity, tokens and the first 400 bytes", func(t *testing.T) {
		s := smallCfg.NewSrcHead("a/b/x.go", strings.Repeat("harbour ", 100), nil, 1)
		assert.Equal(t, []string{"a/b/x.go", "a/b", "x.go", ".go"}, []string{s.ID, s.Dir, s.Name, s.Ext})
		assert.Equal(t, int64(100), s.Tokens)
		assert.Len(t, s.Card, 400)
		assert.Equal(t, []agg.Entry{{Key: uint64(uint32(hashStr("harbour"))), Count: 100}}, s.Terms.E)
	})
	t.Run("idf selection prefers the rare term over the frequent one", func(t *testing.T) {
		key := func(w string) uint64 { return uint64(uint32(hashStr(w))) }
		df := map[uint64]int{key("common"): 1000, key("rare"): 1}
		cfg := OverviewCfg{KTerms: 1, KRefs: 1, KDir: 1, BloomP: 0.01}
		text := "common common common rare rare"
		assert.Equal(t, key("common"), cfg.NewSrcHead("x", text, df, 1000).Terms.E[0].Key)
		cfg.IdfSelect = true
		s := cfg.NewSrcHead("x", text, df, 1000)
		assert.Equal(t, []agg.Entry{{Key: key("rare"), Count: 2}}, s.Terms.E)
		assert.Equal(t, uint64(3), s.Terms.D)
	})
	t.Run("an empty source has an empty head", func(t *testing.T) {
		s := smallCfg.NewSrcHead("x", "", nil, 1)
		assert.Empty(t, s.Terms.E)
		assert.Empty(t, s.Refs.E)
		assert.Empty(t, s.Card)
	})
}

func Test_bucket(t *testing.T) {
	for _, c := range []struct {
		name, file, ext string
		want            int
	}{
		{"go", "a.go", ".go", 0}, {"go test", "a_test.go", ".go", 1}, {"markdown", "a.md", ".md", 2}, {"text", "a.txt", ".txt", 3}, {"other", "a.c", ".c", 4},
	} {
		t.Run(c.name, func(t *testing.T) { assert.Equal(t, c.want, bucket(c.file, c.ext)) })
	}
}

func Test_class(t *testing.T) {
	t.Run("go tests count with go, everything else for itself", func(t *testing.T) {
		assert.Equal(t, []int{0, 0, 2, 3, 4}, []int{class(0), class(1), class(2), class(3), class(4)})
	})
}

func TestBuildOverview(t *testing.T) {
	t.Run("directory heads sum their subtree", func(t *testing.T) {
		h := overviewOf(smallCfg, [2]string{"a/x.go", "alpha beta"}, [2]string{"a/b/y_test.go", "gamma"}, [2]string{"a/b/z.md", "delta delta"})
		require.Contains(t, h.Dirs, "a")
		a := h.Dirs["a"]
		assert.Equal(t, uint64(3), a.NSub)
		assert.Equal(t, int64(5), a.Tokens)
		assert.Equal(t, agg.Counts{1, 0, 0, 0, 0}, a.Direct)
		assert.Equal(t, agg.Counts{1, 1, 1, 0, 0}, a.Sub)
		assert.Equal(t, []string{"a/b"}, a.Children)
		assert.Equal(t, uint64(3), h.Dirs[""].NSub)
		assert.Equal(t, []string{"a"}, h.Dirs[""].Children)
	})
	t.Run("no source", func(t *testing.T) {
		h := overviewOf(smallCfg)
		assert.Empty(t, h.Src)
		assert.Empty(t, h.WhereDefined("alpha", 3))
	})
}

func TestHeads_Bytes(t *testing.T) {
	src := [][2]string{{"a/x.go", "alpha beta"}, {"b/y.go", "gamma"}}
	t.Run("grows with the sources and with the head size", func(t *testing.T) {
		one, two := overviewOf(smallCfg, src[0]).Bytes(), overviewOf(smallCfg, src...).Bytes()
		assert.Positive(t, one)
		assert.Greater(t, two, one)
		big := smallCfg
		big.KTerms = 64
		assert.Greater(t, overviewOf(big, src...).Bytes(), two)
	})
	t.Run("the exact configuration has no coded size", func(t *testing.T) {
		assert.Zero(t, overviewOf(ExactCfg, src...).Bytes())
	})
}

func TestHeads_WhereDefined(t *testing.T) {
	h := overviewOf(smallCfg, [2]string{"a/x.go", "Widget use"}, [2]string{"b/y.go", "Widget Widget Widget"}, [2]string{"c/z.go", "other words"})
	t.Run("the source that uses the term most comes first", func(t *testing.T) {
		c := h.WhereDefined("Widget", 5)
		require.Len(t, c, 2)
		assert.Equal(t, []string{"b/y.go", "a/x.go"}, []string{c[0].Source, c[1].Source})
		assert.Equal(t, "b", c[0].Dir)
	})
	t.Run("at most k candidates", func(t *testing.T) { assert.Len(t, h.WhereDefined("Widget", 1), 1) })
	t.Run("a term below the horizon is still found by the membership filter", func(t *testing.T) {
		cfg := smallCfg
		cfg.KTerms = 1
		h := overviewOf(cfg, [2]string{"a.go", "big big big big small"})
		c := h.WhereDefined("small", 1)
		require.Len(t, c, 1)
		assert.InDelta(t, 0.5, c[0].Score, 1e-5)
	})
}

func TestHeads_OutRefs(t *testing.T) {
	src := [][2]string{
		{"app/tier/a.go", "import mod/app/half\nimport mod/app/half\nimport mod/app/wide\nself app/tier"},
		{"app/tier/b.go", "import mod/app/wide"},
		{"app/tier/n.md", "prose about app/loud app/loud app/loud app/loud"},
		{"app/half/h.go", "half"}, {"app/wide/w.go", "wide"}, {"app/loud/l.go", "loud"},
		{"x/same/s.go", "one"}, {"y/same/s.go", "two"},
	}
	h := overviewOf(smallCfg, src...)
	t.Run("counts the directories named by the dominant kind of source", func(t *testing.T) {
		assert.Equal(t, []layer.DirRef{{Dir: "app/half", Count: 2}, {Dir: "app/wide", Count: 2}}, h.OutRefs("app/tier"))
	})
	t.Run("answers like the prototype", func(t *testing.T) {
		l := layer.New()
		for _, s := range src {
			l.AddSource(s[0], s[1])
		}
		assert.Equal(t, l.OutRefs("app/tier"), h.OutRefs("app/tier"))
	})
	t.Run("an unknown directory names nothing", func(t *testing.T) { assert.Nil(t, h.OutRefs("none")) })
	t.Run("an ambiguous suffix names no directory", func(t *testing.T) {
		h := overviewOf(smallCfg, [2]string{"p/q/a.go", "import m/same"}, [2]string{"x/m/same/s.go", "one"}, [2]string{"y/m/same/s.go", "two"})
		assert.Empty(t, h.OutRefs("p/q"))
	})
	t.Run("a directory does not refer to its own subtree or its parents", func(t *testing.T) {
		h := overviewOf(smallCfg, [2]string{"r/a/b/x.go", "import r/a and r/a/b and r/a/b/c"}, [2]string{"r/a/b/c/y.go", "leaf"}, [2]string{"r/a/z.go", "zed"})
		assert.Empty(t, h.OutRefs("r/a/b"))
	})
}

func TestHeads_GoFiles(t *testing.T) {
	h := overviewOf(smallCfg, [2]string{"a/x.go", "one"}, [2]string{"a/x_test.go", "two"}, [2]string{"a/b/y.go", "three"}, [2]string{"a/n.md", "four"})
	t.Run("direct sources without tests", func(t *testing.T) {
		n, ok := h.GoFiles("a")
		assert.True(t, ok)
		assert.Equal(t, 1, n)
	})
	t.Run("an unknown directory", func(t *testing.T) {
		_, ok := h.GoFiles("none")
		assert.False(t, ok)
	})
}

func TestHeads_TitleSearch(t *testing.T) {
	h := overviewOf(smallCfg, [2]string{"a.md", "# Storage plan"}, [2]string{"b.md", "# Harbour plan"}, [2]string{"c.md", "# Orchard notes"},
		[2]string{"d.md", strings.Repeat("filler ", 60) + "harbour"})
	t.Run("rarer words of the head rank higher", func(t *testing.T) {
		c := h.TitleSearch("The harbour PLAN", 5)
		require.Len(t, c, 2, "words behind the first 400 bytes do not count")
		assert.Equal(t, "b.md", c[0].Source)
		assert.Equal(t, "a.md", c[1].Source)
		assert.Greater(t, c[0].Score, c[1].Score)
	})
	t.Run("at most k candidates", func(t *testing.T) { assert.Len(t, h.TitleSearch("harbour plan", 1), 1) })
	t.Run("nothing in common", func(t *testing.T) { assert.Empty(t, h.TitleSearch("foundry", 5)) })
}

func Test_wordsOf(t *testing.T) {
	t.Run("lower case words of at least three characters in order", func(t *testing.T) {
		assert.Equal(t, []string{"the", "store_2", "end"}, wordsOf("The store_2, an END"))
	})
	t.Run("no word", func(t *testing.T) { assert.Empty(t, wordsOf("a--b")) })
}

func Test_estBelow(t *testing.T) {
	old := EstMode
	defer func() { EstMode = old }()
	s := func(d uint64) *SrcHead { return &SrcHead{Terms: agg.Heavy{D: d}} }
	for _, c := range []struct {
		name string
		mode int
		d    uint64
		want float64
	}{
		{"mode 0 ignores the bound", 0, 8, 0.5},
		{"mode 1 is half of the bound", 1, 8, 4},
		{"mode 1 is at least a half", 1, 0, 0.5},
		{"mode 2 is the bound", 2, 8, 8},
		{"mode 2 is at least a half", 2, 0, 0.5},
	} {
		t.Run(c.name, func(t *testing.T) {
			EstMode = c.mode
			assert.Equal(t, c.want, estBelow(s(c.d)))
		})
	}
}

func Test_topByIdf(t *testing.T) {
	counts := map[uint64]uint64{1: 10, 2: 4, 3: 4, 4: 1}
	df := map[uint64]int{1: 100, 2: 1, 3: 1, 4: 50}
	t.Run("the best tf idf products, listed by count, and the largest dropped count", func(t *testing.T) {
		assert.Equal(t, agg.Heavy{E: []agg.Entry{{Key: 2, Count: 4}, {Key: 3, Count: 4}}, D: 10}, topByIdf(counts, 2, df, 100))
	})
	t.Run("everything fits", func(t *testing.T) {
		h := topByIdf(counts, 9, df, 100)
		assert.Equal(t, []agg.Entry{{Key: 1, Count: 10}, {Key: 2, Count: 4}, {Key: 3, Count: 4}, {Key: 4, Count: 1}}, h.E)
		assert.Zero(t, h.D)
	})
}
