package p2b

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	ev "github.com/siherrmann/modelrunner/core/memory/eval"
	"github.com/siherrmann/modelrunner/core/memory/internal/p2b/layer"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const (
	storeGo = "core/memory/store/store.go"
	brainGo = "core/memory/brain/brain.go"
)

// answerRepo is a small repository of the module with two packages and two documents.
func answerRepo(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	writeTree(t, dir, map[string]string{
		"go.mod":                          "module " + ev.Module + "\n",
		storeGo:                           "package store\n\n// OpenMemoryStore opens. OpenMemoryStore never writes.\nfunc OpenMemoryStore() {}\n",
		"core/memory/store/page.go":       "package store\n\nfunc readPage() {}\n",
		"core/memory/store/store_test.go": "package store\n",
		brainGo:                           "package brain\n\nimport \"" + ev.Module + "/core/memory/store\"\n\nfunc RunBrainLoop() {\n\tstore.OpenMemoryStore()\n}\n",
		"GUIDE.md":                        "# Harbour guide\n\n" + strings.Repeat("ships arrive early ", 30),
		"PLAN.md":                         "# Orchard planting plan\n\n" + strings.Repeat("trees grow slowly ", 30),
	})
	return dir
}

// answerQuestions has one question of every kind about answerRepo.
func answerQuestions() []ev.Q {
	return []ev.Q{
		{Kind: "define", Text: "Which directory defines OpenMemoryStore?", Gold: []string{"core/memory/store"}, Need: []string{storeGo}},
		{Kind: "callers", Text: "Name a function that calls OpenMemoryStore.", Gold: []string{"RunBrainLoop"}, Need: []string{storeGo, brainGo}},
		{Kind: "deps", Text: "Which directory does core/memory/brain import?", Gold: []string{"core/memory/store"}, Need: []string{brainGo}},
		{Kind: "size", Text: "How many files are in core/memory/store?", Gold: []string{"2"}, Mode: "num", Need: []string{storeGo, "core/memory/store/page.go"}},
		{Kind: "doc-of-title", Text: `Which file has the title "Orchard planting plan"?`, Gold: []string{"PLAN.md"}, Need: []string{"PLAN.md"}},
	}
}

// fakeOverview answers every query with fixed values.
type fakeOverview struct {
	where, mentions, titles []layer.Cand
	refs                    []layer.DirRef
	files                   int
	known                   bool
}

func (f fakeOverview) WhereDefined(_ string, k int) []layer.Cand {
	return f.where[:min(k, len(f.where))]
}
func (f fakeOverview) Mentions(string) []layer.Cand         { return f.mentions }
func (f fakeOverview) OutRefs(string) []layer.DirRef        { return f.refs }
func (f fakeOverview) GoFiles(string) (int, bool)           { return f.files, f.known }
func (f fakeOverview) TitleSearch(string, int) []layer.Cand { return f.titles }

func Test_protoOverview_GoFiles(t *testing.T) {
	l := layer.New()
	l.AddSource("a/x.go", "one")
	l.AddSource("a/x_test.go", "two")
	l.AddSource("a/n.md", "three")
	t.Run("direct sources without tests", func(t *testing.T) {
		n, ok := protoOverview{l}.GoFiles("a")
		assert.True(t, ok)
		assert.Equal(t, 1, n)
	})
	t.Run("an unknown directory", func(t *testing.T) {
		_, ok := protoOverview{l}.GoFiles("b")
		assert.False(t, ok)
	})
}

func TestLoadSources(t *testing.T) {
	t.Run("documents and non-test go files of the repository around a directory, sorted", func(t *testing.T) {
		root := answerRepo(t)
		got, err := LoadSources(filepath.Join(root, "core", "memory"))
		require.NoError(t, err)
		var rels []string
		for _, f := range got {
			rels = append(rels, f.rel)
		}
		assert.Equal(t, []string{"GUIDE.md", "PLAN.md", brainGo, "core/memory/store/page.go", storeGo}, rels)
		assert.Contains(t, got[2].text, "RunBrainLoop")
	})
	t.Run("a directory outside of the repository is an error", func(t *testing.T) {
		_, err := LoadSources(t.TempDir())
		assert.ErrorIs(t, err, os.ErrNotExist)
	})
	t.Run("a repository without material is an error", func(t *testing.T) {
		dir := t.TempDir()
		writeTree(t, dir, map[string]string{"go.mod": "module " + ev.Module + "\n"})
		_, err := LoadSources(dir)
		assert.ErrorContains(t, err, "no material")
	})
}

func Test_answerable(t *testing.T) {
	have := map[string]bool{"a": true, "b": true}
	for _, c := range []struct {
		name string
		q    ev.Q
		want bool
	}{
		{"nothing is needed", ev.Q{Kind: "define"}, true},
		{"every needed file is there", ev.Q{Kind: "define", Need: []string{"a", "b"}}, true},
		{"a needed file is missing", ev.Q{Kind: "define", Need: []string{"a", "x"}}, false},
		{"callers need the definition and one caller", ev.Q{Kind: "callers", Need: []string{"a", "x", "b"}}, true},
		{"callers without the definition", ev.Q{Kind: "callers", Need: []string{"x", "a"}}, false},
		{"callers without any caller", ev.Q{Kind: "callers", Need: []string{"a", "x"}}, false},
		{"deps need one file", ev.Q{Kind: "deps", Need: []string{"x", "b"}}, true},
		{"deps without a file", ev.Q{Kind: "deps", Need: []string{"x"}}, false},
	} {
		t.Run(c.name, func(t *testing.T) { assert.Equal(t, c.want, answerable(c.q, have)) })
	}
}

func Test_termOf(t *testing.T) {
	t.Run("the first capitalised identifier without punctuation", func(t *testing.T) {
		assert.Equal(t, "OpenStore", termOf(ev.Q{Text: "Which Answer in Some/Path names OpenStore?"}))
	})
	t.Run("no identifier", func(t *testing.T) { assert.Empty(t, termOf(ev.Q{Text: "Which file is lower?"})) })
}

func Test_dirOfQ(t *testing.T) {
	for _, c := range []struct{ name, text, want string }{
		{"a path", "What does core/memory use?", "core/memory"},
		{"a known top directory", "How big is miner?", "miner"},
		{"no directory", "What is this?", ""},
	} {
		t.Run(c.name, func(t *testing.T) { assert.Equal(t, c.want, dirOfQ(ev.Q{Text: c.text})) })
	}
}

func Test_evalQ(t *testing.T) {
	cands := func(dirs ...string) (cs []layer.Cand) {
		for _, d := range dirs {
			cs = append(cs, layer.Cand{Dir: d, Source: d + "/f.go"})
		}
		return
	}
	def := ev.Q{Kind: "define", Text: "Find OpenStore", Gold: []string{"good"}}
	call := ev.Q{Kind: "callers", Text: "Who calls OpenStore", Gold: []string{"Caller"}}
	deps := ev.Q{Kind: "deps", Text: "What does a/b import", Gold: []string{"good"}}
	size := ev.Q{Kind: "size", Text: "How big is a/b", Gold: []string{"3"}, Mode: "num"}
	title := ev.Q{Kind: "doc-of-title", Text: `Find "The plan"`, Gold: []string{"PLAN.md"}}
	caller := "func Caller() {\n\tOpenStore()\n}\n"
	for _, c := range []struct {
		name string
		q    ev.Q
		l    fakeOverview
		text map[string]string
		want float64
	}{
		{"define: the best candidate is right", def, fakeOverview{where: cands("good", "bad")}, nil, 1},
		{"define: a later candidate is right", def, fakeOverview{where: cands("bad", "worse", "good")}, nil, 0.5},
		{"define: only the first three count", def, fakeOverview{where: cands("x", "y", "z", "good")}, nil, 0},
		{"define: no candidate", def, fakeOverview{}, nil, 0},
		{"callers: the enclosing function of a mention", call, fakeOverview{mentions: cands("a")}, map[string]string{"a/f.go": caller}, 1},
		{"callers: the defining source is no caller", call, fakeOverview{where: cands("a"), mentions: cands("a")}, map[string]string{"a/f.go": caller}, 0},
		{"callers: only five mentions are read", call, fakeOverview{mentions: cands("1", "2", "3", "4", "5", "a")}, map[string]string{"a/f.go": caller}, 0},
		{"callers: a function more than forty lines away is not read", call, fakeOverview{mentions: cands("a")},
			map[string]string{"a/f.go": "func Caller() {\n" + strings.Repeat("\n", 60) + "OpenStore()"}, 0},
		{"deps: the strongest reference is right", deps, fakeOverview{refs: []layer.DirRef{{Dir: "good"}}}, nil, 1},
		{"deps: a later reference is right", deps, fakeOverview{refs: []layer.DirRef{{Dir: "bad"}, {Dir: "good"}}}, nil, 0.5},
		{"deps: only the first three count", deps, fakeOverview{refs: []layer.DirRef{{Dir: "x"}, {Dir: "y"}, {Dir: "z"}, {Dir: "good"}}}, nil, 0},
		{"size: the right number", size, fakeOverview{files: 3, known: true}, nil, 1},
		{"size: a wrong number", size, fakeOverview{files: 4, known: true}, nil, 0},
		{"size: an unknown directory", size, fakeOverview{files: 3}, nil, 0},
		{"title: the right document", title, fakeOverview{titles: []layer.Cand{{Source: "docs/PLAN.md"}}}, nil, 1},
		{"title: no document", title, fakeOverview{}, nil, 0},
		{"an unknown kind scores nothing", ev.Q{Kind: "why"}, fakeOverview{}, nil, 0},
	} {
		t.Run(c.name, func(t *testing.T) { assert.Equal(t, c.want, evalQ(c.l, c.q, c.text)) })
	}
}

func TestMeasure(t *testing.T) {
	t.Run("the mean per kind over the answerable questions", func(t *testing.T) {
		qs := []ev.Q{{Kind: "size", Gold: []string{"3"}, Mode: "num"}, {Kind: "size", Gold: []string{"4"}, Mode: "num"}, {Kind: "size", Gold: []string{"4"}, Mode: "num", Need: []string{"missing"}},
			{Kind: "deps", Gold: []string{"a"}}}
		s := Measure(fakeOverview{files: 3, known: true}, qs, nil, nil)
		assert.Equal(t, map[string]int{"size": 2, "deps": 1}, s.N)
		assert.Equal(t, map[string]float64{"size": 0.5, "deps": 0}, s.Mean)
	})
}

func Test_cfgName(t *testing.T) {
	t.Run("the exact configuration", func(t *testing.T) { assert.Equal(t, "exact (no codec)", cfgName(ExactCfg)) })
	t.Run("the sizes", func(t *testing.T) {
		assert.Equal(t, "K terms 1 / refs 2 / dir 3", cfgName(OverviewCfg{KTerms: 1, KRefs: 2, KDir: 3}))
		assert.Equal(t, "idf-select K 1 / 2 / 3", cfgName(OverviewCfg{KTerms: 1, KRefs: 2, KDir: 3, IdfSelect: true}))
	})
	t.Run("the swept configurations have distinct names", func(t *testing.T) {
		seen := map[string]bool{}
		for _, c := range SweepCfgs {
			seen[cfgName(c)] = true
		}
		assert.Len(t, seen, len(SweepCfgs))
	})
}

func TestRunAnswer(t *testing.T) {
	t.Run("the prototype and the exact heads answer every question at the full corpus", func(t *testing.T) {
		var b bytes.Buffer
		RunAnswer(&b, answerRepo(t), writeQuestions(t, answerQuestions()), 1)
		out := b.String()
		assert.Contains(t, out, "Answerability of the 5 fixture questions")
		assert.Contains(t, out, "5 files (3 Go, 2 docs)")
		for _, k := range Kinds {
			rows := tableRows(out, "100% (5 files)", k)
			require.Len(t, rows, 1, k)
			assert.Equal(t, []string{"1", "1.00", "1.00"}, rows[0][2:5], k)
			assert.Len(t, rows[0], 5+len(SweepCfgs))
		}
		exact := tableRows(out, "exact (no codec)")
		require.Len(t, exact, 1)
		assert.Equal(t, []string{"n/a", "n/a", "n/a", "1.00", "1.00", "1.00", "1.00", "1.00", "true"}, exact[0][1:])
		assert.Contains(t, out, "Smallest swept configuration with every kind >= the prototype at 100%: "+cfgName(SweepCfgs[0]))
	})
	t.Run("a root outside of the repository is reported", func(t *testing.T) {
		var b bytes.Buffer
		RunAnswer(&b, t.TempDir(), writeQuestions(t, nil), 1)
		assert.True(t, strings.HasPrefix(b.String(), "answer: repository root of"))
	})
	t.Run("an unreadable fixture is reported", func(t *testing.T) {
		var b bytes.Buffer
		RunAnswer(&b, answerRepo(t), filepath.Join(t.TempDir(), "none.json"), 1)
		assert.True(t, strings.HasPrefix(b.String(), "answer: open "))
		assert.NotContains(t, b.String(), "##")
	})
}
