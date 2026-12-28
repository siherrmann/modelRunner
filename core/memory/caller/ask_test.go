package caller

import (
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/store"
)

func cardsOf(files map[string]string) []*store.CardView {
	ix := store.NewCardIndex()
	for n, txt := range files {
		ix.Add(store.ExtractCard(n, 1, txt, int64(len(txt)/4), 1_700_000_000_000))
	}
	return []*store.CardView{store.NewCardView(ix, nil)}
}

var projFiles = map[string]string{
	"proj/store/open.go":      "package store\n\nimport (\n\t\"github.com/org/proj/models\"\n)\n\n// OpenThing opens the thing.\nfunc OpenThing(x int) int { return models.Count(x) }\n",
	"proj/store/open_test.go": "package store\n\nfunc TestOpen() { OpenThing(1); OpenThing(2); OpenThing(3) }\n",
	"proj/store/close.go":     "package store\n\n// CloseThing closes the thing.\nfunc CloseThing() {}\n",
	"proj/models/count.go":    "package models\n\n// Count counts.\nfunc Count(x int) int { return x }\n",
	"proj/docs/design.md":     "> status: draft\n\n# The design of the thing store\n\nSee proj/models for details.\n",
}

func TestParseAskReadsTheShapeOfAQuestion(t *testing.T) {
	a := parseAsk("How many Go files does the directory proj/store contain (not counting subdirectories)? Answer with the number.")
	require.True(t, a.count)
	require.Equal(t, []string{"proj/store"}, a.paths)
	a = parseAsk("Which stored document has the title \"The design of the thing store\"? Answer with the file name.")
	require.True(t, a.title)
	require.Equal(t, []string{"The design of the thing store"}, a.quoted)
	a = parseAsk("In which directory of the project is the function OpenThing defined? Give the directory path.")
	require.True(t, a.where)
	require.Contains(t, a.idents, "OpenThing")
	a = parseAsk("Where is the test for open.go?")
	require.Equal(t, []string{"open.go"}, a.files)
	a = parseAsk("Name one other package (directory) of this project that the package in directory proj/store imports.")
	require.True(t, a.deps)
}

func TestQuestionCardsStateExactAggregates(t *testing.T) {
	views := cardsOf(projFiles)
	c := CardsFor(views, "How many Go files does the directory proj/store contain (not counting subdirectories)? Answer with the number.")
	require.Contains(t, c, "Directory proj/store: 3 files directly in it")
	require.Contains(t, c, ".go 3")
	require.Contains(t, c, "close.go, open.go, open_test.go")

	c = CardsFor(views, "Name one other package (directory) of this project that the package in directory proj/store imports.")
	require.Contains(t, c, "proj/models (named by 1 files)")

	c = CardsFor(views, "In which directory of the project is the function OpenThing defined? Give the directory path.")
	require.Contains(t, c, "The file that defines OpenThing: proj/store/open.go (most likely; directory proj/store).")

	c = CardsFor(views, "Which stored document has the title \"The design of the thing store\"? Answer with the file name.")
	require.Contains(t, c, "has the file name design.md.")
	require.NotContains(t, c, "proj/docs") // the answer is the file name, not the path

	// a question that names nothing the cards know gets no card
	require.Empty(t, CardsFor(views, "What is the capital of France?"))
	require.Empty(t, CardsFor(views, "How many files are in the directory nowhere/else?"))
	// the file that tests a named file is found by the words of the question
	c = CardsFor(views, "Where is the test for open.go?")
	require.Contains(t, c, "proj/store/open_test.go")
}

func TestStreamCardsAnswerTimeQuestions(t *testing.T) {
	s := &store.Stream{}
	start := time.Date(2022, 1, 1, 0, 0, 0, 0, time.UTC)
	for i := 0; i < 90; i++ {
		d := start.AddDate(0, 0, i)
		hours, extra := "7.0", ""
		if i%9 == 0 {
			hours, extra = "4.0", "My sister Marta came by. "
		}
		s.Turns = append(s.Turns, store.Turn{U: d.Format("January 2, 2006") + "\nI slept " + hours + " hours. " + extra + "I would say 6 out of 10.\n", A: "ok"})
	}
	c := StreamCards(s, "What rating did I give my day on February 3, 2022?")
	require.Contains(t, c, "Your entry of February 3, 2022:")
	require.Contains(t, c, "I would say 6 out of 10.")
	c = StreamCards(s, "On how many days in 2022 did I sleep less than five hours?")
	require.Contains(t, c, `whose "hours" number is below 5: 10.`)
	c = StreamCards(s, "How many times did my sister Marta visit me in 2022?")
	require.Contains(t, c, "that mention Marta: 10.")
	c = StreamCards(s, "What was my average mood in March 2022 on a scale of 1 to 10?")
	require.Contains(t, c, `Numbers followed by "out of 10" in March 2022: found in 31 entries, average 6`)
	require.Empty(t, StreamCards(s, "What is the capital of France?"))
	require.Empty(t, StreamCards(&store.Stream{}, "How many days in 2022?"))
	require.True(t, strings.Contains(StreamCards(s, "Which month of 2022 had my lowest average mood?"), "by month"))
}

func Test_parseAsk(t *testing.T) {
	t.Run("a word of a quoted title is not looked up on its own", func(t *testing.T) {
		a := parseAsk("Which note is called `open.go and more`?")
		assert.Equal(t, []string{"open.go and more"}, a.quoted)
		assert.Empty(t, a.files)
	})
	t.Run("an open quote is no title", func(t *testing.T) {
		assert.Empty(t, parseAsk("What does \"the big thing mean?").quoted)
	})
	t.Run("a word behind function, type and the like is a name", func(t *testing.T) {
		assert.Equal(t, []string{"render"}, parseAsk("Where is the function render defined?").idents)
		assert.Empty(t, parseAsk("Where is the render defined?").idents)
	})
	t.Run("a German question", func(t *testing.T) {
		a := parseAsk("Wie viele Dateien verwendet das Verzeichnis?")
		assert.True(t, a.count)
		assert.True(t, a.deps)
	})
}

func Test_fileLike(t *testing.T) {
	for w, want := range map[string]bool{"open.go": true, "a.b.md": true, "x.": false, "e.verylong": false, "a.b-c": false, "v.é": false} {
		t.Run(w, func(t *testing.T) { assert.Equal(t, want, fileLike(w)) })
	}
}

func TestCaller_QuestionCards(t *testing.T) {
	v := newTeamView(t, map[string]string{"proj/a/one.md": "alpha"}, map[string]string{"notes/b/two.md": "beta", "notes/b/three.md": "gamma"}, false)
	t.Run("an empty question gets no card", func(t *testing.T) { assert.Empty(t, v.c.QuestionCards(v.View, " \n")) })
	t.Run("the global scope and the acting group are asked", func(t *testing.T) {
		assert.Contains(t, v.c.QuestionCards(v.View, "How many files are in the directory proj/a?"), "Directory proj/a: 1 files directly in it")
		assert.Contains(t, v.c.QuestionCards(v.View, "How many files are in the directory notes/b?"), "Directory notes/b: 2 files directly in it")
	})
	t.Run("the cards of a group are not shown to somebody who does not act as it", func(t *testing.T) {
		w := v.View
		w.Acting = nil
		assert.Empty(t, v.c.QuestionCards(w, "How many files are in the directory notes/b?"))
	})
	t.Run("the user's own history is asked", func(t *testing.T) {
		w := v.View
		w.Stream = moodStream()
		assert.Contains(t, v.c.QuestionCards(w, "On how many days in 2022 was it exactly 8?"), ": 103.")
	})
}

func TestCardsFor(t *testing.T) {
	views := cardsOf(projFiles)
	t.Run("a one-element directory needs a question about directories", func(t *testing.T) {
		c := CardsFor(views, "How large is the package proj?")
		assert.Contains(t, c, "Directory proj: 0 files directly in it (not counting subdirectories); 3 subdirectories; 5 files in the whole subtree.")
		assert.Contains(t, c, "Subdirectories of proj (files in subtree): proj/docs (1), proj/models (1), proj/store (3).")
		assert.Empty(t, CardsFor(views, "What is proj good for?"))
	})
	t.Run("the first two directories are shown", func(t *testing.T) {
		c := CardsFor(views, "Compare proj/store with proj/docs and proj/models")
		assert.Equal(t, 2, strings.Count(c, "\nDirectory "))
		assert.NotContains(t, c, "Directory proj/models")
	})
	t.Run("the time of writing is stated when the question asks for it", func(t *testing.T) {
		assert.Contains(t, CardsFor(views, "When was proj/store written?"), "Written 2023-11-14 to 2023-11-14.")
		assert.Contains(t, CardsFor(views, "When was close.go written?"), "written 2023-11-14.")
		assert.NotContains(t, CardsFor(views, "Show close.go"), "2023-11-14")
	})
	t.Run("a question for the imports of a file names what its directory refers to", func(t *testing.T) {
		c := CardsFor(views, "What does open.go import?")
		assert.Contains(t, c, "File proj/store/open.go (file name open.go):")
		assert.Contains(t, c, "The directory proj/store names: proj/models.")
		assert.NotContains(t, c, "It begins")
	})
	t.Run("the family of a named file is shown with it", func(t *testing.T) {
		c := CardsFor(views, "Where is open.go located?")
		assert.Contains(t, c, "File proj/store/open.go (file name open.go):")
		assert.Contains(t, c, "File proj/store/open_test.go (file name open_test.go):")
		assert.Contains(t, c, "Its name is like open.go.")
	})
	t.Run("a file without an extension and a text of unknown size", func(t *testing.T) {
		ix := store.NewCardIndex()
		ix.Add(store.ExtractCard("top/build/Makefile", 1, "", 10, 0))
		c := CardsFor([]*store.CardView{nil, store.NewCardView(ix, nil)}, "How many files are in top/build and when?")
		assert.Contains(t, c, "(by type: (no extension) 1)")
		assert.Contains(t, c, "Direct files together: 10 tokens.")
		assert.NotContains(t, c, "Written")
	})
	t.Run("a single quoted word is looked up as a name", func(t *testing.T) {
		vs := cardsOf(map[string]string{"main.go": "package main\n\n// renderer draws.\nvar renderer = 1\n"})
		assert.Contains(t, CardsFor(vs, "Where is `renderer` defined?"), "The file that defines renderer: main.go (most likely; directory (top level)).")
		assert.Empty(t, CardsFor(vs, "Where is renderer defined?"))
	})
	t.Run("the users of a name are counted without guessing its definition", func(t *testing.T) {
		c := CardsFor(views, "How many files mention OpenThing?")
		assert.Contains(t, c, "The name OpenThing occurs in 2 stored files, most in proj/store/open.go")
		assert.NotContains(t, c, "defines")
	})
	t.Run("the two rarest names of the question are shown", func(t *testing.T) {
		vs := cardsOf(map[string]string{"a.txt": "NameAlpha NameBeta NameGamma", "b.txt": "NameAlpha NameGamma", "c.txt": "NameAlpha"})
		c := CardsFor(vs, "How many files mention NameAlpha and NameBeta and NameGamma?")
		assert.Contains(t, c, "The name NameBeta occurs in 1")
		assert.Contains(t, c, "The name NameGamma occurs in 2")
		assert.NotContains(t, c, "The name NameAlpha")
	})
	t.Run("two documents of one title are both named, an unknown title is not", func(t *testing.T) {
		vs := cardsOf(map[string]string{"x/a.md": "# The old harbour\n", "y/b.md": "# The old harbour\n"})
		assert.Contains(t, CardsFor(vs, `Which document has the title "The old harbour"?`), "has the file name a.md or b.md.")
		assert.Empty(t, CardsFor(vs, `Which document has the title "A new airport"?`))
	})
}

func Test_dirCard(t *testing.T) {
	t.Run("a directory that is gone has no card", func(t *testing.T) {
		assert.Empty(t, dirCard(cardsOf(projFiles)[0], "proj/none", ask{}))
	})
}

func Test_sourceCard(t *testing.T) {
	t.Run("a source that is gone has no card", func(t *testing.T) {
		assert.Empty(t, sourceCard(cardsOf(projFiles)[0], "proj/none.go", ask{}))
	})
}

func Test_dirWord(t *testing.T) {
	t.Run("a very short word is no directory", func(t *testing.T) {
		assert.False(t, dirWord(ask{count: true, text: "directory"}, "go"))
		assert.True(t, dirWord(ask{count: true}, "core"))
	})
}

func Test_nameFit(t *testing.T) {
	cands := []string{"a/gate_test.go", "a/gate_windows_test.go", "a/other.go", "a/gate.md", "a/gate-.go"}
	t.Run("every extra part of the name must be a word of the question", func(t *testing.T) {
		assert.Equal(t, []string{"a/gate_test.go"}, nameFit(cands, "gate.go", "Where is the test of gate.go?"))
		assert.Equal(t, []string{"a/gate_test.go", "a/gate_windows_test.go"}, nameFit(cands, "gate.go", "the Windows test of gate.go"))
		assert.Empty(t, nameFit(cands, "gate.go", "Where is gate.go?"))
	})
}

func Test_relatedFit(t *testing.T) {
	src := cardsOf(map[string]string{"a/io.go": "x", "a/io_test.go": "x", "a/gate.go": "x", "a/gate_test.go": "x"})[0]
	t.Run("the file the question asks for", func(t *testing.T) {
		assert.Equal(t, []string{"a/gate_test.go"}, relatedFit(src, "a/gate.go", parseAsk("the test of gate.go")))
	})
	t.Run("a stem that is too short fits too much", func(t *testing.T) {
		assert.Empty(t, relatedFit(src, "a/io.go", parseAsk("the test of io.go")))
	})
	t.Run("a question for the file itself", func(t *testing.T) {
		assert.Empty(t, relatedFit(src, "a/gate.go", parseAsk("show gate.go")))
	})
}
