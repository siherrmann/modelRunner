package caller

import (
	"strings"
	"testing"
	"time"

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
