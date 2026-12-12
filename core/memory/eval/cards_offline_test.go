package eval

import (
	"context"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/caller"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// cards_offline_test.go (W9): model-free answerability of the question cards on the real repository: the fixture questions of the overview suite are put to
// the cards (ExtractCard over the repository files, caller.CardsFor), and the card text is read the way the model has to read it (the count the card states, the
// first directories it lists, the file name it gives, the directory it names as the place of definition). The numbers are the upper bound of the live suite.

var (
	reCount = regexp.MustCompile(`Directory [^:]+: (\d+) files directly`)
	reOut   = regexp.MustCompile(`\(imports and dependencies\): ([^\n]*)\.`)
	reDef   = regexp.MustCompile(`The file that defines [^:]+: (.+?) \(most likely; directory (.+?)\)\.`)
	reFile  = regexp.MustCompile(`has the file name (.+?)\.(?:\n|$)`)
)

func buildCards(files []repoFile) *store.CardView {
	ix := store.NewCardIndex()
	for _, f := range files {
		ix.Add(store.ExtractCard(f.rel, 1, f.text, int64(len(f.text)/4), 0))
	}
	return store.NewCardView(ix, nil)
}

func TestCardsAnswerOverviewQuestions(t *testing.T) {
	root := repoRoot(t)
	r, err := loadRepo(root, RepoDirs)
	require.NoError(t, err)
	files := repoFiles(r)
	cv := buildCards(files)
	qs := OverviewQuestions(r, 30, 1)
	score := map[string][2]float64{}
	for _, q := range qs {
		card := caller.CardsFor([]*store.CardView{cv}, q.Text)
		s := 0.0
		switch q.Kind {
		case "size":
			if m := reCount.FindStringSubmatch(card); m != nil {
				n, _ := strconv.Atoi(m[1])
				if q.Score(strconv.Itoa(n)) == 1 {
					s = 1
				}
			}
		case "deps":
			if m := reOut.FindStringSubmatch(card); m != nil {
				items := strings.Split(m[1], ", ")
				for i, it := range items {
					if i >= 3 {
						break
					}
					if k := strings.Index(it, " ("); k > 0 {
						it = it[:k]
					}
					if q.Score(it) == 1 {
						s = 1
						break
					}
				}
			}
		case "define":
			if m := reDef.FindStringSubmatch(card); m != nil {
				d := m[2]
				if d == "" {
					d = filepath.ToSlash(filepath.Dir(m[1]))
				}
				s = q.Score(d)
			}
		case "doc-of-title":
			if m := reFile.FindStringSubmatch(card); m != nil {
				s = q.Score(m[1])
			}
		case "callers":
			// the card names the files that use the callee; the model reads the callers from the excerpts: count the share of questions whose card lists a file that contains a gold caller
			for _, g := range q.Gold {
				for _, f := range files {
					if strings.Contains(card, f.rel) && strings.Contains(f.text, g) {
						s = 1
					}
				}
			}
		}
		v := score[q.Kind]
		v[0] += s
		v[1]++
		score[q.Kind] = v
	}
	for k, v := range score {
		t.Logf("%-14s %.2f (%d)", k, v[0]/v[1], int(v[1]))
	}
}

func TestCardsAnswerToolTasks(t *testing.T) {
	root := repoRoot(t)
	r, err := loadRepo(root, RepoDirs)
	require.NoError(t, err)
	cv := buildCards(repoFilesWithTests(r))
	var tasks []ToolTask
	for _, seed := range []int64{1, 2, 3} {
		tasks = append(tasks, ToolTasks(r, 30, seed)...)
	}
	score := map[string][2]float64{}
	for _, tk := range tasks {
		if !tk.Knowledge {
			continue
		}
		card := caller.CardsFor([]*store.CardView{cv}, "Task: "+tk.Text)
		first := ""
		if m := reDef.FindStringSubmatch(card); m != nil {
			first = m[1] + " " + m[2]
		}
		s := 0.0
		for _, w := range tk.Want {
			for _, a := range w.Arg0 {
				if tk.Kind == "test-file" {
					if strings.Contains(card, a) {
						s = 1
					}
				} else if strings.Contains(first, a) {
					s = 1
				}
			}
		}
		v := score[tk.Kind]
		v[0] += s
		v[1]++
		score[tk.Kind] = v
	}
	for k, v := range score {
		t.Logf("%-20s %.2f (%d)", k, v[0]/v[1], int(v[1]))
	}
}

func TestCardsAnswerTheSecondCorpus(t *testing.T) {
	// The second corpus is what the general suite reads: the other projects next to modelrunner.
	env := NewEnv(nil)
	env.Opts.Root = repoRoot(t)
	fx, err := generalSuite{}.Setup(context.Background(), env)
	if err != nil {
		t.Skipf("no second corpus next to the repository: %v", err)
	}
	files := fx.Data.(*generalData).files
	ix := store.NewCardIndex()
	for _, f := range files {
		ix.Add(store.ExtractCard(f.rel, 1, f.text, int64(len(f.text)/4), 0))
	}
	cv := store.NewCardView(ix, nil)
	qs := TreeQuestions(files, 30, 1)
	score := map[string][2]float64{}
	for _, q := range qs {
		card := caller.CardsFor([]*store.CardView{cv}, q.Text)
		s := 0.0
		switch q.Kind {
		case "size":
			if m := reCount.FindStringSubmatch(card); m != nil {
				s = q.Score(m[1])
			}
		case "deps":
			if m := reOut.FindStringSubmatch(card); m != nil {
				for i, it := range strings.Split(m[1], ", ") {
					if i >= 3 {
						break
					}
					if k := strings.Index(it, " ("); k > 0 {
						it = it[:k]
					}
					if q.Score(it) == 1 {
						s = 1
						break
					}
				}
			}
		case "define":
			if m := reDef.FindStringSubmatch(card); m != nil {
				d := m[2]
				if d == "" {
					d = filepath.ToSlash(filepath.Dir(m[1]))
				}
				s = q.Score(d)
			}
		case "doc-of-title":
			if m := reFile.FindStringSubmatch(card); m != nil {
				s = q.Score(m[1])
			}
		}
		v := score[q.Kind]
		v[0] += s
		v[1]++
		score[q.Kind] = v
	}
	t.Logf("%d files, %d questions", len(files), len(qs))
	for k, v := range score {
		t.Logf("%-14s %.2f (%d)", k, v[0]/v[1], int(v[1]))
	}
}
