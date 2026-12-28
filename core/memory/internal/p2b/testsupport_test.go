package p2b

import (
	"encoding/json"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/siherrmann/modelrunner/core/memory/models"

	ev "github.com/siherrmann/modelrunner/core/memory/eval"
	"github.com/stretchr/testify/require"
)

// writeTree writes files (slash paths relative to dir) below dir.
func writeTree(t *testing.T, dir string, files map[string]string) {
	t.Helper()
	for rel, text := range files {
		p := filepath.Join(dir, filepath.FromSlash(rel))
		require.NoError(t, os.MkdirAll(filepath.Dir(p), 0o750))
		require.NoError(t, os.WriteFile(p, []byte(text), 0o600))
	}
}

// writeQuestions writes a question fixture and returns its path.
func writeQuestions(t *testing.T, qs []ev.Q) string {
	t.Helper()
	b, err := json.Marshal(qs)
	require.NoError(t, err)
	p := filepath.Join(t.TempDir(), "questions.json")
	require.NoError(t, os.WriteFile(p, b, 0o600))
	return p
}

// coin is a pronounceable made-up word, distinct for every n below 8000 and never a word of the filler text.
func coin(n int) string {
	syl := []string{"ba", "de", "fi", "go", "hu", "ka", "le", "mi", "no", "pu", "ra", "se", "ti", "vo", "wu", "xa", "ye", "zi", "cho", "sta"}
	return "q" + syl[n/400%20] + syl[n/20%20] + syl[n%20]
}

// topicTree is a tree of ten documents: every paragraph has common filler, words of its document and one coined word that occurs in this
// paragraph only. Paragraph p of document d carries coin(d*100+p).
func topicTree(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	rng := rand.New(rand.NewSource(7))
	filler := strings.Fields("the system reads each record and writes the result back into the table before it starts again with another batch")
	files := map[string]string{}
	for d := 0; d < 10; d++ {
		var sb strings.Builder
		for p := 0; p < 24; p++ {
			for s := 0; s < 6; s++ {
				for w := 0; w < 12; w++ {
					if w%4 == 0 {
						sb.WriteString(coin(4000+d*20+rng.Intn(15)) + " ")
					} else {
						sb.WriteString(filler[rng.Intn(len(filler))] + " ")
					}
				}
				sb.WriteString(coin(d*100+p) + ".\n")
			}
			sb.WriteString("\n")
		}
		files[fmt.Sprintf("part%d/sub/doc%d.md", d%3, d)] = sb.String()
	}
	writeTree(t, dir, files)
	return dir
}

// topicFile is the document d of topicTree.
func topicFile(d int) string { return fmt.Sprintf("part%d/sub/doc%d.md", d%3, d) }

// topicContext feeds topicTree and builds the hand weight graph.
func topicContext(t *testing.T) *Context {
	t.Helper()
	c := LoadCorpus(topicTree(t), 1)
	require.Greater(t, c.N(), 60)
	spec := models.DefaultAffinity()
	return NewContext(c, spec, c.KNN(spec.KNN, spec.MinSim))
}

// topicQuestions name coined words of neighbouring paragraphs of one document, so that the lexical retriever finds units of that document.
func topicQuestions() []ev.Q {
	var qs []ev.Q
	for i := 0; i < 12; i++ {
		d := i % 10
		qs = append(qs, ev.Q{ID: fmt.Sprint(i), Kind: "define", Text: fmt.Sprintf("Where are %s, %s and %s?", coin(d*100+i), coin(d*100+i+1), coin(d*100+i+5)),
			Gold: []string{"none"}, Need: []string{topicFile(d)}})
	}
	return qs
}

// tableRows are the cells of the markdown table rows of out whose first cells are the given ones.
func tableRows(out string, first ...string) [][]string {
	var rows [][]string
next:
	for _, l := range strings.Split(out, "\n") {
		if !strings.HasPrefix(l, "| ") {
			continue
		}
		cells := strings.Split(strings.Trim(l, "| "), " | ")
		for i, f := range first {
			if i >= len(cells) || strings.TrimSpace(cells[i]) != f {
				continue next
			}
		}
		rows = append(rows, cells)
	}
	return rows
}
