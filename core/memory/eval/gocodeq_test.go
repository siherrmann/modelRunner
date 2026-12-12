package eval

import (
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// CODEQ_BODY is a function body long enough (>= 20 tokens) for a define question.
const CODEQ_BODY = "\tx := 1\n\ty := 2\n\tz := x + y\n\t_ = z\n\tw := z * 2\n\t_ = w\n"

// codeCorpus writes a Go tree with a hub function called by three callers that each call two callees, and two files importing "strings".
func codeCorpus(t *testing.T) *GoCorpus {
	t.Helper()
	dir := t.TempDir()
	var sb strings.Builder
	sb.WriteString("package p\n\nimport \"strings\"\n\n")
	sb.WriteString("func HubFunction() {\n" + CODEQ_BODY + "}\n\n")
	sb.WriteString("func OtherCallee() {\n" + CODEQ_BODY + "}\n\n")
	for i := 0; i < 3; i++ {
		fmt.Fprintf(&sb, "func CallerNumber%d() {\n%s\tHubFunction()\n\tOtherCallee()\n\t_ = strings.ToLower(\"x\")\n}\n\n", i, CODEQ_BODY)
	}
	sb.WriteString("func short() {}\n")
	putFile(t, dir, "p/a.go", sb.String())
	putFile(t, dir, "q/b.go", "package q\n\nimport \"strings\"\n\nvar _ = strings.ToUpper\n")
	c, err := LoadGoRepo(dir, nil, 0)
	require.NoError(t, err)
	return c
}

func TestCodeQuestions(t *testing.T) {
	c := codeCorpus(t)
	t.Run("define, callers, callees and imports questions", func(t *testing.T) {
		qs := CodeQuestions(c, 10, 1)
		kinds := map[string]int{}
		for _, q := range qs {
			kinds[q.Kind]++
			require.NotEmpty(t, q.Targets, q.Text)
			for _, r := range q.Targets {
				assert.Less(t, r.A, r.B, q.Text)
			}
			switch q.Kind {
			case "callers":
				assert.Contains(t, []string{"which functions call HubFunction", "which functions call OtherCallee"}, q.Text)
				assert.Len(t, q.Targets, 3)
			case "callees":
				assert.Len(t, q.Targets, 2)
			case "imports":
				assert.Equal(t, "which files import package strings", q.Text)
				assert.Len(t, q.Targets, 2)
			}
		}
		assert.Equal(t, map[string]int{"define": 5, "callers": 2, "callees": 3, "imports": 1}, kinds)
		again := CodeQuestions(c, 10, 1)
		require.Len(t, again, len(qs))
		for i := range qs {
			assert.Equal(t, qs[i].Text, again[i].Text, "the questions are seeded")
			assert.ElementsMatch(t, qs[i].Targets, again[i].Targets)
		}
	})
	t.Run("capped per kind", func(t *testing.T) {
		kinds := map[string]int{}
		for _, q := range CodeQuestions(c, 1, 1) {
			kinds[q.Kind]++
		}
		assert.Equal(t, map[string]int{"define": 1, "callers": 1, "callees": 1, "imports": 1}, kinds)
	})
}
