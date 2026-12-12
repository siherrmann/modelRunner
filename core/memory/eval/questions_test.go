package eval

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func Test_normNum(t *testing.T) {
	for _, c := range []struct{ in, want string }{{"1,500", "1500"}, {"42.", "42"}, {"3.5", "3.5"}} {
		t.Run(c.in, func(t *testing.T) {
			assert.Equal(t, c.want, normNum(c.in))
		})
	}
}

func Test_hasWord(t *testing.T) {
	for _, c := range []struct {
		s, g string
		want bool
	}{
		{"it is in Store.", "store", true},
		{"restore it", "store", false},
		{"stores and store", "store", true},
		{"store/x", "store", false},
		{"nothing", "store", false},
	} {
		t.Run(c.s, func(t *testing.T) {
			assert.Equal(t, c.want, hasWord(c.s, c.g))
		})
	}
}

func Test_isNameRune(t *testing.T) {
	t.Run("letters, digits, underscore and slash", func(t *testing.T) {
		for _, b := range []byte("az09_/") {
			assert.True(t, isNameRune(b), string(b))
		}
	})
	t.Run("others", func(t *testing.T) {
		for _, b := range []byte(" .-A`") {
			assert.False(t, isNameRune(b), string(b))
		}
	})
}

func TestQ_Score(t *testing.T) {
	for _, c := range []struct {
		name   string
		q      Q
		answer string
		want   float64
	}{
		{"num: a number of the answer", Q{Mode: "num", Gold: []string{"1500"}}, "about 1,500.", 1},
		{"num: no number", Q{Mode: "num", Gold: []string{"3"}}, "three", 0},
		{"frac: the share named", Q{Mode: "frac", Gold: []string{"a", "b", "c", "d"}}, "a and c", 0.5},
		{"frac: no gold", Q{Mode: "frac"}, "x", 0},
		{"dir: a directory", Q{Mode: "dir", Gold: []string{"x/y", "core/store"}}, "in core/store.", 1},
		{"dir: not named", Q{Mode: "dir", Gold: []string{"core/store"}}, "in core/storage", 0},
		{"any: a word", Q{Gold: []string{"Paris"}}, "It is paris.", 1},
		{"any: not named", Q{Gold: []string{"Paris"}}, "It is London.", 0},
	} {
		t.Run(c.name, func(t *testing.T) {
			assert.Equal(t, c.want, c.q.Score(c.answer))
		})
	}
}

func TestParagraphs(t *testing.T) {
	t.Run("prose only, within the word range", func(t *testing.T) {
		doc := &Doc{Rel: "d.md", Text: "# Heading\nfirst line of the\nfirst paragraph here\n\n```\ncode inside the fence block\n```\n| a | b |\n--- rule\nshort\n\nsecond paragraph with enough words\r\n"}
		ps := Paragraphs([]*Doc{doc}, 3, 6)
		require.Len(t, ps, 1)
		assert.Equal(t, Para{"d.md", 0, "second paragraph with enough words"}, ps[0])
		ps = Paragraphs([]*Doc{doc}, 3, 10)
		require.Len(t, ps, 2)
		assert.Equal(t, "first line of the first paragraph here", ps[0].Text)
		assert.Equal(t, 1, ps[1].Idx)
	})
	t.Run("no documents", func(t *testing.T) {
		assert.Empty(t, Paragraphs(nil, 1, 10))
	})
}

func TestSentences(t *testing.T) {
	t.Run("split at sentence ends before a capital", func(t *testing.T) {
		assert.Equal(t, []string{"One is here.", "Two?", "Yes!", "(Three) ends"}, Sentences("One is here. Two? Yes! (Three) ends"))
	})
	t.Run("no split before lower case", func(t *testing.T) {
		assert.Equal(t, []string{"e.g. this one"}, Sentences("e.g. this one"))
	})
}

func TestFactQuestions(t *testing.T) {
	long := func(word, num string) string {
		return "The memory writes exactly " + num + " " + word + " into every segment of the stream before the journal is compacted again."
	}
	paras := []Para{
		{Doc: "a.md", Text: long("tokens", "4096") + " " + long("blocks", "8192")},
		{Doc: "b.md", Text: "Too short with 77 words."},
		{Doc: "c.md", Text: "A sentence with a `code` span and the number 55 in it to be long enough for the question."},
		{Doc: "d.md", Text: "This sentence has only the number 7 in it and is long enough for a question about it."},
		{Doc: "e.md", Text: "This sentence names 0007 and is long enough to be asked about but has a short number."},
	}
	t.Run("unique masked sentences with a number", func(t *testing.T) {
		qs := FactQuestions(paras, paras, 10, 1)
		require.Len(t, qs, 2)
		for _, q := range qs {
			assert.Equal(t, "num", q.Mode)
			assert.Equal(t, "a.md", q.Meta["doc"])
			assert.Contains(t, q.Text, "___")
			assert.Contains(t, []string{"4096", "8192"}, q.Gold[0])
		}
		assert.Equal(t, "fact-0", qs[0].ID)
	})
	t.Run("a sentence that is not unique is not asked", func(t *testing.T) {
		dup := append([]Para{{Doc: "z.md", Text: long("tokens", "1234")}}, paras...)
		qs := FactQuestions(paras, dup, 10, 1)
		require.Len(t, qs, 1)
		assert.Equal(t, "8192", qs[0].Gold[0])
	})
	t.Run("spread over the documents", func(t *testing.T) {
		var many []Para
		for _, w := range []string{"tokens", "blocks", "pages", "notes", "words"} {
			many = append(many, Para{Doc: "one.md", Text: long(w, "42")})
		}
		assert.Len(t, FactQuestions(many, many, 6, 1), 2, "at most max(2, n/6) per document")
		assert.Len(t, FactQuestions(many, many, 1, 1), 1)
	})
}

func TestOverviewQuestions(t *testing.T) {
	r, err := loadRepo(fakeRepo(t), RepoDirs)
	require.NoError(t, err)
	// a second document with the title of retrieval.md: neither is a doc-of-title question, retrieval.md is asked by its rare term
	r.Docs = append(r.Docs, &Doc{Rel: "x/again.md", Text: "# Retrieval of stored knowledge blocks\n", Sections: []Section{{Head: "Retrieval of stored knowledge blocks"}}})
	t.Run("every kind with truth from the repository", func(t *testing.T) {
		qs := OverviewQuestions(r, 3, 1)
		kinds := map[string]int{}
		for _, q := range qs {
			kinds[q.Kind]++
			assert.NotEmpty(t, q.Gold, q.ID)
			assert.True(t, strings.HasPrefix(q.ID, q.Kind+"-"), q.ID)
		}
		for _, k := range []string{"define", "callers", "deps", "size", "doc-of-title"} {
			assert.Greater(t, kinds[k], 0, k)
		}
		for _, q := range qs {
			switch q.Kind {
			case "size":
				assert.Equal(t, "core/memory/store", strings.Fields(q.Text)[9])
				assert.Equal(t, []string{"3"}, q.Gold)
			case "deps":
				for _, g := range q.Gold {
					assert.True(t, strings.HasPrefix(g, "core/memory/"), g)
				}
			}
		}
		assert.Equal(t, qs, OverviewQuestions(r, 3, 1))
	})
	t.Run("a term-doc question for a term only one document uses three times", func(t *testing.T) {
		var terms []Q
		for _, q := range OverviewQuestions(r, 3, 1) {
			if q.Kind == "term-doc" {
				terms = append(terms, q)
			}
		}
		require.NotEmpty(t, terms)
		assert.Regexp(t, `"(hierarchical|summaries)"`, terms[0].Text, "a term only retrieval.md uses three times")
		assert.Equal(t, []string{"retrieval.md"}, terms[0].Gold)
	})
	t.Run("no questions per kind", func(t *testing.T) {
		assert.Empty(t, OverviewQuestions(r, 0, 1))
	})
}

func Test_ast_exported(t *testing.T) {
	t.Run("upper case", func(t *testing.T) {
		assert.True(t, ast_exported("Name"))
	})
	t.Run("lower case or empty", func(t *testing.T) {
		assert.False(t, ast_exported("name"))
		assert.False(t, ast_exported(""))
	})
}

func Test_words(t *testing.T) {
	t.Run("every lower case word of a minimum length, repeats included", func(t *testing.T) {
		assert.Equal(t, []string{"memory", "blocks", "memory", "blocks"}, words("The Memory keeps blocks; memory-blocks 12345", 6))
	})
}

func Test_hasDir(t *testing.T) {
	for _, c := range []struct {
		name, s string
		want    bool
	}{
		{"alone", "it is core/store.", true},
		{"at the start", "core/store", true},
		{"a file of the directory", "see core/store/x.go, line 3", true},
		{"a file in quotes", "\"core/store/x.go\"", true},
		{"a deeper directory", "core/store/sub", false},
		{"a file of a deeper directory", "core/store/sub/x.go", false},
		{"a longer name", "core/storage", false},
		{"inside another path", "x/core/store", false},
		{"the second mention counts", "x/core/store and core/store", true},
		{"not named", "nothing", false},
	} {
		t.Run(c.name, func(t *testing.T) {
			assert.Equal(t, c.want, hasDir(c.s, "core/store"))
		})
	}
}
