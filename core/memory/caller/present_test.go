package caller

import (
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/core/vec"
	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

func TestBestWindowKeepsTheTailOfTheFact(t *testing.T) {
	toks := make([]int32, 384)
	for i := range toks {
		toks[i] = int32(1000 + i)
	}
	q := map[int32]float64{}
	for i := 200; i < 212; i++ { // the question's words sit in tokens 200..211; the answer (the number) follows them
		q[toks[i]] = 3
	}
	s, best := BestWindow(toks, q, 80)
	require.Greater(t, best, 0.0)
	require.LessOrEqual(t, s, 200, "all question words inside")
	require.GreaterOrEqual(t, s+80, 211+25, "at least 25 tokens after the last matched word")
}

func TestCaller_Excerpt(t *testing.T) {
	v := newTeamView(t, medDocs, map[string]string{"long": wordsUpTo("t", 100), "short": "tiny text"}, false)
	block := func(word string) (models.Result, []int32) {
		g := v.Mem.CachedGroup("group:team")
		hits := g.Scope.LexSearch(v.enc(t, word), 1)
		require.Len(t, hits, 1)
		blk, err := v.Ctx.ReadBlock(hits[0].Ref)
		require.NoError(t, err)
		return models.Result{Ref: hits[0].Ref, Kind: models.Group, Principal: "group:team"}, blk.Tokens
	}
	long, toks := block("tca") // word 52 of the document, behind the title
	require.Len(t, toks, 101)
	v.c.Cfg.RecallWindow = 20
	t.Run("the head of the block and the window around the match", func(t *testing.T) {
		q := v.enc(t, "tca")
		ex := v.c.Excerpt(v.View, &Recall{QTokens: q}, long, toks)
		require.Len(t, ex, 16+20)
		assert.Equal(t, toks[:16], ex[:16])
		assert.Contains(t, ex[16:], q[0])
		assert.NotEqual(t, q[0], ex[len(ex)-1], "what follows the match is inside as well")
	})
	t.Run("a match near the start gives one piece from the start", func(t *testing.T) {
		ex := v.c.Excerpt(v.View, &Recall{QTokens: v.enc(t, "tae")}, long, toks)
		assert.Equal(t, toks[:len(ex)], ex)
		assert.Contains(t, ex, v.enc(t, "tae")[0])
	})
	t.Run("without any overlap the first tokens", func(t *testing.T) {
		assert.Equal(t, toks[:20], v.c.Excerpt(v.View, &Recall{QTokens: v.enc(t, "zorblax")}, long, toks))
	})
	t.Run("a block that fits the window is shown whole", func(t *testing.T) {
		r, small := block("tiny")
		assert.Equal(t, small, v.c.Excerpt(v.View, &Recall{QTokens: v.enc(t, "text")}, r, small))
	})
	t.Run("reference text is shown whole", func(t *testing.T) {
		assert.Equal(t, toks, v.c.Excerpt(v.View, &Recall{}, models.Result{Kind: models.Global}, toks))
	})
	t.Run("a block of the history is read with its two neighbours", func(t *testing.T) {
		v.c.Cfg.RecallWindow = 0
		var refs []models.Ref
		for _, s := range []string{"one", "two", "three", "four"} {
			refs = append(refs, v.say(t, s))
		}
		assert.Equal(t, v.Stream.Log[:3*models.StreamBlockTokens], v.c.Excerpt(v.View, &Recall{}, models.Result{Ref: refs[1], Kind: models.User}, nil))
	})
}

func TestEvidence_Join(t *testing.T) {
	ev := Evidence{Shared: "map\n", Passages: []Passage{{Text: " one "}, {Text: "two"}}, Cards: "facts\n"}
	t.Run("shared text, the excerpts, then the cards", func(t *testing.T) {
		assert.Equal(t, "map\none\n---\ntwo\n---\nfacts\n---\n", ev.Join())
	})
	t.Run("nothing", func(t *testing.T) { assert.Empty(t, Evidence{}.Join()) })
}

func TestEvidence_With(t *testing.T) {
	ev := Evidence{Shared: "map\n", Passages: []Passage{{Text: " one "}, {Text: "two"}}, Cards: "facts\n"}
	t.Run("one excerpt under the shared text and the cards", func(t *testing.T) {
		assert.Equal(t, "map\ntwo\n---\nfacts\n---\n", ev.With(1))
		ev.Cards = ""
		assert.Equal(t, "map\none\n---\n", ev.With(0))
	})
}

func TestEvidence_SharedOnly(t *testing.T) {
	t.Run("no excerpt is shown", func(t *testing.T) {
		assert.Equal(t, "map\nfacts\n---\n", Evidence{Shared: "map\n", Passages: []Passage{{Text: "one"}}, Cards: "facts\n"}.SharedOnly())
		assert.Equal(t, "map\n", Evidence{Shared: "map\n", Passages: []Passage{{Text: "one"}}}.SharedOnly())
	})
}

func TestCaller_EvidenceOf(t *testing.T) {
	v, c, tok := toyView(t, toyDocs)
	rc := &Recall{QTokens: mustEnc(t, tok, "cider barn zorblax"), Cards: "facts\n"}
	hits := v.Mem.Global().Scope.LexSearch(rc.QTokens, 1)
	require.Len(t, hits, 1)
	good := models.Result{Ref: hits[0].Ref, Kind: models.Global}
	gone := models.Result{Ref: good.Ref + 1000, Kind: models.Global}
	t.Run("an unreadable block does not use up a place", func(t *testing.T) {
		rc.Results = []models.Result{gone, good}
		ev, notes := c.EvidenceOf(v, rc, 1, 0)
		require.Len(t, ev.Passages, 1)
		assert.Equal(t, good, ev.Passages[0].Result)
		assert.Equal(t, 1.0, ev.Passages[0].Value, "every word the store knows is in the excerpt")
		require.Len(t, notes, 2)
		assert.Equal(t, models.NoteExcerpt, notes[0].Role)
		assert.Equal(t, models.Note{Text: "facts", Principal: "user:alice", Role: models.NoteCards}, notes[1])
	})
	t.Run("a block that cannot be decoded is left out", func(t *testing.T) {
		rc.Results = []models.Result{good}
		ev, _ := (&Caller{Tok: brokenTok{}, Cfg: c.Cfg}).EvidenceOf(v, rc, 1, 0)
		assert.Empty(t, ev.Passages)
	})
	t.Run("the hot turns are not repeated", func(t *testing.T) {
		w := newTeamView(t, nil, nil, false)
		a, b := w.say(t, "one"), w.say(t, "two")
		rc := &Recall{Results: []models.Result{{Ref: b, Kind: models.User}, {Ref: a, Kind: models.User}}}
		ev, _ := w.c.EvidenceOf(w.View, rc, 2, models.StreamBlockTokens)
		require.Len(t, ev.Passages, 1)
		assert.Equal(t, a, ev.Passages[0].Result.Ref)
	})
	t.Run("a document of a group carries its title", func(t *testing.T) {
		w := newTeamView(t, nil, map[string]string{"minutes": "zorblax budget"}, true)
		rc := w.c.Retrieve(w.View, w.enc(t, "zorblax"))
		ev, notes := w.c.EvidenceOf(w.View, rc, 1, 0)
		require.Len(t, ev.Passages, 1)
		assert.Equal(t, "[minutes] minutes zorblax budget", ev.Passages[0].Text)
		assert.Equal(t, "group:team", notes[0].Principal)
	})
}

func TestCaller_excerptValue(t *testing.T) {
	v := newTeamView(t, nil, map[string]string{"a": "zorblax budget", "b": "zorblax plan"}, false)
	g := v.Mem.CachedGroup("group:team")
	r := models.Result{Ref: g.Scope.LexSearch(v.enc(t, "budget"), 1)[0].Ref, Kind: models.Group}
	t.Run("the rarer word counts more", func(t *testing.T) {
		q := &Recall{QTokens: v.enc(t, "budget plan a")}
		v1, v2 := v.c.excerptValue(v.View, q, r, v.enc(t, "a budget budget")), v.c.excerptValue(v.View, q, r, v.enc(t, "budget"))
		assert.InDelta(t, 2.0/3, v1, 1e-9, "a repeated word counts once")
		assert.InDelta(t, 1.0/3, v2, 1e-9)
	})
	t.Run("a question of unknown words has no value", func(t *testing.T) {
		assert.Zero(t, v.c.excerptValue(v.View, &Recall{QTokens: v.enc(t, "nowhere")}, r, v.enc(t, "nowhere")))
	})
}

// fixedSummary is a store.Summarizer that always answers the same.
type fixedSummary string

func (s fixedSummary) Summarize([]string) (string, error) { return string(s), nil }

func TestCaller_Extras(t *testing.T) {
	v := newTeamView(t, map[string]string{"ports/a.md": "harbour crane", "ports/b.md": "quay tide", "farm/c.md": "orchard cider"}, nil, true)
	pm := store.NewRAMMemory(store.NewStructure(vec.NewHashEmbedder(64), store.DefaultStructConfig()))
	pm.Dir = t.TempDir()
	w := pm.AcquireWriter()
	b := w.Begin(0)
	topics := []string{"glacier", "foundry", "library", "market"}
	for i := 0; i < 120; i++ {
		var words []string
		for j := 0; j < 40; j++ {
			words = append(words, fmt.Sprintf("%s%d", topics[(i/6)%len(topics)], (i*7+j*j)%30))
		}
		b.Block(models.Ref(1000+i), strings.Join(words, " "))
	}
	_, err := b.Commit()
	require.NoError(t, err)
	w.Close()
	v.UserMem = pm
	recs, err := pm.RunSummaries(fixedSummary("the glacier melts"), 100, nil)
	require.NoError(t, err)
	require.NotEmpty(t, recs)
	t.Run("off", func(t *testing.T) { assert.Empty(t, v.c.Extras(v.View, "glacier1 glacier2")) })
	t.Run("the summaries the question activates", func(t *testing.T) {
		v.c.Cfg.RecallSummaries = 1
		assert.Equal(t, "Summary: the glacier melts\n", v.c.Extras(v.View, "glacier1 glacier2 glacier3"))
	})
	t.Run("the maps of the history and of the reference documents", func(t *testing.T) {
		v.c.Cfg.RecallSummaries, v.c.Cfg.Orientation = 0, 60
		ex := v.c.Extras(v.View, "anything")
		user, global, ok := strings.Cut(ex, "Map of the reference documents:\n")
		require.True(t, ok)
		assert.True(t, strings.HasPrefix(user, "Map of your earlier conversation:\n- "))
		assert.Contains(t, global, "ports")
		assert.NotContains(t, user, "ports")
	})
	t.Run("shared text comes first and belongs to the user", func(t *testing.T) {
		ev, notes := v.c.EvidenceOf(v.View, &Recall{QText: "anything"}, 1, 0)
		assert.NotEmpty(t, ev.Shared)
		require.Len(t, notes, 1)
		assert.Equal(t, models.NoteShared, notes[0].Role)
		assert.Equal(t, "user:alice", notes[0].Principal)
	})
}
