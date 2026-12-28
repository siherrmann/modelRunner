package caller

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

var medDocs = map[string]string{
	"monograph": "aspirol inhibits platelets and must be paused before surgery",
	"garden":    "roses need pruning in spring",
	"harbour":   "the crane lifts containers",
}

func TestCaller_Retrieve(t *testing.T) {
	t.Run("blocks of the acting group carry the group and count as lexical hits", func(t *testing.T) {
		v := newTeamView(t, medDocs, map[string]string{"minutes": "the budget of zorblax is approved", "plan": "nothing to see"}, false)
		rc := v.c.Retrieve(v.View, v.enc(t, "budget zorblax"))
		require.Len(t, rc.Results, 1)
		assert.Equal(t, models.Group, rc.Results[0].Kind)
		assert.Equal(t, "group:team", rc.Results[0].Principal)
		assert.True(t, rc.Lex[rc.Results[0].Ref])
		assert.True(t, v.c.Relevant(rc))
	})
	t.Run("a removed member loses the group at the next question", func(t *testing.T) {
		v := newTeamView(t, medDocs, map[string]string{"minutes": "the budget of zorblax is approved"}, true)
		require.NotEmpty(t, refsOf(v.c.Retrieve(v.View, v.enc(t, "zorblax")).Results, models.Group))
		require.NoError(t, v.mgr.DeleteMember(models.Principal{User: "boss"}, "team", "alice"))
		assert.Empty(t, refsOf(v.c.Retrieve(v.View, v.enc(t, "zorblax")).Results, models.Group))
	})
	t.Run("of two scopes that know all words, the one whose best block covers more comes first", func(t *testing.T) {
		v := newTeamView(t, map[string]string{"a": "zorblax", "b": "budget", "e": "approved"}, map[string]string{"c": "zorblax budget approved", "d": "other text"}, false)
		rc := v.c.Retrieve(v.View, v.enc(t, "zorblax budget approved"))
		require.Len(t, rc.Results, 4)
		assert.Equal(t, models.Group, rc.Results[0].Kind)
		assert.Equal(t, models.Global, rc.Results[1].Kind)
	})
	t.Run("no block is listed twice and the list is capped", func(t *testing.T) {
		v := newTeamView(t, medDocs, map[string]string{"minutes": "aspirol crane roses"}, true)
		v.c.Cfg.AdmitK = 3
		rc := v.c.Retrieve(v.View, v.enc(t, "aspirol crane roses"))
		seen := map[models.Ref]bool{}
		for _, r := range rc.Results {
			assert.False(t, seen[r.Ref])
			seen[r.Ref] = true
		}
		assert.Len(t, rc.Results, 3)
	})
	for name, structured := range map[string]bool{"lexical": false, "structure": true} {
		t.Run("the second hop follows a name of the user's history into the global scope ("+name+")", func(t *testing.T) {
			v := newTeamView(t, medDocs, nil, structured)
			fact := v.say(t, "my doctor prescribed aspirol for my knee")
			v.say(t, "we talked about rain")
			q := v.enc(t, "what did my doctor prescribed")
			if !structured {
				assert.Empty(t, refsOf(v.c.Retrieve(v.View, q).Results, models.Global), "the question alone does not reach the monograph")
			}
			v.c.Cfg.Hops = 1
			rc := v.c.Retrieve(v.View, q)
			assert.Contains(t, refsOf(rc.Results, models.User), fact)
			global := refsOf(rc.Results, models.Global)
			require.NotEmpty(t, global)
			assert.Equal(t, v.globalRef(t, "aspirol"), global[0])
		})
	}
	t.Run("a history that names nothing global makes no second hop", func(t *testing.T) {
		v := newTeamView(t, medDocs, nil, false)
		v.say(t, "my doctor smiled")
		v.c.Cfg.Hops = 1
		assert.Empty(t, refsOf(v.c.Retrieve(v.View, v.enc(t, "doctor")).Results, models.Global))
	})
}

func TestCaller_Relevant(t *testing.T) {
	r := func(refs ...models.Ref) (out []models.Result) {
		for _, x := range refs {
			out = append(out, models.Result{Ref: x})
		}
		return
	}
	lex := map[models.Ref]bool{9: true}
	for name, tc := range map[string]struct {
		cfg  Config
		rc   Recall
		want bool
	}{
		"a lexical hit among the candidates the notes can show":       {Config{RecallText: 1}, Recall{Results: r(1, 2, 9), Lex: lex}, true},
		"a lexical hit behind them":                                   {Config{RecallText: 1}, Recall{Results: r(1, 2, 3, 9), Lex: lex}, false},
		"summaries were asked for":                                    {Config{RecallSummaries: 1}, Recall{}, true},
		"a map was asked for":                                         {Config{Orientation: 10}, Recall{}, true},
		"exact facts answer the question":                             {Config{}, Recall{Cards: "x", Unknown: 1}, true},
		"an unknown name, however many summaries there are":           {Config{RecallSummaries: 1}, Recall{Unknown: 0.6}, false},
		"an unknown word next to a specific word of the store":        {Config{RecallSummaries: 1}, Recall{Unknown: 0.6, Anchored: true}, true},
		"exactly half unknown is still about something the store has": {Config{RecallSummaries: 1}, Recall{Unknown: UnknownMax}, true},
	} {
		t.Run(name, func(t *testing.T) { assert.Equal(t, tc.want, (&Caller{Cfg: tc.cfg}).Relevant(&tc.rc)) })
	}
}

func TestCaller_hopWindows(t *testing.T) {
	v := newTeamView(t, medDocs, nil, false)
	plain := v.say(t, "my doctor smiled")
	named := v.say(t, "take aspirol daily")
	rc := &Recall{QTokens: v.enc(t, "doctor")}
	t.Run("without candidates there is no window", func(t *testing.T) { assert.Nil(t, v.c.hopWindows(v.View, rc, nil)) })
	t.Run("the best candidate, then the one that names something global", func(t *testing.T) {
		for range 2 { // the second window of a block spans its stream neighbours: put distance between the two
			v.say(t, "small talk")
		}
		far := v.say(t, "aspirol again")
		wins := v.c.hopWindows(v.View, rc, []models.Ref{plain, far})
		require.Len(t, wins, 2)
		assert.Contains(t, wins[0], v.enc(t, "smiled")[0])
		assert.Contains(t, wins[1], v.enc(t, "aspirol")[0])
	})
	t.Run("candidates without a link add nothing", func(t *testing.T) {
		v := newTeamView(t, medDocs, nil, false)
		a, b := v.say(t, "one"), v.say(t, "two")
		assert.Len(t, v.c.hopWindows(v.View, rc, []models.Ref{a, b}), 1)
	})
	t.Run("only the best eight candidates are read", func(t *testing.T) {
		v := newTeamView(t, medDocs, nil, false)
		var refs []models.Ref
		for i := 0; i < 9; i++ {
			refs = append(refs, v.say(t, "talk"))
		}
		v.say(t, "talk")
		refs = append(refs, v.say(t, "aspirol"))
		assert.Len(t, v.c.hopWindows(v.View, rc, refs), 1)
	})
	assertNamed := named
	t.Run("a link in the best candidate itself needs no second window", func(t *testing.T) {
		assert.Len(t, v.c.hopWindows(v.View, rc, []models.Ref{assertNamed}), 1)
	})
}

func Test_entityTokens(t *testing.T) {
	v := newTeamView(t, map[string]string{"m": "aspirol my", "n": "roses"}, nil, false)
	for i := 0; i < 4; i++ {
		v.say(t, "my day")
	}
	v.say(t, "aspirol helped")
	t.Run("rare in the history and known to the global scope", func(t *testing.T) {
		got, linked := entityTokens(v.View, v.enc(t, "my aspirol helped"))
		assert.True(t, linked)
		assert.Equal(t, v.enc(t, "aspirol"), got, "my is frequent in the history, helped is unknown to the corpus")
	})
	t.Run("nothing links the scopes", func(t *testing.T) {
		win := v.enc(t, "my helped")
		got, linked := entityTokens(v.View, win)
		assert.False(t, linked)
		assert.Equal(t, win, got)
	})
	t.Run("without an active user there is no history", func(t *testing.T) {
		_, linked := entityTokens(View{Mem: v.Mem}, v.enc(t, "aspirol"))
		assert.False(t, linked)
	})
}
