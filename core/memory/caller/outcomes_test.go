package caller

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

func TestView_NoteTurn(t *testing.T) {
	t.Run("blocks of the hot context were not shown by the retrieval", func(t *testing.T) {
		v := newTeamView(t, nil, nil, false)
		var rs []models.Result
		for _, s := range []string{"one", "two", "three"} {
			rs = append(rs, models.Result{Ref: v.say(t, s), Kind: models.User, Principal: "user:alice"})
		}
		v.Stream.Turns = []store.Turn{{Off: 0}, {Off: 2 * models.StreamBlockTokens}}
		v.Stream.HotStart = 1
		v.NoteTurn("q", rs, 3, "", 4)
		recs := v.UserMem.OutcomeLog().All()
		require.Len(t, recs, 1)
		assert.Equal(t, []uint64{uint64(rs[0].Ref), uint64(rs[1].Ref)}, recs[0].Refs)
		assert.Empty(t, recs[0].Ground)
		assert.Empty(t, v.Mem.Global().OutcomeLog().All())
	})
	t.Run("the blocks of a group go into the log of the group", func(t *testing.T) {
		v := newTeamView(t, medDocs, map[string]string{"a": "zorblax budget", "b": "zorblax plan"}, false)
		rc := v.c.Retrieve(v.View, v.enc(t, "zorblax budget plan"))
		require.Len(t, refsOf(rc.Results, models.Group), 2)
		v.NoteTurn("q", rc.Results, 5, "", 4)
		recs := v.Mem.CachedGroup("group:team").OutcomeLog().All()
		require.Len(t, recs, 1)
		assert.Len(t, recs[0].Refs, 2)
		assert.Empty(t, v.UserMem.OutcomeLog().All())
	})
}

func TestView_NoteJudge(t *testing.T) {
	t.Run("without an active user there is nobody to record for", func(t *testing.T) {
		assert.ErrorContains(t, View{}.NoteJudge(1, 1, 1), "no active user")
	})
}
