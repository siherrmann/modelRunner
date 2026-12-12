package brain

import (
	"context"
	"github.com/siherrmann/modelrunner/core/modalities/llm/llmtest"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core/memory/caller"
	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/worker"
)

// The golden log of the Brain on a tiny model: explicit verdicts, implicit verdicts from the next message, the presented excerpts, the
// privacy rule for groups and the live groundedness bookkeeping. Fabricated words (the tests need known content).

func TestEndlessGoldenLogImplicitAndPrivacy(t *testing.T) {
	for _, plat := range llmtest.SupportedPlatforms(t) {
		t.Run(plat.String(), func(t *testing.T) { goldenRun(t, plat) })
	}
}

func goldenRun(t *testing.T, plat gpuer.Platform) {
	e, _ := tinyTextMemory(t, plat, t.TempDir(), 0)
	defer e.Close()
	ctx := context.Background()
	m := e.Manager()
	root := models.Principal{Roles: []string{models.RoleAdmin}}
	require.NoError(t, m.CreatePrincipal(root, "crew", "alice"))
	_, err := e.IngestPrincipal(ctx, "alice", "crew", []models.Document{{ID: "d", Version: 1, Text: strings.Repeat(tinyWord(40, 51), 10), Meta: map[string]string{"title": "crewdoc"}}})
	require.NoError(t, err)
	// personal content too, so the excerpt filter has something to keep out of the group's log
	require.NoError(t, e.AppendTurns("alice", [][2]string{{tinyWord(30, 52), tinyWord(30, 53)}, {tinyWord(30, 54), tinyWord(30, 55)}}))
	require.NoError(t, e.ActivateAs("alice", []string{"crew"}))
	q1 := tinyWord(40, 51) // finds the group's document
	_, err = e.Chat(ctx, "alice", q1, ChatOptions{MaxTokens: 3, ShareTo: []string{"crew"}})
	require.NoError(t, err)
	// next message is not a correction: implicit-good for q1
	q2 := tinyWord(30, 56)
	_, err = e.Chat(ctx, "alice", q2, ChatOptions{MaxTokens: 3})
	require.NoError(t, err)
	// a correction: implicit-bad for q2
	_, err = e.Chat(ctx, "alice", "No, that is wrong", ChatOptions{MaxTokens: 3})
	require.NoError(t, err)
	require.NoError(t, e.MarkLast(worker.VerdictBad)) // explicit verdict on the correction turn itself

	pdir, _ := e.MonitorDir("user:alice")
	pl, _ := worker.OpenGoldenLog(pdir)
	es, _ := pl.All()
	require.Len(t, es, 3)
	require.Equal(t, worker.VerdictImplicitGood, es[0].Verdict)
	require.Equal(t, q1, es[0].Q)
	require.NotEmpty(t, es[0].Excerpts, "the excerpts that were presented are part of the entry")
	require.Equal(t, worker.VerdictImplicitBad, es[1].Verdict)
	require.Equal(t, worker.VerdictBad, es[2].Verdict)
	require.Equal(t, m.MemberID("alice"), es[0].Member)
	require.Greater(t, es[0].Epoch, uint64(0))

	// the group's log only has the exchange that was shared into it (q1), and only excerpts the group's readers may read
	gdir, _ := e.MonitorDir("group:crew")
	gl, _ := worker.OpenGoldenLog(gdir)
	ges, _ := gl.All()
	require.Len(t, ges, 1)
	require.Equal(t, q1, ges[0].Q)
	personal, _ := e.plainEnc(tinyWord(30, 52))
	ptxt, _ := e.MR.Tokenizer.Decode(personal)
	for _, ex := range ges[0].Excerpts {
		if ptxt != "" {
			require.NotContains(t, ex, ptxt, "personal excerpts never enter a group's golden log")
		}
	}
	// live groundedness records exist for the turns that had notes
	ms, _ := worker.OpenMonitorStore(pdir)
	recs, _ := ms.Records()
	n := 0
	for _, r := range recs {
		if r.Kind == "ground" {
			n++
		}
	}
	require.Greater(t, n, 0)
	// PresentNotes is what a turn puts in front of the question
	p := caller.PresentNotes([]string{"alpha", "beta"}, "why?")
	require.True(t, strings.HasPrefix(p, caller.NoteHead+"alpha\n---\nbeta\n---\n"+caller.NoteTail+"why?"))
	require.Equal(t, "why?", caller.PresentNotes(nil, "why?"))
}
