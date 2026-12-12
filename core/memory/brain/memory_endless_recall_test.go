package brain

import (
	"context"
	"fmt"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

type fakeSummarizer struct{ n int }

func (f *fakeSummarizer) Summarize(parts []string) (string, error) {
	f.n++
	return fmt.Sprintf("summary number %d of %d passages", f.n, len(parts)), nil
}

// activeTinyUser opens the text reader on the tiny model and makes alice the active user (one short turn in her stream).
func activeTinyUser(t *testing.T, dir string) (*Endless, func() *Endless) {
	t.Helper()
	e, mr := tinyTextMemory(t, gpuer.PLATFORM_CPU, dir, 0)
	require.NoError(t, e.AppendTurns("alice", [][2]string{{tinyWord(20, 1), tinyWord(20, 2)}}))
	return e, func() *Endless { return openTinyText(t, mr, dir, 0) }
}

// TestEndlessTinyIdleSummaries: idle time writes summaries of the hierarchy's groups as ordinary units, they are persisted next to the
// user's store and come back when the user is activated in a new runtime.
func TestEndlessTinyIdleSummaries(t *testing.T) {
	e, reopen := activeTinyUser(t, t.TempDir())
	// the tiny tokenizer decodes to almost nothing: feed the structure side real text blocks
	for i := 0; i < 150; i++ {
		topic := []string{"harbour", "orchard", "foundry", "library"}[(i/10)%4]
		feedStruct(e.uidx(), models.Ref(1000+i), strings.Repeat(fmt.Sprintf("%s%d common%d ", topic, i%7, i%3), 30)+fmt.Sprintf("\nmarkerword%dzz\n", i))
	}
	fs := &fakeSummarizer{}
	e.SummarizerOverride = fs
	n, err := e.Idle(context.Background(), false, 3, 6)
	require.NoError(t, err)
	require.Greater(t, n, 0, "the hierarchy has groups ready for a summary")
	require.Equal(t, "alice", e.user)
	st, serr := os.Stat(e.upm.File("summaries.jsonl"))
	require.NoError(t, serr)
	require.Greater(t, st.Size(), int64(0))
	require.NoError(t, e.Close())
	e2 := reopen()
	defer e2.Close()
	require.NoError(t, e2.Activate("alice"))
	found := false
	sn := e2.uidx().Snapshot(store.SnapOpts{Settle: true})
	sn.EachUnit(func(u *models.Unit) bool {
		if u.Start < 0 && strings.HasPrefix(u.Text, "summary number") {
			found = true
		}
		return true
	})
	sn.Close()
	require.True(t, found, "stored summaries are units again after a reopen")
}

// TestEndlessTinyIdleWorker: nothing happens for a while -> the background worker writes summaries, one at a time.
func TestEndlessTinyIdleWorker(t *testing.T) {
	e, _ := activeTinyUser(t, t.TempDir())
	defer e.Close()
	for i := 0; i < 150; i++ {
		topic := []string{"harbour", "orchard", "foundry", "library"}[(i/10)%4]
		feedStruct(e.uidx(), models.Ref(2000+i), strings.Repeat(fmt.Sprintf("%s%d common%d ", topic, i%7, i%3), 30)+fmt.Sprintf("\nmarkerword%dzz\n", i))
	}
	e.SummarizerOverride = &fakeSummarizer{}
	u0, _ := e.IdleSummariesPending()
	require.Greater(t, u0, 0)
	stop := e.StartIdleWorker(context.Background(), 50*time.Millisecond)
	deadline := time.Now().Add(20 * time.Second)
	for time.Now().Before(deadline) {
		if u, _ := e.IdleSummariesPending(); u < u0 {
			break
		}
		time.Sleep(100 * time.Millisecond)
	}
	stop()
	u1, _ := e.IdleSummariesPending()
	require.Less(t, u1, u0, "the worker wrote summaries while idle")
	// a turn after the worker stopped still works
	_, err := e.Chat(context.Background(), "alice", tinyWord(20, 3), ChatOptions{MaxTokens: 2})
	require.NoError(t, err)
}

// feedStruct feeds one block text to the structure index of a principal through its Writer.
func feedStruct(pm *store.Memory, r models.Ref, text string) {
	w := pm.AcquireWriter()
	defer w.Close()
	b := w.Begin(0)
	b.Block(r, text)
	b.Commit()
}
