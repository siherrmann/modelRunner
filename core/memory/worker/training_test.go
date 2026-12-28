package worker

import (
	"context"
	"errors"
	"os"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestTrainExample_Chat(t *testing.T) {
	t.Run("a prompt makes a chat", func(t *testing.T) {
		assert.True(t, TrainExample{Prompt: "q"}.Chat())
		assert.False(t, TrainExample{Prefix: "p"}.Chat())
	})
}

func TestBuildOpts_fill(t *testing.T) {
	t.Run("defaults", func(t *testing.T) {
		var o BuildOpts
		o.fill()
		assert.Equal(t, []int{400, 180, 12, 14, 3}, []int{o.MaxUnits, o.ChunkWords, o.MinWords, o.ClozeWords, o.ClozeEvery})
		assert.Equal(t, "task", o.ToolPrompt("task"))
		ex := make([]string, 2, 3)
		ex[0], ex[1] = "a", "b"
		assert.Equal(t, "a\n\nb\n\nq", o.Present(ex, "q"))
		assert.Empty(t, ex[:3][2], "the excerpts of the caller are not written to")
	})
}

func TestUnitExamples(t *testing.T) {
	t.Run("a piece that is too short is no example and does not use up the budget", func(t *testing.T) {
		us := []PrincipalUnit{{Ref: 1, Train: true, Text: strings.Repeat("w ", 12)}, {Ref: 2, Train: true, Text: "too short"}}
		es := UnitExamples(us, BuildOpts{MaxUnits: 1})
		require.Len(t, es, 1)
		assert.Equal(t, uint64(1), es[0].Unit)
	})
	t.Run("a cloze item splits its chunk without loss", func(t *testing.T) {
		text := strings.TrimSpace(strings.Repeat("a b c d ", 10))
		es := UnitExamples([]PrincipalUnit{{Ref: 3, Train: true, Text: text}}, BuildOpts{})
		require.Len(t, es, 2)
		assert.Equal(t, ExCloze, es[1].Kind)
		assert.Equal(t, text, es[1].Prefix+es[1].Answer)
		assert.Len(t, strings.Fields(es[1].Answer), 14)
	})
}

func TestAnchorExamples(t *testing.T) {
	ctx := context.Background()
	t.Run("only valid calls of the base model become anchors", func(t *testing.T) {
		m := &echoModel{answers: []string{"tool a", "chatter", "", "beyond the tasks"}}
		es, err := AnchorExamples(ctx, m, []string{"1", "2", "3", "4"}, BuildOpts{ToolPrompt: func(s string) string { return "T" + s }}, func(c string) bool { return strings.HasPrefix(c, "tool ") }, 3)
		require.NoError(t, err)
		assert.Len(t, m.prompts, 3)
		assert.Equal(t, []TrainExample{{Kind: ExAnchor, Prompt: "T1", Answer: "tool a"}}, es)
	})
	t.Run("without tasks the model is not asked", func(t *testing.T) {
		m := &echoModel{}
		es, err := AnchorExamples(ctx, m, nil, BuildOpts{}, nil, 3)
		require.NoError(t, err)
		assert.Empty(t, es)
		assert.Zero(t, m.calls)
	})
	t.Run("a failed model is an error", func(t *testing.T) {
		_, err := AnchorExamples(ctx, &echoModel{err: context.Canceled}, []string{"1"}, BuildOpts{}, nil, 3)
		assert.ErrorIs(t, err, context.Canceled)
	})
}

func TestSaveLastTraining(t *testing.T) {
	t.Run("everything but the anchors is kept", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, SaveLastTraining(dir, []TrainExample{{Kind: ExTool, Answer: "a"}, {Kind: ExAnchor, Answer: "b"}}))
		assert.Equal(t, []TrainExample{{Kind: ExTool, Answer: "a"}}, LoadLastTraining(dir))
	})
	t.Run("a file in place of the directory is an error", func(t *testing.T) {
		assert.Error(t, SaveLastTraining(fileAt(t, t.TempDir(), "x"), nil))
	})
}

func TestLoadLastTraining(t *testing.T) {
	t.Run("nothing kept or a damaged file gives nothing to replay", func(t *testing.T) {
		dir := t.TempDir()
		assert.Empty(t, LoadLastTraining(dir))
		require.NoError(t, os.WriteFile(lastTrainPath(dir), []byte("{"), 0o600))
		assert.Empty(t, LoadLastTraining(dir))
	})
}

func TestScopeNeighbors(t *testing.T) {
	e := newTeamEnv(t)
	a := e.write(t, "alice", "team", 100)
	b := e.write(t, "alice", "team", 110) // shares 30 tokens with a
	e.write(t, "alice", "team", 125)      // shares 15 tokens with a
	e.write(t, "alice", "team", 900)      // shares nothing
	sc, err := e.mgr.PrincipalScope("team")
	require.NoError(t, err)
	u := PrincipalUnit{Ref: uint64(a)}
	t.Run("the closest blocks without the unit itself, cut to the word limit", func(t *testing.T) {
		assert.Equal(t, []string{"w110 w111 w112", "w125 w126 w127"}, ScopeNeighbors(sc, decodeWords, 2, 3)(u))
		assert.Equal(t, []string{"w110 w111 w112"}, ScopeNeighbors(sc, decodeWords, 1, 3)(u))
	})
	t.Run("a neighbour that cannot be decoded or is empty is left out", func(t *testing.T) {
		got := ScopeNeighbors(sc, func(toks []int32) (string, error) {
			switch toks[0] {
			case 110:
				return "", errors.New("bad token")
			case 125:
				return " \n", nil
			}
			return decodeWords(toks)
		}, 3, 80)(u)
		assert.Empty(t, got)
	})
	t.Run("a unit that is gone has no neighbours", func(t *testing.T) {
		assert.Empty(t, ScopeNeighbors(sc, decodeWords, 2, 3)(PrincipalUnit{Ref: uint64(b) + 1000}))
	})
}
