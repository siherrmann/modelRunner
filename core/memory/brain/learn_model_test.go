package brain

import (
	"context"
	"os"
	"strings"
	"testing"

	"github.com/siherrmann/modelrunner/core/memory/worker"
	"github.com/siherrmann/modelrunner/core/modalities/llm/llmtest"
	"github.com/siherrmann/modelrunner/model"
	"github.com/stretchr/testify/require"
)

// The model-bound side of a learning cycle on the tiny Flint file: the template information, the training examples of a training set and the process hook.
func TestLearnModelInfoTrainExamplesAndExecTrainer(t *testing.T) {
	path, _ := llmtest.WriteTinyFlintGGUF(t, 5)
	mi, err := OpenModelInfo(path)
	require.NoError(t, err)
	require.NotEmpty(t, mi.FP)
	require.NotEmpty(t, mi.Arch)
	require.Contains(t, mi.Render("hello there"), "hello there")
	dec, err := ModelDecoder(path)
	require.NoError(t, err)
	require.NotNil(t, dec)

	set := &worker.TrainingSet{Examples: []worker.TrainExample{
		{Kind: worker.ExTool, Prompt: "list the go files", Answer: " ls *.go \n"},
		{Kind: worker.ExNextText, Prefix: "NOTES", Answer: "the unit continues here"},
		{Kind: worker.ExCloze, Answer: "bare text"},
	}}
	exs := TrainExamples(set, mi)
	require.Len(t, exs, 3)
	chat := exs[0].Segments
	require.Len(t, chat, 2)
	require.False(t, chat[0].Train, "the prompt is read, not trained")
	require.Contains(t, chat[0].Text, "list the go files")
	require.True(t, chat[1].Train)
	require.True(t, strings.HasPrefix(chat[1].Text, "ls *.go"), "the answer is trimmed: %q", chat[1].Text)
	require.Equal(t, []model.TrainSegment{{Text: "NOTES\n\n"}, {Text: "the unit continues here", Train: true}}, exs[1].Segments)
	require.Equal(t, []model.TrainSegment{{Text: "bare text", Train: true}}, exs[2].Segments)

	// the cycle hook: a process that succeeds and one that fails
	exe, err := os.Executable()
	require.NoError(t, err)
	require.NoError(t, ExecTrainer{Name: exe, Args: []string{"-test.run=^$", "-test.count=1"}}.Train(context.Background(), "alice"))
	require.Error(t, ExecTrainer{Name: exe, Args: []string{"-no-such-flag-{user}"}}.Train(context.Background(), "alice"))
}
