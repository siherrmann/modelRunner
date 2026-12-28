package chat

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/cmd/cli/clitest"
	"github.com/siherrmann/modelrunner/mocks"
	"github.com/siherrmann/modelrunner/model"
)

// lm is the model the chat of these tests loads.
var lm = &model.Model{Kind: model.KIND_COMPLETION, Path: "./lm.gguf"}

// replying is a mock API on which lm loads as "lm" and every turn is answered
// with "re: " and its prompt, emitted in two tokens; the sets it got are
// recorded in calls. A session test that never loads may leave the load out.
func replying(t *testing.T, calls *[]model.CompletionSet) *mocks.MockAPI {
	t.Helper()
	api := clitest.NewAPI(t)
	api.EXPECT().CreateModel(mock.Anything, lm).Return(&model.Model{ID: "lm"}, nil).Maybe()
	api.EXPECT().CreateCompletion(mock.Anything, mock.Anything, mock.Anything).
		RunAndReturn(func(_ context.Context, c *model.CompletionSet, emit func(model.Token)) (*model.CompletionSet, error) {
			*calls = append(*calls, *c)
			if emit != nil {
				emit(model.Token{Text: "re: "})
				emit(model.Token{Text: c.Items[0].Prompt})
			}
			out := *c
			out.Items = []model.Completion{{Prompt: c.Items[0].Prompt, Text: " re: " + c.Items[0].Prompt + " "}}
			return &out, nil
		})
	return api
}

// testSession is a session on api that writes to out and errOut.
func testSession(api *mocks.MockAPI, output string) (*session, *bytes.Buffer, *bytes.Buffer) {
	var out, errOut bytes.Buffer
	c := cli.New(nil, &out, &errOut)
	c.Output = output
	return &session{c: c, api: api, in: model.CompletionSet{Model: "lm"}}, &out, &errOut
}

func TestChat_String(t *testing.T) {
	t.Run("every turn with its role", func(t *testing.T) {
		c := &Chat{Messages: []model.Message{{Role: model.ROLE_USER, Content: "hi"}, {Role: model.ROLE_ASSISTANT, Content: "hello"}}}
		assert.Equal(t, "user: hi\nassistant: hello\n", c.String())
	})
	t.Run("nothing once the turns were streamed", func(t *testing.T) {
		assert.Empty(t, (&Chat{Messages: []model.Message{{Role: model.ROLE_USER, Content: "hi"}}, streamed: true}).String())
	})
}

func Test_session_command(t *testing.T) {
	t.Run("a line without a slash is a turn", func(t *testing.T) {
		s, _, _ := testSession(nil, cli.OUTPUT_TABLE)
		handled, quit := s.command("hello /quit")
		assert.False(t, handled)
		assert.False(t, quit)
	})
	t.Run("/quit and /exit end the chat", func(t *testing.T) {
		s, _, _ := testSession(nil, cli.OUTPUT_TABLE)
		for _, line := range []string{"/quit", "/exit"} {
			handled, quit := s.command(line)
			assert.True(t, handled, line)
			assert.True(t, quit, line)
		}
	})
	t.Run("/clear forgets the turns", func(t *testing.T) {
		s, _, _ := testSession(nil, cli.OUTPUT_TABLE)
		s.history = []model.Message{{Role: model.ROLE_USER, Content: "hi"}}
		handled, quit := s.command("/clear")
		assert.True(t, handled)
		assert.False(t, quit)
		assert.Empty(t, s.history)
	})
	t.Run("/history lists the turns on stderr", func(t *testing.T) {
		s, out, errOut := testSession(nil, cli.OUTPUT_TABLE)
		s.history = []model.Message{{Role: model.ROLE_USER, Content: "hi"}}
		s.command("/history")
		assert.Equal(t, "user: hi\n", errOut.String())
		assert.Empty(t, out.String())
	})
	t.Run("/system sets and shows the system prompt", func(t *testing.T) {
		s, _, errOut := testSession(nil, cli.OUTPUT_TABLE)
		s.command("/system  be brief ")
		assert.Equal(t, "be brief", s.in.System)
		s.command("/system")
		assert.Equal(t, "be brief", s.in.System)
		assert.Contains(t, errOut.String(), `"be brief"`)
	})
	t.Run("/image and /audio attach files to the next turn", func(t *testing.T) {
		s, _, errOut := testSession(nil, cli.OUTPUT_TABLE)
		s.command("/image a.png")
		s.command("/image my cat.png")
		s.command("/audio b.wav")
		assert.Equal(t, []string{"a.png", "my cat.png"}, s.images)
		assert.Equal(t, "b.wav", s.audio)
		assert.Contains(t, errOut.String(), "my cat.png")
	})
	t.Run("/help and unknown commands answer on stderr", func(t *testing.T) {
		s, _, errOut := testSession(nil, cli.OUTPUT_TABLE)
		s.command("/help")
		assert.Contains(t, errOut.String(), "/history")
		s.command("/nope")
		assert.Contains(t, errOut.String(), "unknown command /nope")
	})
}

func TestSession_attach(t *testing.T) {
	t.Run("a command without a path attaches nothing", func(t *testing.T) {
		s, _, errOut := testSession(nil, cli.OUTPUT_TABLE)
		s.attach("/image", "")
		s.attach("/audio", "")
		assert.Empty(t, s.images)
		assert.Empty(t, s.audio)
		assert.Contains(t, errOut.String(), "/audio needs the path")
	})
	t.Run("one clip and any number of images", func(t *testing.T) {
		s, _, _ := testSession(nil, cli.OUTPUT_TABLE)
		s.attach("/audio", "a.wav")
		s.attach("/audio", "b.wav")
		s.attach("/image", "a.png")
		s.attach("/image", "b.png")
		assert.Equal(t, "b.wav", s.audio)
		assert.Equal(t, []string{"a.png", "b.png"}, s.images)
	})
}

func Test_session_turn(t *testing.T) {
	t.Run("streams the answer and sends the turns so far", func(t *testing.T) {
		var calls []model.CompletionSet
		s, out, _ := testSession(replying(t, &calls), cli.OUTPUT_TABLE)
		require.NoError(t, s.turn(context.Background(), "a"))
		require.NoError(t, s.turn(context.Background(), "b"))
		assert.Equal(t, "re: a\nre: b\n", out.String())
		require.Len(t, calls, 2)
		assert.Empty(t, calls[0].Items[0].History)
		assert.Equal(t, []model.Message{{Role: model.ROLE_USER, Content: "a"}, {Role: model.ROLE_ASSISTANT, Content: "re: a"}}, calls[1].Items[0].History)
		assert.Len(t, s.history, 4)
	})
	t.Run("with a user the memory keeps the conversation", func(t *testing.T) {
		var calls []model.CompletionSet
		s, _, _ := testSession(replying(t, &calls), cli.OUTPUT_TABLE)
		s.in.User = "alice"
		require.NoError(t, s.turn(context.Background(), "a"))
		require.NoError(t, s.turn(context.Background(), "b"))
		assert.Empty(t, calls[1].Items[0].History)
		assert.Equal(t, "alice", calls[1].User)
	})
	t.Run("nothing is streamed without -o table", func(t *testing.T) {
		var calls []model.CompletionSet
		s, out, _ := testSession(replying(t, &calls), cli.OUTPUT_JSON)
		require.NoError(t, s.turn(context.Background(), "a"))
		assert.Empty(t, out.String())
	})
	t.Run("attached media go with one turn and stay in the history", func(t *testing.T) {
		var calls []model.CompletionSet
		s, _, _ := testSession(replying(t, &calls), cli.OUTPUT_TABLE)
		s.images, s.audio = []string{"a.png"}, "a.wav"
		require.NoError(t, s.turn(context.Background(), "a"))
		require.NoError(t, s.turn(context.Background(), "b"))
		assert.Equal(t, model.Completion{Prompt: "a", Images: []string{"a.png"}, Audio: "a.wav"}, calls[0].Items[0])
		assert.Empty(t, calls[1].Items[0].Images)
		assert.Empty(t, calls[1].Items[0].Audio)
		assert.Equal(t, model.Message{Role: model.ROLE_USER, Content: "a", Images: []string{"a.png"}, Audio: "a.wav"}, calls[1].Items[0].History[0])
	})
	t.Run("a file the model refuses does not end the chat, another refusal does", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().CreateCompletion(mock.Anything, mock.Anything, mock.Anything).Return(nil, fmt.Errorf("%w: no vision tower", model.ErrInvalid))
		s, _, errOut := testSession(api, cli.OUTPUT_TABLE)
		s.images = []string{"a.png"}
		require.NoError(t, s.turn(context.Background(), "a"))
		assert.Contains(t, errOut.String(), "no vision tower")
		assert.Empty(t, s.history)
		assert.Empty(t, s.images)
		assert.ErrorIs(t, s.turn(context.Background(), "b"), model.ErrInvalid)
	})
	t.Run("an error keeps the history as it was", func(t *testing.T) {
		api := clitest.NewAPI(t)
		boom := errors.New("boom")
		api.EXPECT().CreateCompletion(mock.Anything, mock.Anything, mock.Anything).Return(nil, boom)
		s, _, _ := testSession(api, cli.OUTPUT_TABLE)
		assert.ErrorIs(t, s.turn(context.Background(), "a"), boom)
		assert.Empty(t, s.history)
	})
}

func TestResource(t *testing.T) {
	t.Run("answers every line until the input ends", func(t *testing.T) {
		var calls []model.CompletionSet
		out, errOut, err := clitest.Run(t, replying(t, &calls), Resource, "hello\n\n/help\nhow are you\n", "chat", "--model", "./lm.gguf")
		require.NoError(t, err)
		assert.Equal(t, "re: hello\nre: how are you\n", out)
		assert.Contains(t, errOut, "> ")
		require.Len(t, calls, 2)
		assert.Equal(t, &model.Sampling{Temperature: 0.7, TopP: 0.9}, calls[0].Sampling)
		assert.Equal(t, 256, calls[0].MaxTokens)
	})

	t.Run("the flags reach every turn, -o json prints the conversation once", func(t *testing.T) {
		var calls []model.CompletionSet
		out, _, err := clitest.Run(t, replying(t, &calls), Resource, "hi\n",
			"chat", "-m", "./lm.gguf", "--system", "be brief", "--user", "alice", "-n", "32", "--temperature", "0", "--top-p", "0",
			"--speculative", "jacobi", "-o", "json")
		require.NoError(t, err)
		require.Len(t, calls, 1)
		assert.Equal(t, model.CompletionSet{Model: "lm", System: "be brief", User: "alice", MaxTokens: 32, Speculative: []string{"jacobi"},
			Items: []model.Completion{{Prompt: "hi"}}}, calls[0])
		assert.JSONEq(t, `{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "re: hi"}]}`, out)
	})

	t.Run("/quit ends the chat before the rest of the input", func(t *testing.T) {
		var calls []model.CompletionSet
		_, _, err := clitest.Run(t, replying(t, &calls), Resource, "a\n/quit\nb\n", "chat", "-m", "./lm.gguf")
		require.NoError(t, err)
		assert.Len(t, calls, 1)
	})

	t.Run("-o id is refused: a conversation has no keys", func(t *testing.T) {
		var calls []model.CompletionSet
		_, _, err := clitest.Run(t, replying(t, &calls), Resource, "hi\n", "chat", "-m", "./lm.gguf", "-o", "id")
		assert.ErrorIs(t, err, cli.ErrOutput)
	})

	t.Run("the error of a turn ends the chat", func(t *testing.T) {
		api := clitest.NewAPI(t)
		boom := errors.New("boom")
		api.EXPECT().CreateModel(mock.Anything, mock.Anything).Return(&model.Model{ID: "lm"}, nil)
		api.EXPECT().CreateCompletion(mock.Anything, mock.Anything, mock.Anything).Return(nil, boom)
		_, _, err := clitest.Run(t, api, Resource, "hi\n", "chat", "-m", "./lm.gguf")
		assert.ErrorIs(t, err, boom)
	})

	t.Run("a model that does not load is an error", func(t *testing.T) {
		api := clitest.NewAPI(t)
		boom := errors.New("no checkpoint")
		api.EXPECT().CreateModel(mock.Anything, mock.Anything).Return(nil, boom)
		_, _, err := clitest.Run(t, api, Resource, "hi\n", "chat", "-m", "./lm.gguf")
		assert.ErrorIs(t, err, boom)
	})
}
