// Package chat is the chat workflow of the command line: a conversation with
// a language model, one turn per line of standard input.
package chat

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"strings"

	"github.com/spf13/pflag"

	"github.com/siherrmann/modelrunner"
	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/cmd/cli/completion"
	"github.com/siherrmann/modelrunner/model"
)

// help is what /help prints.
const help = `/help          this help
/history       the turns so far
/system [TEXT] show or set the system prompt
/image PATH    an image for the next turn (more than one is fine)
/audio PATH    an audio clip for the next turn
/clear         forget the turns so far
/quit, /exit   end the chat (as does the end of the input)
`

// Chat is a finished conversation as the command prints it: its turns,
// which -o table has already streamed.
type Chat struct {
	Messages []model.Message `json:"messages"`
	streamed bool
}

// String is every turn as "role: text", or nothing once they were streamed.
func (c *Chat) String() string {
	if c.streamed {
		return ""
	}
	var b strings.Builder
	for _, m := range c.Messages {
		fmt.Fprintf(&b, "%s: %s\n", m.Role, m.Content)
	}
	return b.String()
}

// session is one conversation: the call every turn starts from and the turns
// so far.
type session struct {
	c   *cli.CLI
	api modelrunner.API
	// in is the completion set of every turn without its item: the model, the
	// system prompt, the user and the sampling.
	in      model.CompletionSet
	history []model.Message
	// images and audio are the media /image and /audio attached to the next turn.
	images []string
	audio  string
}

// command runs line as a chat command when it is one (it starts with "/");
// quit is set when it ends the chat.
func (s *session) command(line string) (handled, quit bool) {
	if !strings.HasPrefix(line, "/") {
		return false, false
	}
	name, arg, _ := strings.Cut(line, " ")
	arg = strings.TrimSpace(arg)
	switch name {
	case "/quit", "/exit":
		return true, true
	case "/clear":
		s.history = nil
		fmt.Fprintln(s.c.Err, "the turns so far are forgotten")
	case "/history":
		for _, m := range s.history {
			fmt.Fprintf(s.c.Err, "%s: %s\n", m.Role, m.Content)
		}
	case "/system":
		if arg != "" {
			s.in.System = arg
		}
		fmt.Fprintf(s.c.Err, "system prompt: %q\n", s.in.System)
	case "/image", "/audio":
		s.attach(name, arg)
	case "/help":
		fmt.Fprint(s.c.Err, help)
	default:
		fmt.Fprintf(s.c.Err, "unknown command %s, /help lists them\n", name)
	}
	return true, false
}

// attach keeps the file at path for the next turn: an image, or its audio clip.
func (s *session) attach(command, path string) {
	if path == "" {
		fmt.Fprintf(s.c.Err, "%s needs the path of a file\n", command)
		return
	}
	if command == "/audio" {
		s.audio = path
	} else {
		s.images = append(s.images, path)
	}
	fmt.Fprintf(s.c.Err, "%s goes with the next turn\n", path)
}

// turn answers prompt with the attached media and keeps all of it in the
// history. A file the model cannot read is reported and the turn forgotten. With a user the memory
// holds the conversation, so the history is not sent along.
func (s *session) turn(ctx context.Context, prompt string) error {
	in := s.in
	item := model.Completion{Prompt: prompt, Images: s.images, Audio: s.audio}
	hasMedia := len(s.images) > 0 || s.audio != ""
	s.images, s.audio = nil, ""
	if in.User == "" {
		item.History = s.history
	}
	in.Items = []model.Completion{item}
	var emit func(model.Token)
	if s.c.Streaming() {
		emit = func(tok model.Token) { fmt.Fprint(s.c.Out, tok.Text) }
	}
	out, err := s.api.CreateCompletion(ctx, &in, emit)
	if hasMedia && errors.Is(err, model.ErrInvalid) {
		fmt.Fprintln(s.c.Err, err)
		return nil
	}
	if err != nil {
		return err
	}
	if emit != nil {
		fmt.Fprintln(s.c.Out)
	}
	answer := strings.TrimSpace(out.Items[0].Text)
	s.history = append(s.history, model.Message{Role: model.ROLE_USER, Content: prompt, Images: item.Images, Audio: item.Audio}, model.Message{Role: model.ROLE_ASSISTANT, Content: answer})
	return nil
}

// Resource is the chat workflow for the run c.
func Resource(c *cli.CLI) []cli.Command {
	m := model.Model{Kind: model.KIND_COMPLETION}
	var (
		in model.CompletionSet
		s  = model.Sampling{Temperature: 0.7, TopP: 0.9}
	)
	return []cli.Command{{
		Verb:  cli.Chat,
		Short: "Chat with a language model, one turn per line",
		Long: "Loads a language model and answers every line of standard input as a turn of one conversation, streamed " +
			"with -o table; the end of the input ends the chat. Lines starting with / are commands (/help lists them); /image and /audio " +
			"attach a file to the next turn. " +
			"--user chats on the endless memory of that user (needs --memory-dir): the memory keeps the conversation " +
			"across runs. With -o json the conversation is printed once at the end.",
		Example: cli.Self + " chat --model ./gemma-4-E4B-it-Q4_K_M.gguf\n" +
			cli.Self + " chat -m ./gemma.gguf --system \"Answer briefly.\" --temperature 0\n" +
			cli.Self + " chat -m ./gemma.gguf --memory-dir ./mem --user alice",
		Flags: func(f *pflag.FlagSet) {
			cli.ModelFlags(f, &m)
			cli.CompletionFlags(f, &m)
			f.StringVarP(&in.System, "system", "s", "", "the system prompt")
			f.IntVarP(&in.MaxTokens, "max-tokens", "n", 256, "most tokens to write per turn")
			f.StringVar(&in.User, "user", "", "the user whose endless memory the chat reads and extends")
			completion.SamplingFlags(f, &s)
			completion.SpeculativeFlags(f, &in)
		},
		Run: func(ctx context.Context, c *cli.CLI, _ string) (any, error) {
			api, id, err := c.Load(ctx, &m)
			if err != nil {
				return nil, err
			}
			in.Model, in.Sampling = id, completion.Sampled(s)
			sess := &session{c: c, api: api, in: in}
			sc := bufio.NewScanner(c.In)
			sc.Buffer(make([]byte, 64<<10), 1<<20)
			for {
				fmt.Fprint(c.Err, "> ")
				if !sc.Scan() {
					break
				}
				line := strings.TrimSpace(sc.Text())
				if line == "" {
					continue
				}
				if handled, quit := sess.command(line); quit {
					break
				} else if handled {
					continue
				}
				if err := sess.turn(ctx, line); err != nil {
					return nil, err
				}
			}
			if err := sc.Err(); err != nil {
				return nil, fmt.Errorf("read the turns: %w", err)
			}
			return &Chat{Messages: sess.history, streamed: c.Streaming()}, nil
		},
	}}
}
