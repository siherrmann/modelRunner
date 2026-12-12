// Package speech is the speech resource of the command line: create speech
// speaks a text with a text-to-speech model and writes it as a WAV file.
package speech

import (
	"bytes"
	"context"
	"fmt"
	"strconv"

	"github.com/spf13/cobra"
	"github.com/spf13/pflag"

	mediaudio "github.com/siherrmann/modelrunner/core/media/audio"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/model"
)

// Speech is a speech as the command prints it: the file its audio was written
// to and its length; the samples themselves stay in the file.
type Speech struct {
	model.Speech
	Out     string  `json:"out"`
	Seconds float64 `json:"seconds"`
}

// Columns are the columns of the table.
func (s *Speech) Columns() []string { return []string{"out", "seconds", "sample rate", "voice"} }

// Rows are the one row of the speech.
func (s *Speech) Rows() [][]string {
	return [][]string{{s.Out, strconv.FormatFloat(s.Seconds, 'f', 2, 64), strconv.Itoa(s.SampleRate), s.Voice}}
}

// Keys are the file the speech was written to.
func (s *Speech) Keys() []string { return []string{s.Out} }

// Resource is the commands of the speech resource for the run c.
func Resource(c *cli.CLI) []cli.Command {
	m := model.Model{Kind: model.KIND_SPEECH}
	var (
		in    model.Speech
		stdin bool
		out   string
	)
	return []cli.Command{{
		Verb:  cli.Create,
		Kind:  "speech",
		Short: "Speak a text with a text-to-speech model",
		Long: "Loads a text-to-speech checkpoint folder (Pocket TTS: model.safetensors, tokenizer.model, voices/) and " +
			"speaks --text or standard input (--stdin) with --voice (list voice names them) into the WAV file --out.",
		Example: cli.Self + " create speech --model ./pocket-tts --text \"Hello there.\" --out hello.wav\n" +
			"cat note.txt | " + cli.Self + " create speech --model ./pocket-tts --stdin --voice alba --out note.wav -o json",
		Flags: func(f *pflag.FlagSet) {
			cli.ModelFlags(f, &m)
			f.StringVarP(&in.Text, "text", "t", "", "what to say")
			f.BoolVar(&stdin, "stdin", false, "say standard input")
			f.StringVar(&in.Voice, "voice", "", "the voice (default: the model's own)")
			f.StringVar(&out, "out", "", "the WAV file the speech is written to")
			_ = cobra.MarkFlagRequired(f, "out") // fails only for a flag not registered
		},
		Run: func(ctx context.Context, c *cli.CLI, _ string) (any, error) {
			text, err := c.Text(in.Text, stdin)
			if err != nil {
				return nil, err
			}
			if text == "" {
				return nil, fmt.Errorf("%w: give the text with --text or --stdin", model.ErrInvalid)
			}
			api, id, err := c.Load(ctx, &m)
			if err != nil {
				return nil, err
			}
			in.Model, in.Text = id, text
			s, err := api.CreateSpeech(ctx, &in, nil)
			if err != nil {
				return nil, err
			}
			return written(s, out)
		},
	}}
}

// written writes the audio of s to out as a mono WAV file and returns the
// speech as the command prints it, without its samples.
func written(s *model.Speech, out string) (*Speech, error) {
	if len(s.PCM) == 0 || s.SampleRate <= 0 {
		return nil, fmt.Errorf("the model spoke no audio")
	}
	var b bytes.Buffer
	if err := mediaudio.WriteWAV(&b, s.PCM, s.SampleRate, 1); err != nil {
		return nil, fmt.Errorf("encode wav: %w", err)
	}
	if err := cli.WriteFile(out, b.Bytes()); err != nil {
		return nil, err
	}
	res := &Speech{Speech: *s, Out: out, Seconds: float64(len(s.PCM)) / float64(s.SampleRate)}
	res.PCM = nil
	return res, nil
}
