// Package transcription is the transcription resource of the command line:
// create transcription writes down the speech of an audio file.
package transcription

import (
	"context"
	"fmt"

	"github.com/spf13/cobra"
	"github.com/spf13/pflag"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/model"
)

// Transcription is a transcription as the command prints it: its text, which
// -o table has already streamed when streamed is set.
type Transcription struct {
	model.Transcription
	streamed bool
}

// String is the transcript, or only the line break that ends it when it was
// streamed.
func (t *Transcription) String() string {
	if t.streamed {
		return "\n"
	}
	return t.Text
}

// Resource is the commands of the transcription resource for the run c.
func Resource(c *cli.CLI) []cli.Command {
	m := model.Model{Kind: model.KIND_TRANSCRIPTION}
	var in model.Transcription
	return []cli.Command{{
		Verb:  cli.Create,
		Kind:  "transcription",
		Short: "Transcribe the speech of an audio file",
		Long: "Loads a speech recognition checkpoint (FastConformer CTC or Nemotron RNNT GGUF) and writes down the speech " +
			"of --audio (WAV or MP3). --language picks the language prompt of a model that takes one (en-US, fr; " +
			"default: the model's own). With -o table the transcript is streamed as it comes.",
		Example: cli.Self + " create transcription --model ./nemotron-asr.gguf --audio meeting.wav\n" +
			cli.Self + " create transcription --model ./nemotron-asr.gguf --audio note.mp3 --language fr -o json",
		Flags: func(f *pflag.FlagSet) {
			cli.ModelFlags(f, &m)
			f.StringVar(&in.Audio, "audio", "", "the audio file to transcribe (WAV or MP3)")
			_ = cobra.MarkFlagRequired(f, "audio") // fails only for a flag not registered
			f.StringVar(&in.Language, "language", "", "the locale of the speech (en-US, fr; default: the model's own)")
		},
		Run: func(ctx context.Context, c *cli.CLI, _ string) (any, error) {
			api, id, err := c.Load(ctx, &m)
			if err != nil {
				return nil, err
			}
			in.Model = id
			var emit func(model.Token)
			if c.Streaming() {
				emit = func(tok model.Token) { fmt.Fprint(c.Out, tok.Text) }
			}
			out, err := api.CreateTranscription(ctx, &in, emit)
			if err != nil {
				return nil, err
			}
			return &Transcription{Transcription: *out, streamed: emit != nil}, nil
		},
	}}
}
