// Package voice is the voice resource of the command line: list voice names
// the voices a text-to-speech model speaks with.
package voice

import (
	"context"

	"github.com/spf13/pflag"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/model"
)

// Voices are voices as the command prints them: a row and a key per name.
type Voices []model.Voice

// Columns are the columns of the table.
func (Voices) Columns() []string { return []string{"name"} }

// Rows are the voices in their order.
func (v Voices) Rows() [][]string {
	rows := make([][]string, len(v))
	for i, vo := range v {
		rows[i] = []string{vo.Name}
	}
	return rows
}

// Keys are the names of the voices.
func (v Voices) Keys() []string {
	keys := make([]string, len(v))
	for i, vo := range v {
		keys[i] = vo.Name
	}
	return keys
}

// Resource is the commands of the voice resource for the run c.
func Resource(c *cli.CLI) []cli.Command {
	m := model.Model{Kind: model.KIND_SPEECH}
	return []cli.Command{{
		Verb:    cli.List,
		Kind:    "voice",
		Short:   "List the voices of a text-to-speech model",
		Long:    "Loads a text-to-speech checkpoint folder and lists the voices it speaks with (its voices/ folder).",
		Example: cli.Self + " list voice --model ./pocket-tts",
		Flags: func(f *pflag.FlagSet) {
			cli.ModelFlags(f, &m)
		},
		Run: func(ctx context.Context, c *cli.CLI, _ string) (any, error) {
			api, id, err := c.Load(ctx, &m)
			if err != nil {
				return nil, err
			}
			voices, err := api.ListVoice(ctx, model.VoiceFilter{Model: id})
			if err != nil {
				return nil, err
			}
			return Voices(voices), nil
		},
	}}
}
