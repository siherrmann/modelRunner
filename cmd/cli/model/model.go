// Package modelcmd is the model resource of the command line: get model
// loads a checkpoint and shows what modelrunner made of it.
package modelcmd

import (
	"context"

	"github.com/spf13/pflag"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/model"
)

// Model is a loaded model as the command prints it: a row with its status.
type Model struct {
	model.Model
}

// Columns are the columns of the table.
func (m *Model) Columns() []string {
	return []string{"id", "kind", "path", "architecture", "status"}
}

// Rows is the one row of the model.
func (m *Model) Rows() [][]string {
	return [][]string{{m.ID, m.Kind, m.Path, m.Architecture, status(m.Model)}}
}

// Keys is the id of the model.
func (m *Model) Keys() []string { return []string{m.ID} }

// status is the state of m in one word, or its error.
func status(m model.Model) string {
	switch {
	case m.Err != "":
		return "error: " + m.Err
	case m.Loading:
		return "loading"
	case m.Active:
		return "active"
	}
	return "loaded"
}

// Resource is the commands of the model resource for the run c.
func Resource(c *cli.CLI) []cli.Command {
	m := model.Model{}
	return []cli.Command{{
		Verb:  cli.Get,
		Kind:  "model",
		Key:   "PATH",
		Short: "Load a checkpoint and show the model it is",
		Long: "Loads the checkpoint at PATH as a model of --kind (completion when not given) and shows it: its id, " +
			"what it creates, the architecture modelrunner detected and its status. The model is unloaded when the " +
			"command ends; use it to check that a checkpoint loads.",
		Example: cli.Self + " get model ./gemma-4-E4B-it-Q4_K_M.gguf\n" +
			cli.Self + " get model ./all-MiniLM-L6-v2 --kind embedding -o json",
		Flags: func(f *pflag.FlagSet) {
			f.StringVar(&m.Kind, "kind", model.KIND_COMPLETION, "what the model creates: completion, image, transcription, speech, embedding, ranking, extraction, segmentation, prediction, adapter")
			f.StringVar(&m.Adapter, "adapter", "", "a low-rank adapter file the model runs with")
			f.Float32Var(&m.AdapterScale, "adapter-scale", 0, "the strength of --adapter (0: 1)")
			cli.CompletionFlags(f, &m)
		},
		Run: func(ctx context.Context, c *cli.CLI, path string) (any, error) {
			m.Path = path
			api, id, err := c.Load(ctx, &m)
			if err != nil {
				return nil, err
			}
			out, err := api.GetModel(ctx, id)
			if err != nil {
				return nil, err
			}
			return &Model{Model: *out}, nil
		},
	}}
}
