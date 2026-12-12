// Package memorycmd is the memory resource of the command line: the
// evaluation frame of the endless memory. evaluate memory runs one suite on
// fresh memory directories; a failing suite is a result, the verdict says it.
package memorycmd

import (
	"context"

	"github.com/spf13/pflag"

	"github.com/siherrmann/modelrunner"
	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/model"
)

// Evaluation is an evaluation as evaluate memory prints it: the report.
type Evaluation model.MemoryEvaluation

// String is the report of the suite.
func (e *Evaluation) String() string { return e.Report }

// Keys is the verdict: pass, fail, inconclusive, skipped or error.
func (e *Evaluation) Keys() []string { return []string{e.Verdict} }

// Resource is the commands of the memory resource for the run c.
func Resource(c *cli.CLI) []cli.Command {
	return []cli.Command{evaluate()}
}

// evaluate is evaluate memory: one suite of the evaluation frame.
func evaluate() cli.Command {
	m := model.Model{Kind: model.KIND_COMPLETION}
	return cli.Command{
		Verb:  cli.Evaluate,
		Kind:  "memory",
		Key:   "SUITE",
		Short: "Run one suite of the evaluation frame of the memory",
		Long: "Runs SUITE (recall, overview, general, noevidence, paraphrase, tools, learn, scale, spec or fluency) with " +
			"its default parameters on fresh memory directories below the system temp directory, on the model --model; " +
			"without one the suites that need a model are skipped. The real material comes from the repository the " +
			"working directory is in. -o id prints the verdict.",
		Example: cli.Self + " evaluate memory scale\n" + cli.Self + " evaluate memory recall --model gemma.gguf",
		Flags: func(f *pflag.FlagSet) {
			f.StringVarP(&m.Path, "model", "m", "", "the checkpoint the suites run on")
			cli.CompletionFlags(f, &m)
		},
		Run: func(ctx context.Context, c *cli.CLI, suite string) (any, error) {
			api, id, err := load(ctx, c, &m)
			if err != nil {
				return nil, err
			}
			out, err := api.EvaluateMemory(ctx, &model.MemoryEvaluation{Mode: suite, Model: id})
			if err != nil {
				return nil, err
			}
			return (*Evaluation)(out), nil
		},
	}
}

// load is the API with the model m loaded and its id when m has a path, the
// API alone when it has none.
func load(ctx context.Context, c *cli.CLI, m *model.Model) (modelrunner.API, string, error) {
	if m.Path == "" {
		api, err := c.API(ctx)
		return api, "", err
	}
	return c.Load(ctx, m)
}
