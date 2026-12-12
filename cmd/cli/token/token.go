// Package token is the token resource of the command line: count token
// counts the tokens of a text as a language model's chat template formats it.
package token

import (
	"context"
	"strconv"

	"github.com/spf13/pflag"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/model"
)

// Count is a token count as the command prints it.
type Count struct {
	Tokens int `json:"tokens"`
}

// String is the number of tokens.
func (c *Count) String() string { return strconv.Itoa(c.Tokens) }

// Resource is the commands of the token resource for the run c.
func Resource(c *cli.CLI) []cli.Command {
	m := model.Model{Kind: model.KIND_COMPLETION}
	var (
		text  string
		stdin bool
	)
	return []cli.Command{{
		Verb:  cli.Count,
		Kind:  "token",
		Short: "Count the tokens of a text as a language model's prompt",
		Long: "Loads a language model and counts the tokens of --text, or of what --stdin reads, as the model's chat " +
			"template formats it as a prompt: what the text takes of the context window.",
		Example: cli.Self + " count token --model ./gemma-4-E4B-it-Q4_K_M.gguf --text \"What is the capital of France?\"\n" +
			"cat notes.md | " + cli.Self + " count token -m ./gemma.gguf --stdin -o json",
		Flags: func(f *pflag.FlagSet) {
			cli.ModelFlags(f, &m)
			cli.CompletionFlags(f, &m)
			f.StringVar(&text, "text", "", "the text to count")
			f.BoolVar(&stdin, "stdin", false, "count what standard input holds")
		},
		Run: func(ctx context.Context, c *cli.CLI, _ string) (any, error) {
			t, err := c.Text(text, stdin)
			if err != nil {
				return nil, err
			}
			api, id, err := c.Load(ctx, &m)
			if err != nil {
				return nil, err
			}
			n, err := api.CountToken(ctx, id, t)
			if err != nil {
				return nil, err
			}
			return &Count{Tokens: n}, nil
		},
	}}
}
