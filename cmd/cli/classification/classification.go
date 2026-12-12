// Package classification is the classification resource of the command line:
// create classification scores one text with the classification head of a
// ranking model.
package classification

import (
	"context"
	"fmt"
	"strconv"

	"github.com/spf13/pflag"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/model"
)

// Classification is a classification as the command prints it: a row per
// label of the head with its raw score.
type Classification model.Classification

// Columns are the columns of the table.
func (c *Classification) Columns() []string { return []string{"label", "logit"} }

// Rows are the labels in the order of the head.
func (c *Classification) Rows() [][]string {
	rows := make([][]string, len(c.Logits))
	for i, l := range c.Logits {
		rows[i] = []string{strconv.Itoa(i), strconv.FormatFloat(float64(l), 'f', 4, 32)}
	}
	return rows
}

// Resource is the commands of the classification resource for the run c.
func Resource(c *cli.CLI) []cli.Command {
	m := model.Model{Kind: model.KIND_RANKING}
	var (
		text  string
		stdin bool
	)
	return []cli.Command{{
		Verb:  cli.Create,
		Kind:  "classification",
		Short: "Classify a text with the classification head of a ranking model",
		Long: "Loads a sequence classification checkpoint (a cross-encoder or a guard model) and prints the raw score " +
			"of every label its head was trained with for --text or standard input (--stdin).",
		Example: cli.Self + " create classification --model ./command-guard --text \"rm -rf /\"",
		Flags: func(f *pflag.FlagSet) {
			cli.ModelFlags(f, &m)
			f.StringVarP(&text, "text", "t", "", "the text to classify")
			f.BoolVar(&stdin, "stdin", false, "classify standard input")
		},
		Run: func(ctx context.Context, c *cli.CLI, _ string) (any, error) {
			t, err := c.Text(text, stdin)
			if err != nil {
				return nil, err
			}
			if t == "" {
				return nil, fmt.Errorf("%w: give the text with --text or --stdin", model.ErrInvalid)
			}
			api, id, err := c.Load(ctx, &m)
			if err != nil {
				return nil, err
			}
			out, err := api.CreateClassification(ctx, &model.Classification{Model: id, Text: t})
			if err != nil {
				return nil, err
			}
			return (*Classification)(out), nil
		},
	}}
}
