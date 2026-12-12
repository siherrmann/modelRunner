// Package segmentation is the segmentation resource of the command line:
// create segmentation splits a text into sentences.
package segmentation

import (
	"context"
	"fmt"
	"strconv"

	"github.com/spf13/pflag"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/model"
)

// Segmentation is a segmentation as the command prints it: a row per
// sentence with its byte offsets into the text.
type Segmentation model.Segmentation

// Columns are the columns of the table.
func (s *Segmentation) Columns() []string { return []string{"sentence", "start", "end", "text"} }

// Rows are the sentences in their order.
func (s *Segmentation) Rows() [][]string {
	rows := make([][]string, len(s.Sentences))
	for i, se := range s.Sentences {
		rows[i] = []string{strconv.Itoa(i), strconv.Itoa(se.Start), strconv.Itoa(se.End), se.Text}
	}
	return rows
}

// Resource is the commands of the segmentation resource for the run c.
func Resource(c *cli.CLI) []cli.Command {
	m := model.Model{Kind: model.KIND_SEGMENTATION}
	var (
		text      string
		stdin     bool
		threshold float32
	)
	return []cli.Command{{
		Verb:  cli.Create,
		Kind:  "segmentation",
		Short: "Split a text into sentences with a segmentation model",
		Long: "Loads a SaT sentence segmentation checkpoint and splits --text or standard input (--stdin) into " +
			"sentences with their byte offsets. --threshold is the boundary probability a sentence ends at.",
		Example: cli.Self + " create segmentation --model ./sat-3l-sm --text \"One sentence. And another one\"\n" +
			"cat notes.txt | " + cli.Self + " create segmentation --model ./sat-3l-sm --stdin -o json",
		Flags: func(f *pflag.FlagSet) {
			cli.ModelFlags(f, &m)
			f.StringVarP(&text, "text", "t", "", "the text to split")
			f.BoolVar(&stdin, "stdin", false, "split standard input")
			f.Float32Var(&threshold, "threshold", 0, "the boundary probability a sentence ends at (0: the default of the model)")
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
			out, err := api.CreateSegmentation(ctx, &model.Segmentation{Model: id, Text: t, Threshold: threshold})
			if err != nil {
				return nil, err
			}
			return (*Segmentation)(out), nil
		},
	}}
}
