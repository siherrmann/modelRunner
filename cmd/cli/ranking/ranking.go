// Package ranking is the ranking resource of the command line: create ranking
// scores documents against a query with a cross-encoder.
package ranking

import (
	"context"
	"strconv"

	"github.com/spf13/cobra"
	"github.com/spf13/pflag"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/model"
)

// Ranking is a ranking as the command prints it: the documents best first;
// its keys are the indexes of the documents in that order.
type Ranking model.Ranking

// Columns are the columns of the table.
func (r *Ranking) Columns() []string { return []string{"rank", "index", "score", "document"} }

// Rows are the documents, best first.
func (r *Ranking) Rows() [][]string {
	rows := make([][]string, len(r.Results))
	for i, e := range r.Results {
		rows[i] = []string{strconv.Itoa(i + 1), strconv.Itoa(e.Index), strconv.FormatFloat(float64(e.Score), 'f', 4, 32), e.Document}
	}
	return rows
}

// Keys are the indexes of the documents as --document gave them, best first.
func (r *Ranking) Keys() []string {
	keys := make([]string, len(r.Results))
	for i, e := range r.Results {
		keys[i] = strconv.Itoa(e.Index)
	}
	return keys
}

// Resource is the commands of the ranking resource for the run c.
func Resource(c *cli.CLI) []cli.Command {
	m := model.Model{Kind: model.KIND_RANKING}
	var (
		query string
		docs  []string
	)
	return []cli.Command{{
		Verb:  cli.Create,
		Kind:  "ranking",
		Short: "Rank documents against a query with a cross-encoder",
		Long: "Loads a cross-encoder checkpoint (a sequence classification model with one label) and scores every " +
			"--document against --query, best first. -o id prints the indexes of the documents in that order.",
		Example: cli.Self + " create ranking --model ./ms-marco-MiniLM-L6-v2 --query \"capital of France\" " +
			"--document \"Paris is the capital of France.\" --document \"Berlin is the capital of Germany.\"",
		Flags: func(f *pflag.FlagSet) {
			cli.ModelFlags(f, &m)
			f.StringVarP(&query, "query", "q", "", "what the documents are scored against")
			f.StringArrayVarP(&docs, "document", "d", nil, "a document to score (repeatable)")
			_ = cobra.MarkFlagRequired(f, "query")
			_ = cobra.MarkFlagRequired(f, "document")
		},
		Run: func(ctx context.Context, c *cli.CLI, _ string) (any, error) {
			api, id, err := c.Load(ctx, &m)
			if err != nil {
				return nil, err
			}
			out, err := api.CreateRanking(ctx, &model.Ranking{Model: id, Query: query, Documents: docs})
			if err != nil {
				return nil, err
			}
			return (*Ranking)(out), nil
		},
	}}
}
