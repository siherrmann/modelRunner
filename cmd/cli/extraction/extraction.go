// Package extraction is the extraction resource of the command line: create
// extraction finds the entities of texts and the relations between them.
package extraction

import (
	"context"
	"strconv"

	"github.com/spf13/cobra"
	"github.com/spf13/pflag"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/model"
)

// Set is an extraction set as the command prints it: a row per entity and
// per relation of every text, the relations after the entities of their
// text.
type Set model.ExtractionSet

// Columns are the columns of the table.
func (s *Set) Columns() []string { return []string{"item", "type", "label", "text", "score"} }

// Rows are the entities and relations of the items in their order.
func (s *Set) Rows() [][]string {
	var rows [][]string
	for i, it := range s.Items {
		item := strconv.Itoa(i)
		for _, e := range it.Entities {
			rows = append(rows, []string{item, "entity", e.Label, e.Text, score(e.Score)})
		}
		for _, r := range it.Relations {
			rows = append(rows, []string{item, "relation", r.Type, it.Entities[r.Head].Text + " -> " + it.Entities[r.Tail].Text, score(r.Score)})
		}
	}
	return rows
}

// score is a score as the table shows it.
func score(s float32) string { return strconv.FormatFloat(float64(s), 'f', 4, 32) }

// Resource is the commands of the extraction resource for the run c.
func Resource(c *cli.CLI) []cli.Command {
	m := model.Model{Kind: model.KIND_EXTRACTION}
	var set model.ExtractionSet
	var texts []string
	return []cli.Command{{
		Verb:  cli.Create,
		Kind:  "extraction",
		Short: "Extract entities and the relations between them with a zero-shot model",
		Long: "Loads a GLiNER checkpoint and finds the entities of every --label in every --text, with no fixed label " +
			"vocabulary. --relation adds the relations of that type between the entities: scored by the GLiREL " +
			"checkpoint of --relation-model when given (generally better), else by GLiNER's own relation prompting.",
		Example: cli.Self + " create extraction --model ./gliner-small-v2.1 --text \"Berlin is the capital of Germany.\" " +
			"--label city --label country --relation \"capital of\" --relation-model ./glirel-beta",
		Flags: func(f *pflag.FlagSet) {
			cli.ModelFlags(f, &m)
			f.StringVar(&m.RelationPath, "relation-model", "", "a GLiREL checkpoint that scores the relations")
			f.StringArrayVarP(&texts, "text", "t", nil, "a text to extract from (repeatable)")
			f.StringArrayVarP(&set.Labels, "label", "l", nil, "an entity label to look for (repeatable)")
			f.Float32Var(&set.Threshold, "threshold", 0, "the entity score cut (0: 0.5)")
			f.StringArrayVar(&set.Relations, "relation", nil, "a relation type to look for between the entities (repeatable)")
			f.Float32Var(&set.RelationThreshold, "relation-threshold", 0, "the relation score cut (0: 0.5)")
			_ = cobra.MarkFlagRequired(f, "text")
			_ = cobra.MarkFlagRequired(f, "label")
		},
		Run: func(ctx context.Context, c *cli.CLI, _ string) (any, error) {
			api, id, err := c.Load(ctx, &m)
			if err != nil {
				return nil, err
			}
			set.Model = id
			for _, t := range texts {
				set.Items = append(set.Items, model.Extraction{Text: t})
			}
			out, err := api.CreateExtraction(ctx, &set)
			if err != nil {
				return nil, err
			}
			return (*Set)(out), nil
		},
	}}
}
