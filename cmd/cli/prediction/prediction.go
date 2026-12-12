// Package prediction is the prediction resource of the command line: create
// prediction runs a tabular model (trained with create predictor) on feature
// rows.
package prediction

import (
	"context"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"

	"github.com/spf13/cobra"
	"github.com/spf13/pflag"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/model"
)

// Prediction is a prediction as the command prints it: a row per input row
// with its outputs.
type Prediction model.Prediction

// Columns are the columns of the table.
func (p *Prediction) Columns() []string { return []string{"row", "input", "output"} }

// Rows are the input rows in their order.
func (p *Prediction) Rows() [][]string {
	rows := make([][]string, len(p.Outputs))
	for i, o := range p.Outputs {
		rows[i] = []string{strconv.Itoa(i), floats(p.Inputs[i]), floats(o)}
	}
	return rows
}

// floats is v with four decimals, space separated.
func floats(v []float32) string {
	parts := make([]string, len(v))
	for i, x := range v {
		parts[i] = strconv.FormatFloat(float64(x), 'f', 4, 32)
	}
	return strings.Join(parts, " ")
}

// parseInputs reads the feature rows of s: a JSON array of rows, or one row.
func parseInputs(s string) ([][]float32, error) {
	var rows [][]float32
	if err := json.Unmarshal([]byte(s), &rows); err == nil {
		return rows, nil
	}
	var row []float32
	if err := json.Unmarshal([]byte(s), &row); err != nil {
		return nil, fmt.Errorf("%w: the input is no JSON row or array of rows: %w", model.ErrInvalid, err)
	}
	return [][]float32{row}, nil
}

// Resource is the commands of the prediction resource for the run c.
func Resource(c *cli.CLI) []cli.Command {
	m := model.Model{Kind: model.KIND_PREDICTION}
	var (
		input string
		stdin bool
	)
	return []cli.Command{{
		Verb:  cli.Create,
		Kind:  "prediction",
		Short: "Run a tabular model on feature rows",
		Long: "Loads the tabular model --model and predicts every row of --input (or standard input with --stdin): a JSON " +
			"array of rows [[0.1,2],[0.5,1]] or one row [0.1,2]. A binary or multiclass model gives probabilities, a " +
			"regression its values.",
		Example: cli.Self + " create prediction --model churn.safetensors --input '[[0.1,2],[0.5,1]]'",
		Flags: func(f *pflag.FlagSet) {
			f.StringVarP(&m.Path, "model", "m", "", "the tabular model file")
			_ = cobra.MarkFlagRequired(f, "model")
			f.StringVarP(&input, "input", "i", "", "the feature rows as JSON")
			f.BoolVar(&stdin, "stdin", false, "read the feature rows from standard input")
		},
		Run: func(ctx context.Context, c *cli.CLI, _ string) (any, error) {
			text, err := c.Text(input, stdin)
			if err != nil {
				return nil, err
			}
			rows, err := parseInputs(text)
			if err != nil {
				return nil, err
			}
			api, id, err := c.Load(ctx, &m)
			if err != nil {
				return nil, err
			}
			out, err := api.CreatePrediction(ctx, &model.Prediction{Model: id, Inputs: rows})
			if err != nil {
				return nil, err
			}
			return (*Prediction)(out), nil
		},
	}}
}
