// Package predictor is the predictor resource of the command line: tabular
// models (MLPs on feature vectors). create predictor trains one, get predictor
// reads its spec and evaluate predictor scores a binary one on labelled rows.
// Run one with create prediction.
package predictor

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"strconv"
	"strings"

	"github.com/spf13/cobra"
	"github.com/spf13/pflag"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/model"
)

// datasetHelp is how a dataset file looks, for the help of the commands that
// read one.
const datasetHelp = `A dataset is a JSON file {"x":[[0.1,2],[0.5,1]],"y":[1,0]}: a row of features per example and the targets ` +
	"(regression and binary: outputs per row, row after row; multiclass: one class id per row), optionally " +
	`"w" with a weight per row.`

// Predictor is a tabular model as the commands print it: its spec and, after
// training, its best epoch.
type Predictor model.Predictor

// Columns are the columns of the table.
func (p *Predictor) Columns() []string {
	return []string{"path", "task", "act", "layers", "features", "epochs", "best epoch", "best loss", "device"}
}

// Rows are the one row of the model.
func (p *Predictor) Rows() [][]string {
	dims := make([]string, 0, len(p.Spec.Hidden)+2)
	for _, d := range p.Spec.Dims() {
		dims = append(dims, strconv.Itoa(d))
	}
	h := p.History
	epochs, best, bestLoss, device := "-", "-", "-", "-"
	if len(h.Epochs) > 0 {
		epochs, best, bestLoss, device = strconv.Itoa(len(h.Epochs)), strconv.Itoa(h.BestEpoch), strconv.FormatFloat(h.BestLoss, 'f', 4, 64), h.Device
	}
	return [][]string{{p.Path, p.Spec.Task.String(), p.Spec.Act.String(), strings.Join(dims, "-"), strings.Join(p.Features, ","), epochs, best, bestLoss, device}}
}

// Keys is the path of the model file.
func (p *Predictor) Keys() []string { return []string{p.Path} }

// Evaluation is the score of a binary predictor on labelled rows: the area
// under the ROC curve on Count rows.
type Evaluation struct {
	Path  string  `json:"path"`
	AUC   float64 `json:"auc"`
	Count int     `json:"rows"`
}

// Columns are the columns of the table.
func (e *Evaluation) Columns() []string { return []string{"path", "auc", "rows"} }

// Rows are the one row of the score.
func (e *Evaluation) Rows() [][]string {
	return [][]string{{e.Path, strconv.FormatFloat(e.AUC, 'f', 4, 64), strconv.Itoa(e.Count)}}
}

// Keys is the path of the model file.
func (e *Evaluation) Keys() []string { return []string{e.Path} }

// readDataset reads the JSON dataset file at path, an empty one for an empty
// path.
func readDataset(path string) (model.TabularDataset, error) {
	var ds model.TabularDataset
	if path == "" {
		return ds, nil
	}
	b, err := os.ReadFile(path) // #nosec G304 -- the user names the dataset
	if err != nil {
		return ds, fmt.Errorf("read dataset: %w", err)
	}
	if err := json.Unmarshal(b, &ds); err != nil {
		return ds, fmt.Errorf("%w: dataset %s: %w", model.ErrInvalid, path, err)
	}
	return ds, nil
}

// Resource is the commands of the predictor resource for the run c.
func Resource(c *cli.CLI) []cli.Command {
	return []cli.Command{create(), get(), evaluate()}
}

// create is create predictor: train a tabular model and save it.
func create() cli.Command {
	o := model.DefaultTabularTrainOptions()
	var spec, train, val, out string
	var features []string
	return cli.Command{
		Verb:  cli.Create,
		Kind:  "predictor",
		Short: "Train a tabular model (an MLP on feature vectors) and save it to --out",
		Long: "Trains a multi-layer perceptron of --spec on --train with AdamW in mini-batches, stopping early when the loss " +
			"on --val stops improving, and saves it to --out with the --features names. --spec is JSON: " +
			`{"inputs":2,"hidden":[16],"outputs":1,"act":"gelu","task":"binary"} (act: silu, gelu, gelu_tanh, relu, sigmoid; ` +
			"task: regression, binary, multiclass). --verbose prints every epoch.\n\n" + datasetHelp,
		Example: cli.Self + ` create predictor --spec '{"inputs":2,"hidden":[16],"outputs":1,"act":"gelu","task":"binary"}' --train train.json --val val.json --out churn.safetensors`,
		Flags: func(f *pflag.FlagSet) {
			f.StringVar(&spec, "spec", "", "the layers, activation and task as JSON")
			f.StringVar(&train, "train", "", "the training dataset (JSON)")
			f.StringVar(&val, "val", "", "the validation dataset (JSON) training stops early on")
			f.StringVar(&out, "out", "", "the model file to write")
			f.StringSliceVar(&features, "features", nil, "the feature names, stored with the model")
			f.IntVar(&o.Epochs, "epochs", o.Epochs, "epochs")
			f.IntVar(&o.BatchSize, "batch", o.BatchSize, "rows per optimizer step")
			f.Float32Var(&o.LR, "lr", o.LR, "learning rate")
			f.Float32Var(&o.WeightDecay, "wd", o.WeightDecay, "weight decay")
			f.Int64Var(&o.Seed, "seed", o.Seed, "seed")
			f.IntVar(&o.Patience, "patience", o.Patience, "stop after this many epochs without improvement on --val (0: never)")
			f.Float32Var(&o.PosWeight, "pos-weight", 0, "binary: the weight of positive targets (0: as given)")
			for _, name := range []string{"spec", "train", "out"} {
				_ = cobra.MarkFlagRequired(f, name)
			}
		},
		Run: func(ctx context.Context, c *cli.CLI, _ string) (any, error) {
			p := model.Predictor{Path: out, Features: features, Options: &o}
			if err := json.Unmarshal([]byte(spec), &p.Spec); err != nil {
				return nil, fmt.Errorf("%w: --spec: %w", model.ErrInvalid, err)
			}
			var err error
			if p.Train, err = readDataset(train); err != nil {
				return nil, err
			}
			if p.Val, err = readDataset(val); err != nil {
				return nil, err
			}
			if c.Verbose {
				o.Log = func(epoch int, trainLoss, valLoss float64) {
					fmt.Fprintf(c.Err, "epoch %d  train loss %.4f  val loss %.4f\n", epoch, trainLoss, valLoss)
				}
			}
			api, err := c.API(ctx)
			if err != nil {
				return nil, err
			}
			res, err := api.CreatePredictor(ctx, &p)
			if err != nil {
				return nil, err
			}
			return (*Predictor)(res), nil
		},
	}
}

// get is get predictor: the spec of a model file.
func get() cli.Command {
	return cli.Command{
		Verb:    cli.Get,
		Kind:    "predictor",
		Key:     "path",
		Short:   "Show the spec and the features of a tabular model file",
		Example: cli.Self + " get predictor churn.safetensors",
		Run: func(ctx context.Context, c *cli.CLI, path string) (any, error) {
			api, err := c.API(ctx)
			if err != nil {
				return nil, err
			}
			p, err := api.GetPredictor(ctx, path)
			if err != nil {
				return nil, err
			}
			return (*Predictor)(p), nil
		},
	}
}

// evaluate is evaluate predictor: the AUC of a binary model on a dataset.
func evaluate() cli.Command {
	m := model.Model{Kind: model.KIND_PREDICTION}
	var data string
	return cli.Command{
		Verb:    cli.Evaluate,
		Kind:    "predictor",
		Short:   "Score a binary tabular model on a labelled dataset (area under the ROC curve)",
		Long:    "Loads the tabular model --model and gives the area under the ROC curve of its predictions on --data.\n\n" + datasetHelp,
		Example: cli.Self + " evaluate predictor --model churn.safetensors --data test.json",
		Flags: func(f *pflag.FlagSet) {
			f.StringVarP(&m.Path, "model", "m", "", "the tabular model file")
			f.StringVar(&data, "data", "", "the labelled dataset (JSON)")
			_ = cobra.MarkFlagRequired(f, "model")
			_ = cobra.MarkFlagRequired(f, "data")
		},
		Run: func(ctx context.Context, c *cli.CLI, _ string) (any, error) {
			ds, err := readDataset(data)
			if err != nil {
				return nil, err
			}
			api, id, err := c.Load(ctx, &m)
			if err != nil {
				return nil, err
			}
			auc, err := api.EvaluatePredictor(ctx, id, ds)
			if err != nil {
				return nil, err
			}
			return &Evaluation{Path: m.Path, AUC: auc, Count: ds.Len()}, nil
		},
	}
}
