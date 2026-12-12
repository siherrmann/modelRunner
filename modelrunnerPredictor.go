package modelrunner

import (
	"context"
	"errors"
	"fmt"
	"io/fs"

	"github.com/siherrmann/modelrunner/core/modalities/tabular"
	"github.com/siherrmann/modelrunner/model"
)

// predictorEvaluator is a loaded KIND_PREDICTION model that scores itself on
// a labelled dataset.
type predictorEvaluator interface {
	EvaluatePredictor(ctx context.Context, ds model.TabularDataset) (float64, error)
}

// CreatePredictor trains a tabular model of p.Spec on p.Train (stopping early
// on p.Val) on the device of the runner and saves it to p.Path with p.Meta and
// p.Features. The result carries the history of the run and what was stored.
func (mr *ModelRunner) CreatePredictor(ctx context.Context, p *model.Predictor) (*model.Predictor, error) {
	if err := model.Validate(p, model.TAG_CREATE); err != nil {
		return nil, err
	}
	tr, err := tabular.NewTrainer(mr.o.Platform)
	if err != nil {
		return nil, fmt.Errorf("create predictor %s: %w", p.Path, err)
	}
	defer tr.Close()
	pl, h, err := tr.CreatePredictor(ctx, p)
	if err != nil {
		return nil, fmt.Errorf("create predictor %s: %w", p.Path, err)
	}
	defer pl.Close()
	if err := pl.Save(p.Path); err != nil {
		return nil, fmt.Errorf("create predictor %s: %w", p.Path, err)
	}
	out := *p
	out.History, out.Meta, out.Features = *h, pl.Meta(), pl.Features()
	return &out, nil
}

// GetPredictor reads the spec, the features and the metadata of the tabular
// model file at path.
func (mr *ModelRunner) GetPredictor(ctx context.Context, path string) (*model.Predictor, error) {
	if path == "" {
		return nil, fmt.Errorf("get predictor: the path is empty: %w", model.ErrInvalid)
	}
	p, err := tabular.GetPredictor(path)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, fmt.Errorf("predictor %s: %w", path, model.ErrNotFound)
	}
	if err != nil {
		return nil, fmt.Errorf("get predictor %s: %w", path, err)
	}
	return p, nil
}

// EvaluatePredictor is the area under the ROC curve of the binary tabular
// model modelID on ds.
func (mr *ModelRunner) EvaluatePredictor(ctx context.Context, modelID string, ds model.TabularDataset) (float64, error) {
	e, done, err := engineOf[predictorEvaluator](mr, modelID)
	if err != nil {
		return 0, err
	}
	defer done()
	auc, err := e.EvaluatePredictor(ctx, ds)
	if err != nil {
		return 0, fmt.Errorf("evaluate predictor %q: %w", modelID, err)
	}
	return auc, nil
}
