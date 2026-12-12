package modelrunner

import (
	"context"
	"fmt"

	"github.com/siherrmann/modelrunner/core/modalities/tabular"
	"github.com/siherrmann/modelrunner/model"
)

// predictionCreator is a loaded KIND_PREDICTION model: a tabular model that
// predicts outputs for feature rows.
type predictionCreator interface {
	CreatePrediction(ctx context.Context, x [][]float32) ([][]float32, error)
}

// loadPrediction loads the tabular model file m names onto the device of the
// runner.
func (mr *ModelRunner) loadPrediction(ctx context.Context, m *model.Model) (engine, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	p, err := tabular.NewPipeline(m.Path, mr.o.Platform)
	if err != nil {
		return nil, err
	}
	m.Architecture = "mlp"
	return p, nil
}

// CreatePrediction predicts the outputs of every input row of p on the model
// p.Model: probabilities for a binary or multiclass model, values for a
// regression.
func (mr *ModelRunner) CreatePrediction(ctx context.Context, p *model.Prediction) (*model.Prediction, error) {
	if err := model.Validate(p, model.TAG_CREATE); err != nil {
		return nil, err
	}
	e, done, err := engineOf[predictionCreator](mr, p.Model)
	if err != nil {
		return nil, err
	}
	defer done()
	outs, err := e.CreatePrediction(ctx, p.Inputs)
	if err != nil {
		return nil, fmt.Errorf("create prediction on model %q: %w", p.Model, err)
	}
	out := *p
	out.Outputs = outs
	return &out, nil
}
