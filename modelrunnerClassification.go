package modelrunner

import (
	"context"
	"fmt"

	"github.com/siherrmann/modelrunner/core/modalities/rerank"
	"github.com/siherrmann/modelrunner/model"
)

// classifier is a loaded model with a classification head that scores a
// single text: a ranking model.
type classifier interface {
	CreateClassification(ctx context.Context, in rerank.ClassifyInput) (rerank.ClassifyResult, error)
}

// CreateClassification scores the text of c on the ranking model c.Model;
// Logits hold the raw score of every label of its head.
func (mr *ModelRunner) CreateClassification(ctx context.Context, c *model.Classification) (*model.Classification, error) {
	if err := model.Validate(c, model.TAG_CREATE); err != nil {
		return nil, err
	}
	cl, done, err := engineOf[classifier](mr, c.Model)
	if err != nil {
		return nil, err
	}
	defer done()
	res, err := cl.CreateClassification(ctx, rerank.ClassifyInput{Text: c.Text})
	if err != nil {
		return nil, fmt.Errorf("create classification on model %q: %w", c.Model, err)
	}
	out := *c
	out.Logits = res.Logits
	return &out, nil
}
