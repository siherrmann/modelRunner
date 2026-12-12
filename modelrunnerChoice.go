package modelrunner

import (
	"context"
	"fmt"

	"github.com/siherrmann/modelrunner/model"
)

// chooser is a loaded KIND_ADAPTER model: it scores fixed options as the
// continuation of prompts.
type chooser interface {
	CreateChoice(ctx context.Context, prompts, options []string, bos bool) ([]model.Choice, error)
}

// CreateChoice scores, for each prompt of c, the probability of each option
// as its continuation on the model c.Model with its adapter. A prompt is the
// exact text the model continues; every option must begin with its own token.
func (mr *ModelRunner) CreateChoice(ctx context.Context, c *model.ChoiceSet) (*model.ChoiceSet, error) {
	if err := model.Validate(c, model.TAG_CREATE); err != nil {
		return nil, err
	}
	e, done, err := engineOf[chooser](mr, c.Model)
	if err != nil {
		return nil, err
	}
	defer done()
	choices, err := e.CreateChoice(ctx, c.Prompts, c.Options, c.BOS)
	if err != nil {
		return nil, fmt.Errorf("create choice on model %q: %w", c.Model, err)
	}
	out := *c
	out.Choices = choices
	return &out, nil
}
