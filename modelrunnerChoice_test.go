package modelrunner

import (
	"context"
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/model"
)

// fakeChooser gives every option the same probability, or fails with err.
type fakeChooser struct {
	plainEngine
	bos bool
	err error
}

// CreateChoice spreads the probability evenly over the options of every prompt.
func (f *fakeChooser) CreateChoice(_ context.Context, prompts, options []string, bos bool) ([]model.Choice, error) {
	f.bos = bos
	if f.err != nil {
		return nil, f.err
	}
	out := make([]model.Choice, len(prompts))
	for i := range out {
		p := make([]float64, len(options))
		for j := range p {
			p[j] = 1 / float64(len(options))
		}
		out[i] = model.Choice{Options: options, P: p}
	}
	return out, nil
}

func TestModelRunner_CreateChoice(t *testing.T) {
	ctx := context.Background()

	t.Run("returns a choice per prompt in their order", func(t *testing.T) {
		mr := testRunner(t)
		f := &fakeChooser{}
		addFake(mr, "m", model.KIND_ADAPTER, f)
		got, err := mr.CreateChoice(ctx, &model.ChoiceSet{Model: "m", Prompts: []string{"a", "b"}, Options: []string{"yes", "no"}, BOS: true})
		require.NoError(t, err)
		assert.True(t, f.bos)
		require.Len(t, got.Choices, 2)
		assert.Equal(t, []float64{0.5, 0.5}, got.Choices[1].P)
		assert.Equal(t, []string{"a", "b"}, got.Prompts)
	})

	t.Run("a set with one option is invalid", func(t *testing.T) {
		_, err := testRunner(t).CreateChoice(ctx, &model.ChoiceSet{Model: "m", Prompts: []string{"a"}, Options: []string{"yes"}})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})

	t.Run("a model of another kind is refused", func(t *testing.T) {
		mr := testRunner(t)
		addFake(mr, "e", model.KIND_EMBEDDING, &plainEngine{})
		_, err := mr.CreateChoice(ctx, &model.ChoiceSet{Model: "e", Prompts: []string{"a"}, Options: []string{"yes", "no"}})
		assert.ErrorIs(t, err, model.ErrKind)
	})

	t.Run("the error of the engine is wrapped", func(t *testing.T) {
		mr := testRunner(t)
		boom := errors.New("boom")
		addFake(mr, "m", model.KIND_ADAPTER, &fakeChooser{err: boom})
		_, err := mr.CreateChoice(ctx, &model.ChoiceSet{Model: "m", Prompts: []string{"a"}, Options: []string{"yes", "no"}})
		assert.ErrorIs(t, err, boom)
		assert.ErrorContains(t, err, `create choice on model "m"`)
	})
}
