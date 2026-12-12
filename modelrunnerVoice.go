package modelrunner

import (
	"context"
	"fmt"

	"github.com/siherrmann/modelrunner/model"
)

// voiceLister is a loaded text-to-speech model that names its voices.
type voiceLister interface {
	ListVoice() ([]string, error)
}

// ListVoice lists the voices of the speech model filter.Model.
func (mr *ModelRunner) ListVoice(ctx context.Context, filter model.VoiceFilter) ([]model.Voice, error) {
	if err := model.Validate(&filter, model.TAG_LIST); err != nil {
		return nil, err
	}
	l, done, err := engineOf[voiceLister](mr, filter.Model)
	if err != nil {
		return nil, err
	}
	defer done()
	names, err := l.ListVoice()
	if err != nil {
		return nil, fmt.Errorf("list voice of model %q: %w", filter.Model, err)
	}
	out := make([]model.Voice, 0, len(names))
	for _, n := range names {
		out = append(out, model.Voice{Name: n})
	}
	return out, nil
}
