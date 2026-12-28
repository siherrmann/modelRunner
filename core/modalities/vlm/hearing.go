package vlm

import (
	"github.com/siherrmann/gpuer"

	mediaaudio "github.com/siherrmann/modelrunner/core/media/audio"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// ears is what a family of audio towers adds to a language model.
type ears struct {
	width  int    // of the rows the tower gives, the width of the language model
	token  string // see llm.Hearing.Placeholder
	prompt string // see llm.Hearing.Prompt
	layout func(samples, sampleRate int) (llm.MediaLayout, error)
	load   func(g *gpuer.Gpuer) (*tower[*mediaaudio.Clip], error)
}

// hearing is the llm.Hearing of every family.
type hearing struct {
	*sense[*mediaaudio.Clip]
	ears *ears
}

func newHearing(g *gpuer.Gpuer, e *ears) *hearing {
	return &hearing{ears: e, sense: &sense[*mediaaudio.Clip]{
		g: g, width: e.width, load: e.load,
		hash: func(c *mediaaudio.Clip) [32]byte { return c.Hash },
		rows: func(c *mediaaudio.Clip) (int, error) {
			layout, err := e.layout(len(c.PCM), c.SampleRate)
			return layout.Rows, err
		},
	}}
}

// Layout is part of llm.Hearing.
func (h *hearing) Layout(samples, sampleRate int) (llm.MediaLayout, error) {
	return h.ears.layout(samples, sampleRate)
}

// Placeholder is part of llm.Hearing.
func (h *hearing) Placeholder() string { return h.ears.token }

// Prompt is part of llm.Hearing.
func (h *hearing) Prompt() string { return h.ears.prompt }
