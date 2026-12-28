package vlm

import (
	"github.com/siherrmann/gpuer"

	mediaimage "github.com/siherrmann/modelrunner/core/media/image"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// eyes is what a family of vision towers adds to a language model.
type eyes struct {
	width     int    // of the rows the tower gives, the width of the language model
	token     string // see llm.Sight.Placeholder
	prompt    string // see llm.Sight.Prompt
	sections  [2]int
	positions *MRoPEConfig // nil: the rows of an image are numbered like text
	layout    func(width, height int) (llm.MediaLayout, error)
	load      func(g *gpuer.Gpuer) (*tower[*mediaimage.File], error)
}

// sight is the llm.Sight of every family.
type sight struct {
	*sense[*mediaimage.File]
	eyes *eyes
}

func newSight(g *gpuer.Gpuer, e *eyes) *sight {
	return &sight{eyes: e, sense: &sense[*mediaimage.File]{
		g: g, width: e.width, load: e.load,
		hash: func(f *mediaimage.File) [32]byte { return f.Hash },
		rows: func(f *mediaimage.File) (int, error) {
			layout, err := e.layout(f.Width, f.Height)
			return layout.Rows, err
		},
	}}
}

// Layout is part of llm.Sight.
func (s *sight) Layout(width, height int) (llm.MediaLayout, error) {
	return s.eyes.layout(width, height)
}

// Placeholder is part of llm.Sight.
func (s *sight) Placeholder() (string, [2]int) { return s.eyes.token, s.eyes.sections }

// Prompt is part of llm.Sight.
func (s *sight) Prompt() string { return s.eyes.prompt }

// Positions is part of llm.Sight.
func (s *sight) Positions(prompt []int32, images []llm.MediaLayout, visual *llm.RowVisual) error {
	if s.eyes.positions == nil {
		return nil
	}
	grids := make([]MRoPEImageGrid, len(images))
	for i, l := range images {
		grids[i] = MRoPEImageGrid{GridT: l.GridT, GridH: l.GridH, GridW: l.GridW}
	}
	pos, err := ComputeMRoPEPositions(prompt, grids, *s.eyes.positions)
	if err != nil {
		return err
	}
	visual.MRoPETPos, visual.MRoPEHPos, visual.MRoPEWPos, visual.MRoPEPositionDelta = pos.T, pos.H, pos.W, pos.PositionDelta
	return nil
}
