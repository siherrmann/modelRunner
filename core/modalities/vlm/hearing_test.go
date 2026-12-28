package vlm

import (
	"errors"
	"testing"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	mediaaudio "github.com/siherrmann/modelrunner/core/media/audio"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// plainHearing has a row of width 1 for every sample.
func plainHearing(g *gpuer.Gpuer) *hearing {
	return newHearing(g, &ears{
		width: 1, token: "<snd>", prompt: "what is said?",
		layout: func(samples, _ int) (llm.MediaLayout, error) {
			if samples == 0 {
				return llm.MediaLayout{}, errors.New("silence")
			}
			return llm.MediaLayout{Rows: samples}, nil
		},
		load: func(g *gpuer.Gpuer) (*tower[*mediaaudio.Clip], error) {
			return &tower[*mediaaudio.Clip]{
				encode: func(c *mediaaudio.Clip) (backend.DevicePtr, error) {
					return backend.AllocSlice(g.Driver, c.PCM)
				},
				close: func() {},
			}, nil
		},
	})
}

func TestNewHearing(t *testing.T) {
	h := plainHearing(newCPUEnv(t).G)
	t.Run("encodes as many rows as the layout has", func(t *testing.T) {
		out, err := h.Encode([]*mediaaudio.Clip{{PCM: make([]float32, 3), Hash: [32]byte{1}}, {PCM: make([]float32, 5), Hash: [32]byte{2}}})
		require.NoError(t, err)
		assert.Equal(t, []int{12, 20}, []int{len(out[0]), len(out[1])})
	})
	t.Run("a clip without a layout", func(t *testing.T) {
		_, err := h.Encode([]*mediaaudio.Clip{{}})
		assert.ErrorContains(t, err, "silence")
	})
}

func TestHearing_Layout(t *testing.T) {
	t.Run("asks the family", func(t *testing.T) {
		l, err := plainHearing(nil).Layout(4, 16000)
		require.NoError(t, err)
		assert.Equal(t, 4, l.Rows)
	})
}

func TestHearing_Placeholder(t *testing.T) {
	t.Run("of the family", func(t *testing.T) { assert.Equal(t, "<snd>", plainHearing(nil).Placeholder()) })
}

func TestHearing_Prompt(t *testing.T) {
	t.Run("of the family", func(t *testing.T) { assert.Equal(t, "what is said?", plainHearing(nil).Prompt()) })
}
