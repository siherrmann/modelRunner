package p2b

import (
	"bytes"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestRunHeads(t *testing.T) {
	t.Run("the heads of every layout survive the codec and merge to the corpus", func(t *testing.T) {
		var b bytes.Buffer
		RunHeads(&b, topicContext(t), 40, 4, 1)
		for _, arrival := range []string{"sequential", "interleaved-4"} {
			for _, layout := range []string{"arrival", "communities"} {
				rows := tableRows(b.String(), arrival, layout)
				if assert.Len(t, rows, 1) {
					assert.Equal(t, []string{"true", "true"}, rows[0][6:8])
				}
			}
		}
		assert.Contains(t, b.String(), "Bloom what-if")
	})
}
