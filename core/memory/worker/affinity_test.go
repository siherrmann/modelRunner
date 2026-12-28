package worker

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

func TestApplyOutcomes(t *testing.T) {
	t.Run("a long log is applied in batches and every event counts once", func(t *testing.T) {
		_, g, refs := globalEnv(t, 10)
		pair := []uint64{uint64(refs[0]), uint64(refs[9])}
		for i := 0; i < applyBatch+10; i++ {
			_, err := g.OutcomeLog().Append(models.Outcome{Kind: models.OutcomeRecall, Refs: pair, Ground: pair})
			require.NoError(t, err)
		}
		rep, err := ApplyOutcomes(g, store.LearnOpts{})
		require.NoError(t, err)
		assert.Equal(t, applyBatch+10, rep.Events)
		assert.Equal(t, applyBatch+10, rep.Learn.Events)
		assert.Equal(t, applyBatch+10, rep.Learn.Grounded)
	})
	t.Run("records that are no recall move the watermark only", func(t *testing.T) {
		_, g, _ := globalEnv(t, 2)
		_, err := g.OutcomeLog().CreateOutcome("task", "run", models.ClassOK, nil, 1)
		require.NoError(t, err)
		rep, err := ApplyOutcomes(g, store.LearnOpts{})
		require.NoError(t, err)
		assert.Equal(t, 1, rep.Scanned)
		assert.Zero(t, rep.Events)
		rep, err = ApplyOutcomes(g, store.LearnOpts{})
		require.NoError(t, err)
		assert.Zero(t, rep.Scanned)
	})
}
