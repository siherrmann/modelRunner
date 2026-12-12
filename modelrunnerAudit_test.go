package modelrunner

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/model"
)

func TestModelRunner_ListAudit(t *testing.T) {
	ctx := context.Background()
	mr, _ := memoryRunner(t, seedTeam)
	_, err := mr.CreatePrincipal(ctx, &model.Principal{ID: "ops", Admin: "carol"})
	require.NoError(t, err)
	t.Run("the whole log, oldest first", func(t *testing.T) {
		es, err := mr.ListAudit(ctx, model.AuditFilter{})
		require.NoError(t, err)
		require.NotEmpty(t, es)
		for i := 1; i < len(es); i++ {
			assert.LessOrEqual(t, es[i-1].Time, es[i].Time)
		}
		var ps []string
		for _, e := range es {
			ps = append(ps, e.Principal)
		}
		assert.Contains(t, ps, "group:team")
		assert.Contains(t, ps, "group:ops")
	})
	t.Run("the entries of one principal", func(t *testing.T) {
		es, err := mr.ListAudit(ctx, model.AuditFilter{Principal: "ops"})
		require.NoError(t, err)
		require.NotEmpty(t, es)
		for _, e := range es {
			assert.Equal(t, "group:ops", e.Principal)
		}
	})
}
