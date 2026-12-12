package audit

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/cmd/cli/clitest"
	"github.com/siherrmann/modelrunner/model"
)

// entries are the entries most cases print.
var entries = []model.Audit{{Time: 1_700_000_000_000, Actor: "admin", Action: "create-group", Principal: "group:team", Detail: "admin alice"}}

func TestAudits_Columns(t *testing.T) {
	t.Run("the columns of an entry", func(t *testing.T) {
		assert.Equal(t, []string{"time", "actor", "action", "principal", "detail"}, Audits{}.Columns())
	})
}

func TestAudits_Rows(t *testing.T) {
	t.Run("a row per entry with its time", func(t *testing.T) {
		assert.Equal(t, [][]string{{"2023-11-14 22:13:20", "admin", "create-group", "group:team", "admin alice"}}, Audits(entries).Rows())
	})
}

func TestResource(t *testing.T) {
	t.Run("list", func(t *testing.T) {
		cmds := Resource(cli.New(nil, nil, nil))
		require.Len(t, cmds, 1)
		assert.Equal(t, cli.List, cmds[0].Verb)
		assert.Equal(t, "audit", cmds[0].Kind)
	})
}

func Test_list(t *testing.T) {
	t.Run("the log as a table", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().ListAudit(mock.Anything, model.AuditFilter{}).Return(entries, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "list", "audit")
		require.NoError(t, err)
		assert.Equal(t, "TIME                 ACTOR  ACTION        PRINCIPAL   DETAIL\n2023-11-14 22:13:20  admin  create-group  group:team  admin alice\n", out)
	})
	t.Run("the entries of a principal, -o json", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().ListAudit(mock.Anything, model.AuditFilter{Principal: "team"}).Return(entries, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "list", "audit", "--principal", "team", "-o", "json")
		require.NoError(t, err)
		assert.Contains(t, out, `"action": "create-group"`)
	})
	t.Run("-o id is refused: an entry has no key", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().ListAudit(mock.Anything, mock.Anything).Return(entries, nil)
		_, _, err := clitest.Run(t, api, Resource, "", "list", "audit", "-o", "id")
		assert.ErrorIs(t, err, cli.ErrOutput)
	})
	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().ListAudit(mock.Anything, mock.Anything).Return(nil, model.ErrInvalid)
		_, _, err := clitest.Run(t, api, Resource, "", "list", "audit")
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
}
