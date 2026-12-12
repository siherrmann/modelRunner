package principal

import (
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/cmd/cli/clitest"
	"github.com/siherrmann/modelrunner/model"
)

// team is the group most cases print.
var team = model.Principal{ID: "group:team", Kind: "group", Admin: "alice", Blocks: 2, Tokens: 64,
	Members: []model.Member{{User: "alice", Role: "admin"}, {User: "bob", Role: "reader"}}, Former: []model.Member{{User: "eve"}}}

func TestPrincipal_Columns(t *testing.T) {
	t.Run("the columns of a principal", func(t *testing.T) {
		assert.Equal(t, []string{"id", "kind", "admin", "members", "former", "blocks", "tokens"}, (&Principal{}).Columns())
	})
}

func TestPrincipal_Rows(t *testing.T) {
	t.Run("one row with the members and their roles", func(t *testing.T) {
		p := Principal(team)
		assert.Equal(t, [][]string{{"group:team", "group", "alice", "alice:admin,bob:reader", "1", "2", "64"}}, p.Rows())
	})
}

func TestPrincipal_Keys(t *testing.T) {
	t.Run("the id", func(t *testing.T) {
		assert.Equal(t, []string{"group:team"}, (&Principal{ID: "group:team"}).Keys())
	})
}

func TestPrincipals_Columns(t *testing.T) {
	t.Run("the columns of a principal", func(t *testing.T) {
		assert.Equal(t, (&Principal{}).Columns(), Principals{}.Columns())
	})
}

func TestPrincipals_Rows(t *testing.T) {
	t.Run("a row per principal", func(t *testing.T) {
		rows := Principals{team, {ID: "user:alice", Kind: "person"}}.Rows()
		require.Len(t, rows, 2)
		assert.Equal(t, "user:alice", rows[1][0])
	})
}

func TestPrincipals_Keys(t *testing.T) {
	t.Run("the ids in their order", func(t *testing.T) {
		assert.Equal(t, []string{"group:team", "user:alice"}, Principals{team, {ID: "user:alice"}}.Keys())
	})
}

func Test_row(t *testing.T) {
	t.Run("a principal without members", func(t *testing.T) {
		assert.Equal(t, []string{"user:bob", "person", "", "", "0", "0", "0"}, row(model.Principal{ID: "user:bob", Kind: "person"}))
	})
}

func TestResource(t *testing.T) {
	t.Run("create, delete, get, list and export", func(t *testing.T) {
		var verbs []cli.Verb
		for _, cmd := range Resource(cli.New(nil, nil, nil)) {
			assert.Equal(t, "principal", cmd.Kind)
			verbs = append(verbs, cmd.Verb)
		}
		assert.Equal(t, []cli.Verb{cli.Create, cli.Delete, cli.Get, cli.List, cli.Export}, verbs)
	})
}

func Test_create(t *testing.T) {
	t.Run("creates the group with its admin and prints it", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().CreatePrincipal(mock.Anything, &model.Principal{ID: "team", Admin: "alice"}).Return(&team, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "create", "principal", "team", "--admin", "alice", "--memory-dir", "/m")
		require.NoError(t, err)
		assert.Equal(t, "ID          KIND   ADMIN  MEMBERS                 FORMER  BLOCKS  TOKENS\n"+
			"group:team  group  alice  alice:admin,bob:reader  1       2       64\n", out)
	})
	t.Run("-o id prints the id", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().CreatePrincipal(mock.Anything, mock.Anything).Return(&team, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "create", "principal", "team", "--admin", "alice", "-o", "id")
		require.NoError(t, err)
		assert.Equal(t, "group:team\n", out)
	})
	t.Run("without --admin the command is refused", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "create", "principal", "team")
		assert.ErrorContains(t, err, "admin")
	})
	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().CreatePrincipal(mock.Anything, mock.Anything).Return(nil, model.ErrExists)
		_, _, err := clitest.Run(t, api, Resource, "", "create", "principal", "team", "--admin", "alice")
		assert.ErrorIs(t, err, model.ErrExists)
	})
}

func Test_del(t *testing.T) {
	t.Run("deletes the group and says so", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().DeletePrincipal(mock.Anything, "team").Return(nil)
		out, _, err := clitest.Run(t, api, Resource, "", "delete", "principal", "team")
		require.NoError(t, err)
		assert.Equal(t, "deleted principal team\n", out)
	})
	t.Run("an unknown group is not found", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().DeletePrincipal(mock.Anything, "nobody").Return(model.ErrNotFound)
		_, _, err := clitest.Run(t, api, Resource, "", "delete", "principal", "nobody")
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
}

func Test_get(t *testing.T) {
	t.Run("-o json prints the principal", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().GetPrincipal(mock.Anything, "team").Return(&team, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "get", "principal", "team", "-o", "json")
		require.NoError(t, err)
		assert.Contains(t, out, `"id": "group:team"`)
		assert.Contains(t, out, `"blocks": 2`)
	})
	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().GetPrincipal(mock.Anything, "nobody").Return(nil, model.ErrNotFound)
		_, _, err := clitest.Run(t, api, Resource, "", "get", "principal", "nobody")
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
}

func Test_list(t *testing.T) {
	t.Run("the principals of a user, -o id prints the ids", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().ListPrincipal(mock.Anything, model.PrincipalFilter{User: "bob"}).Return([]model.Principal{team}, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "list", "principal", "--user", "bob", "-o", "id")
		require.NoError(t, err)
		assert.Equal(t, "group:team\n", out)
	})
	t.Run("all principals as a table", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().ListPrincipal(mock.Anything, model.PrincipalFilter{}).Return([]model.Principal{team, {ID: "user:alice", Kind: "person"}}, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "list", "principal")
		require.NoError(t, err)
		assert.Contains(t, out, "user:alice  person")
	})
	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		boom := errors.New("boom")
		api.EXPECT().ListPrincipal(mock.Anything, mock.Anything).Return(nil, boom)
		_, _, err := clitest.Run(t, api, Resource, "", "list", "principal")
		assert.ErrorIs(t, err, boom)
	})
}

func Test_export(t *testing.T) {
	t.Run("writes the tar stream to --out", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "team.tar")
		api := clitest.NewAPI(t)
		api.EXPECT().ExportPrincipal(mock.Anything, "team", mock.Anything).RunAndReturn(func(_ context.Context, _ string, w io.Writer) error {
			_, err := io.WriteString(w, "tar")
			return err
		})
		out, _, err := clitest.Run(t, api, Resource, "", "export", "principal", "team", "--out", path)
		require.NoError(t, err)
		assert.Equal(t, "exported principal team\n", out)
		b, err := os.ReadFile(path)
		require.NoError(t, err)
		assert.Equal(t, "tar", string(b))
	})
	t.Run("a failed export leaves no file", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "team.tar")
		api := clitest.NewAPI(t)
		api.EXPECT().ExportPrincipal(mock.Anything, "nobody", mock.Anything).Return(model.ErrNotFound)
		_, _, err := clitest.Run(t, api, Resource, "", "export", "principal", "nobody", "--out", path)
		assert.ErrorIs(t, err, model.ErrNotFound)
		assert.NoFileExists(t, path)
	})
	t.Run("a file that cannot be written is an error", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "export", "principal", "team", "--out", filepath.Join(t.TempDir(), "no", "dir", "x.tar"))
		assert.ErrorIs(t, err, os.ErrNotExist)
	})
}
