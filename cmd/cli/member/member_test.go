package member

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/cmd/cli/clitest"
	"github.com/siherrmann/modelrunner/model"
)

// bob is the member most cases print.
func bob(train bool) *model.Member {
	return &model.Member{Principal: "group:team", User: "bob", Role: "reader", Train: &train, Added: 1_700_000_000_000}
}

func TestMember_Columns(t *testing.T) {
	t.Run("the columns of a member", func(t *testing.T) {
		assert.Equal(t, []string{"principal", "user", "role", "train", "added", "gone"}, (&Member{}).Columns())
	})
}

func TestMember_Rows(t *testing.T) {
	t.Run("one row", func(t *testing.T) {
		assert.Equal(t, [][]string{{"group:team", "bob", "reader", "true", "2023-11-14 22:13", "-"}}, (*Member)(bob(true)).Rows())
	})
}

func TestMember_Keys(t *testing.T) {
	t.Run("the user", func(t *testing.T) {
		assert.Equal(t, []string{"bob"}, (*Member)(bob(true)).Keys())
	})
}

func TestMembers_Columns(t *testing.T) {
	t.Run("the columns of a member", func(t *testing.T) {
		assert.Equal(t, (&Member{}).Columns(), Members{}.Columns())
	})
}

func TestMembers_Rows(t *testing.T) {
	t.Run("a row per member", func(t *testing.T) {
		assert.Len(t, Members{*bob(true), {User: "eve"}}.Rows(), 2)
	})
}

func TestMembers_Keys(t *testing.T) {
	t.Run("the users in their order", func(t *testing.T) {
		assert.Equal(t, []string{"bob", "eve"}, Members{*bob(true), {User: "eve"}}.Keys())
	})
}

func Test_row(t *testing.T) {
	t.Run("a member without a train flag and a former member", func(t *testing.T) {
		assert.Equal(t, []string{"group:team", "eve", "writer", "-", "-", "2023-11-14 22:13"}, row(model.Member{Principal: "group:team", User: "eve", Role: "writer", Gone: 1_700_000_000_000}))
	})
}

func Test_when(t *testing.T) {
	t.Run("a time", func(t *testing.T) {
		assert.Equal(t, "2023-11-14 22:13", when(1_700_000_000_000))
	})
	t.Run("no time", func(t *testing.T) {
		assert.Equal(t, "-", when(0))
	})
}

func TestResource(t *testing.T) {
	t.Run("create, update, delete and list", func(t *testing.T) {
		var verbs []cli.Verb
		for _, cmd := range Resource(cli.New(nil, nil, nil)) {
			assert.Equal(t, "member", cmd.Kind)
			verbs = append(verbs, cmd.Verb)
		}
		assert.Equal(t, []cli.Verb{cli.Create, cli.Update, cli.Delete, cli.List}, verbs)
	})
}

func Test_create(t *testing.T) {
	t.Run("adds the user as a writer who trains by default", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().CreateMember(mock.Anything, mock.MatchedBy(func(m *model.Member) bool {
			return m.Principal == "team" && m.User == "bob" && m.Role == "writer" && *m.Train
		})).Return(bob(true), nil)
		out, _, err := clitest.Run(t, api, Resource, "", "create", "member", "bob", "--principal", "team")
		require.NoError(t, err)
		assert.Contains(t, out, "group:team  bob   reader  true")
	})
	t.Run("--train=false and --role, -o id prints the user", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().CreateMember(mock.Anything, mock.MatchedBy(func(m *model.Member) bool { return m.Role == "reader" && !*m.Train })).Return(bob(false), nil)
		out, _, err := clitest.Run(t, api, Resource, "", "create", "member", "bob", "--principal", "team", "--role", "reader", "--train=false", "-o", "id")
		require.NoError(t, err)
		assert.Equal(t, "bob\n", out)
	})
	t.Run("without --principal the command is refused", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "create", "member", "bob")
		assert.ErrorContains(t, err, "principal")
	})
	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().CreateMember(mock.Anything, mock.Anything).Return(nil, model.ErrExists)
		_, _, err := clitest.Run(t, api, Resource, "", "create", "member", "bob", "--principal", "team")
		assert.ErrorIs(t, err, model.ErrExists)
	})
}

func Test_update(t *testing.T) {
	t.Run("only the role when --train is not given", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().UpdateMember(mock.Anything, &model.Member{Principal: "team", User: "bob", Role: "admin"}).Return(bob(true), nil)
		_, _, err := clitest.Run(t, api, Resource, "", "update", "member", "bob", "--principal", "team", "--role", "admin")
		require.NoError(t, err)
	})
	t.Run("--train=false is passed, -o json prints the member", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().UpdateMember(mock.Anything, mock.MatchedBy(func(m *model.Member) bool { return m.Role == "" && m.Train != nil && !*m.Train })).Return(bob(false), nil)
		out, _, err := clitest.Run(t, api, Resource, "", "update", "member", "bob", "--principal", "team", "--train=false", "-o", "json")
		require.NoError(t, err)
		assert.Contains(t, out, `"train": false`)
	})
	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().UpdateMember(mock.Anything, mock.Anything).Return(nil, model.ErrNotFound)
		_, _, err := clitest.Run(t, api, Resource, "", "update", "member", "carol", "--principal", "team", "--role", "admin")
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
}

func Test_del(t *testing.T) {
	t.Run("removes the user and says so", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().DeleteMember(mock.Anything, "team", "bob").Return(nil)
		out, _, err := clitest.Run(t, api, Resource, "", "delete", "member", "bob", "--principal", "team")
		require.NoError(t, err)
		assert.Equal(t, "deleted member bob\n", out)
	})
	t.Run("the last admin is refused", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().DeleteMember(mock.Anything, "team", "alice").Return(model.ErrInvalid)
		_, _, err := clitest.Run(t, api, Resource, "", "delete", "member", "alice", "--principal", "team")
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
}

func Test_list(t *testing.T) {
	t.Run("the members as a table", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().ListMember(mock.Anything, model.MemberFilter{Principal: "team"}).Return([]model.Member{*bob(true)}, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "list", "member", "--principal", "team")
		require.NoError(t, err)
		assert.Contains(t, out, "PRINCIPAL   USER  ROLE")
	})
	t.Run("-o id prints the users", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().ListMember(mock.Anything, mock.Anything).Return([]model.Member{*bob(true), {User: "eve"}}, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "list", "member", "--principal", "team", "-o", "id")
		require.NoError(t, err)
		assert.Equal(t, "bob\neve\n", out)
	})
	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().ListMember(mock.Anything, mock.Anything).Return(nil, model.ErrNotFound)
		_, _, err := clitest.Run(t, api, Resource, "", "list", "member", "--principal", "nobody")
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
}
