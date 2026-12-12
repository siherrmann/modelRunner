package rollback

import (
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/cmd/cli/clitest"
	"github.com/siherrmann/modelrunner/model"
)

// done is the rollback most cases print.
var done = model.Rollback{ID: "rb1", Principal: "group:team", Contributor: "bob", Removed: 2, Tokens: 64, Reason: "spam"}

func TestRollback_Columns(t *testing.T) {
	t.Run("the columns of a rollback", func(t *testing.T) {
		assert.Equal(t, []string{"id", "principal", "to", "removed", "tokens", "user", "reason"}, (&Rollback{}).Columns())
	})
}

func TestRollback_Rows(t *testing.T) {
	t.Run("one row", func(t *testing.T) {
		r := Rollback(done)
		assert.Equal(t, [][]string{{"rb1", "group:team", "bob", "2", "64", "", "spam"}}, r.Rows())
	})
}

func TestRollback_Keys(t *testing.T) {
	t.Run("the id", func(t *testing.T) {
		r := Rollback(done)
		assert.Equal(t, []string{"rb1"}, r.Keys())
	})
	t.Run("a dry run has none", func(t *testing.T) {
		assert.Nil(t, (&Rollback{DryRun: true}).Keys())
	})
}

func TestRollbacks_Columns(t *testing.T) {
	t.Run("the columns of a rollback", func(t *testing.T) {
		assert.Equal(t, (&Rollback{}).Columns(), Rollbacks{}.Columns())
	})
}

func TestRollbacks_Rows(t *testing.T) {
	t.Run("a row per rollback", func(t *testing.T) {
		assert.Len(t, Rollbacks{done, done}.Rows(), 2)
	})
}

func TestRollbacks_Keys(t *testing.T) {
	t.Run("the ids in their order", func(t *testing.T) {
		assert.Equal(t, []string{"rb1", "rb2"}, Rollbacks{done, {ID: "rb2"}}.Keys())
	})
}

func Test_row(t *testing.T) {
	t.Run("a dry run", func(t *testing.T) {
		assert.Equal(t, "(dry run)", row(model.Rollback{DryRun: true})[0])
	})
}

func Test_target(t *testing.T) {
	epoch := uint64(7)
	at := time.Date(2026, 12, 1, 9, 0, 0, 0, time.UTC)
	for _, tc := range []struct {
		name string
		r    model.Rollback
		want string
	}{
		{"an epoch", model.Rollback{ToEpoch: &epoch}, "epoch 7"},
		{"a time", model.Rollback{ToTime: at}, "2026-12-01T09:00:00Z"},
		{"a contributor since a time", model.Rollback{Contributor: "bob", Since: at}, "bob since 2026-12-01T09:00:00Z"},
		{"a contributor", model.Rollback{Contributor: "bob"}, "bob"},
		{"nothing", model.Rollback{}, "-"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, target(tc.r))
		})
	}
}

func Test_parseWhen(t *testing.T) {
	now := time.Date(2026, 12, 6, 12, 0, 0, 0, time.UTC)
	for _, tc := range []struct {
		name, in string
		want     time.Time
	}{
		{"a duration is relative to now", "-2h", now.Add(-2 * time.Hour)},
		{"RFC 3339", "2026-12-01T09:00:00Z", time.Date(2026, 12, 1, 9, 0, 0, 0, time.UTC)},
		{"a local date and time with seconds", "2026-12-01 09:00:30", time.Date(2026, 12, 1, 9, 0, 30, 0, time.Local)},
		{"a local date and time", "2026-12-01 09:00", time.Date(2026, 12, 1, 9, 0, 0, 0, time.Local)},
		{"a local date", "2026-12-01", time.Date(2026, 12, 1, 0, 0, 0, 0, time.Local)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := parseWhen(tc.in, now)
			require.NoError(t, err)
			assert.True(t, tc.want.Equal(got), "got %v", got)
		})
	}
	t.Run("anything else is invalid", func(t *testing.T) {
		_, err := parseWhen("yesterday", now)
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
}

func TestResource(t *testing.T) {
	t.Run("create, list and resume", func(t *testing.T) {
		var verbs []cli.Verb
		for _, cmd := range Resource(cli.New(nil, nil, nil)) {
			assert.Equal(t, "rollback", cmd.Kind)
			verbs = append(verbs, cmd.Verb)
		}
		assert.Equal(t, []cli.Verb{cli.Create, cli.List, cli.Resume}, verbs)
	})
}

func Test_create(t *testing.T) {
	t.Run("a contributor rollback since a time", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().CreateRollback(mock.Anything, mock.MatchedBy(func(r *model.Rollback) bool {
			return r.Principal == "team" && r.Contributor == "bob" && r.Reason == "spam" && r.ToEpoch == nil &&
				r.Since.Equal(time.Date(2026, 12, 1, 9, 0, 0, 0, time.UTC)) && r.ToTime.IsZero()
		})).Return(&done, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "create", "rollback", "team", "--contributor", "bob", "--since", "2026-12-01T09:00:00Z", "--reason", "spam")
		require.NoError(t, err)
		assert.Contains(t, out, "rb1  group:team  bob")
	})
	t.Run("--to-epoch 0 is an epoch, -o json prints the rollback", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().CreateRollback(mock.Anything, mock.MatchedBy(func(r *model.Rollback) bool {
			return r.ToEpoch != nil && *r.ToEpoch == 0 && r.DryRun && r.User == "alice"
		})).Return(&model.Rollback{Principal: "team", DryRun: true, Removed: 4}, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "create", "rollback", "team", "--to-epoch", "0", "--dry-run", "--user", "alice", "-o", "json")
		require.NoError(t, err)
		assert.Contains(t, out, `"removed": 4`)
	})
	t.Run("a relative --to-time, -o id prints the id", func(t *testing.T) {
		api := clitest.NewAPI(t)
		before := time.Now()
		api.EXPECT().CreateRollback(mock.Anything, mock.MatchedBy(func(r *model.Rollback) bool {
			return r.ToTime.Before(before.Add(-time.Hour)) && r.ToTime.After(before.Add(-3*time.Hour))
		})).Return(&done, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "create", "rollback", "team", "--to-time", "-2h", "-o", "id")
		require.NoError(t, err)
		assert.Equal(t, "rb1\n", out)
	})
	t.Run("a time that cannot be read is refused before the API", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "create", "rollback", "team", "--since", "yesterday", "--contributor", "bob")
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().CreateRollback(mock.Anything, mock.Anything).Return(nil, model.ErrNotFound)
		_, _, err := clitest.Run(t, api, Resource, "", "create", "rollback", "nobody", "--contributor", "bob")
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
}

func Test_list(t *testing.T) {
	t.Run("the rollbacks as a table", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().ListRollback(mock.Anything, model.RollbackFilter{Principal: "team"}).Return([]model.Rollback{done}, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "list", "rollback", "--principal", "team")
		require.NoError(t, err)
		assert.Equal(t, "ID   PRINCIPAL   TO   REMOVED  TOKENS  USER  REASON\nrb1  group:team  bob  2        64            spam\n", out)
	})
	t.Run("-o id prints the ids", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().ListRollback(mock.Anything, mock.Anything).Return([]model.Rollback{done}, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "list", "rollback", "--principal", "team", "-o", "id")
		require.NoError(t, err)
		assert.Equal(t, "rb1\n", out)
	})
	t.Run("without --principal the command is refused", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "list", "rollback")
		assert.ErrorContains(t, err, "principal")
	})
	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().ListRollback(mock.Anything, mock.Anything).Return(nil, model.ErrNotFound)
		_, _, err := clitest.Run(t, api, Resource, "", "list", "rollback", "--principal", "nobody")
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
}

func Test_resume(t *testing.T) {
	t.Run("finishes the interrupted rollbacks and says so", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().ResumeRollback(mock.Anything).Return(nil)
		out, _, err := clitest.Run(t, api, Resource, "", "resume", "rollback")
		require.NoError(t, err)
		assert.Equal(t, "resumed rollback\n", out)
	})
	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().ResumeRollback(mock.Anything).Return(model.ErrNotFound)
		_, _, err := clitest.Run(t, api, Resource, "", "resume", "rollback")
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
}
