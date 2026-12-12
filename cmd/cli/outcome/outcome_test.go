package outcome

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/cmd/cli/clitest"
	"github.com/siherrmann/modelrunner/model"
)

// rec is the record most cases print.
var rec = model.Outcome{Principal: "group:team", Seq: 3, Time: 1_700_000_000_000, Kind: "tool", Task: "list", Call: "ls", Class: "ok", Judgement: "good"}

func TestOutcome_Columns(t *testing.T) {
	t.Run("the columns of a record", func(t *testing.T) {
		assert.Equal(t, []string{"seq", "time", "kind", "task", "call", "class", "judgement"}, (&Outcome{}).Columns())
	})
}

func TestOutcome_Rows(t *testing.T) {
	t.Run("one row", func(t *testing.T) {
		o := Outcome(rec)
		assert.Equal(t, [][]string{{"3", "2023-11-14 22:13:20", "tool", "list", "ls", "ok", "good"}}, o.Rows())
	})
}

func TestOutcome_Keys(t *testing.T) {
	t.Run("the number of the record", func(t *testing.T) {
		assert.Equal(t, []string{"3"}, (&Outcome{Seq: 3}).Keys())
	})
}

func TestOutcomes_Columns(t *testing.T) {
	t.Run("the columns of a record", func(t *testing.T) {
		assert.Equal(t, (&Outcome{}).Columns(), Outcomes{}.Columns())
	})
}

func TestOutcomes_Rows(t *testing.T) {
	t.Run("a row per record", func(t *testing.T) {
		assert.Len(t, Outcomes{rec, rec}.Rows(), 2)
	})
}

func TestOutcomes_Keys(t *testing.T) {
	t.Run("the numbers in their order", func(t *testing.T) {
		assert.Equal(t, []string{"3", "4"}, Outcomes{rec, {Seq: 4}}.Keys())
	})
}

func Test_row(t *testing.T) {
	t.Run("a record without a time", func(t *testing.T) {
		assert.Equal(t, "-", row(model.Outcome{})[1])
	})
}

func Test_parseVerdict(t *testing.T) {
	t.Run("good", func(t *testing.T) {
		good, err := parseVerdict("Good")
		require.NoError(t, err)
		assert.True(t, good)
	})
	t.Run("bad", func(t *testing.T) {
		good, err := parseVerdict("bad")
		require.NoError(t, err)
		assert.False(t, good)
	})
	t.Run("anything else is invalid", func(t *testing.T) {
		_, err := parseVerdict("meh")
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
}

func TestResource(t *testing.T) {
	t.Run("create, list and judge", func(t *testing.T) {
		var verbs []cli.Verb
		for _, cmd := range Resource(cli.New(nil, nil, nil)) {
			assert.Equal(t, "outcome", cmd.Kind)
			verbs = append(verbs, cmd.Verb)
		}
		assert.Equal(t, []cli.Verb{cli.Create, cli.List, cli.Judge}, verbs)
	})
}

func Test_create(t *testing.T) {
	t.Run("records the call with its exit code and refs", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().CreateOutcome(mock.Anything, mock.MatchedBy(func(o *model.Outcome) bool {
			return o.Principal == "team" && o.Task == "list" && o.Call == "ls" && o.Exit != nil && *o.Exit == 0 && o.Output == "a.go" &&
				len(o.Refs) == 2 && o.Refs[1] == 9 && o.Class == ""
		})).Return(&rec, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "create", "outcome", "--principal", "team", "--task", "list", "--call", "ls", "--exit", "0", "--result", "a.go", "--refs", "4,9")
		require.NoError(t, err)
		assert.Contains(t, out, "3    2023-11-14 22:13:20  tool")
	})
	t.Run("without --exit no exit code is passed, -o id prints the number", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().CreateOutcome(mock.Anything, mock.MatchedBy(func(o *model.Outcome) bool { return o.Exit == nil && o.Class == "ok" })).Return(&rec, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "create", "outcome", "--principal", "team", "--task", "list", "--call", "ls", "--class", "ok", "-o", "id")
		require.NoError(t, err)
		assert.Equal(t, "3\n", out)
	})
	t.Run("without --call the command is refused", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "create", "outcome", "--principal", "team", "--task", "list")
		assert.ErrorContains(t, err, "call")
	})
	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().CreateOutcome(mock.Anything, mock.Anything).Return(nil, model.ErrNotFound)
		_, _, err := clitest.Run(t, api, Resource, "", "create", "outcome", "--principal", "nobody", "--task", "list", "--call", "ls")
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
}

func Test_list(t *testing.T) {
	t.Run("the newest records, -o json", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().ListOutcome(mock.Anything, model.OutcomeFilter{Principal: "team", Limit: 5}).Return([]model.Outcome{rec}, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "list", "outcome", "--principal", "team", "--limit", "5", "-o", "json")
		require.NoError(t, err)
		assert.Contains(t, out, `"judgement": "good"`)
	})
	t.Run("the records as a table", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().ListOutcome(mock.Anything, mock.Anything).Return([]model.Outcome{rec}, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "list", "outcome", "--principal", "team")
		require.NoError(t, err)
		assert.Contains(t, out, "SEQ  TIME")
	})
	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().ListOutcome(mock.Anything, mock.Anything).Return(nil, model.ErrNotFound)
		_, _, err := clitest.Run(t, api, Resource, "", "list", "outcome", "--principal", "nobody")
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
}

func Test_judge(t *testing.T) {
	t.Run("judges the newest record and says so", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().JudgeOutcome(mock.Anything, "team", uint64(0), true).Return(nil)
		out, _, err := clitest.Run(t, api, Resource, "", "judge", "outcome", "team", "--verdict", "good")
		require.NoError(t, err)
		assert.Equal(t, "judged outcome team\n", out)
	})
	t.Run("judges a record by its number as bad", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().JudgeOutcome(mock.Anything, "team", uint64(12), false).Return(nil)
		_, _, err := clitest.Run(t, api, Resource, "", "judge", "outcome", "team", "--seq", "12", "--verdict", "bad")
		require.NoError(t, err)
	})
	t.Run("an unknown verdict is refused before the API", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "judge", "outcome", "team", "--verdict", "meh")
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().JudgeOutcome(mock.Anything, "team", uint64(99), true).Return(model.ErrNotFound)
		_, _, err := clitest.Run(t, api, Resource, "", "judge", "outcome", "team", "--seq", "99", "--verdict", "good")
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
}
