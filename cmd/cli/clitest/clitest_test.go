package clitest

import (
	"context"
	"testing"

	"github.com/spf13/pflag"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/model"
)

func TestNewAPI(t *testing.T) {
	t.Run("the mock may be closed", func(t *testing.T) {
		assert.NoError(t, NewAPI(t).Close(context.Background()))
	})
}

func TestRun(t *testing.T) {
	t.Run("runs the command on the mock and returns what it printed", func(t *testing.T) {
		api := NewAPI(t)
		api.EXPECT().CountToken(context.Background(), "m", "hi").Return(2, nil)
		var path string
		resource := func(*cli.CLI) []cli.Command {
			return []cli.Command{{
				Verb: cli.Count, Kind: "token",
				Flags: func(f *pflag.FlagSet) { cli.ModelFlags(f, &model.Model{}); f.StringVar(&path, "text", "", "") },
				Run: func(ctx context.Context, c *cli.CLI, key string) (any, error) {
					a, err := c.API(ctx)
					require.NoError(t, err)
					return a.CountToken(ctx, "m", path)
				},
			}}
		}
		out, errOut, err := Run(t, api, resource, "", "count", "token", "--model", "m.gguf", "--text", "hi")
		require.NoError(t, err)
		assert.Equal(t, "2\n", out)
		assert.Empty(t, errOut)
	})
}
