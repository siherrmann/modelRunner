package commands

import (
	"bytes"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/cmd/cli"
)

func TestAll(t *testing.T) {
	t.Run("the commands build one tree", func(t *testing.T) {
		c := cli.New(nil, &bytes.Buffer{}, &bytes.Buffer{})
		_, err := cli.NewRoot(c, All(c))
		require.NoError(t, err)
	})
	t.Run("every resource has its commands under its verbs", func(t *testing.T) {
		c := cli.New(nil, &bytes.Buffer{}, &bytes.Buffer{})
		root, err := cli.NewRoot(c, All(c))
		require.NoError(t, err)
		for _, path := range [][]string{
			{"get", "model"}, {"count", "token"}, {"create", "completion"}, {"bench", "completion"},
			{"create", "image"}, {"create", "speech"}, {"list", "voice"}, {"create", "embedding"},
			{"create", "extraction"}, {"create", "adapter"}, {"create", "predictor"},
			{"list", "principal"}, {"create", "checkpoint"}, {"evaluate", "memory"}, {"chat"},
		} {
			cmd, _, err := root.Find(path)
			require.NoError(t, err, strings.Join(path, " "))
			assert.Equal(t, path[len(path)-1], strings.Fields(cmd.Use)[0])
		}
	})
}
