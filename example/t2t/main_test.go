package main

import (
	"os"
	"os/exec"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// Test_main drives main in a subprocess (re-executing the test binary) so
// that os.Exit/log.Fatal paths can be asserted without a model or a GPU.
func Test_main(t *testing.T) {
	if os.Getenv("T2T_MAIN_HELPER") == "1" {
		// Helper mode: args after "--" are passed to main.
		os.Args = append([]string{"t2t"}, helperArgs()...)
		main()
		return
	}

	run := func(t *testing.T, args ...string) (string, error) {
		t.Helper()
		cmd := exec.Command(os.Args[0], "-test.run=^Test_main$", "--")
		cmd.Args = append(cmd.Args, args...)
		cmd.Env = append(os.Environ(), "T2T_MAIN_HELPER=1")
		out, err := cmd.CombinedOutput()
		return string(out), err
	}

	t.Run("no args prints usage and exits 1", func(t *testing.T) {
		out, err := run(t)
		var exitErr *exec.ExitError
		require.ErrorAs(t, err, &exitErr)
		assert.Equal(t, 1, exitErr.ExitCode())
		assert.Contains(t, out, "usage:")
	})

	t.Run("only model arg prints usage and exits 1", func(t *testing.T) {
		out, err := run(t, "model.gguf")
		var exitErr *exec.ExitError
		require.ErrorAs(t, err, &exitErr)
		assert.Equal(t, 1, exitErr.ExitCode())
		assert.Contains(t, out, "usage:")
	})

	t.Run("a missing model file fails at create model", func(t *testing.T) {
		out, err := run(t, "does-not-exist.gguf", "hi")
		var exitErr *exec.ExitError
		require.ErrorAs(t, err, &exitErr)
		assert.NotEqual(t, 0, exitErr.ExitCode())
		assert.Contains(t, out, "create model")
	})
}

func helperArgs() []string {
	for i, a := range os.Args {
		if a == "--" {
			return os.Args[i+1:]
		}
	}
	return nil
}
