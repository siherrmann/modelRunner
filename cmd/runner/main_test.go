package main

import (
	"os"
	"testing"

	"github.com/stretchr/testify/assert"
)

func Test_main(t *testing.T) {
	t.Run("--help runs the root command and returns", func(t *testing.T) {
		saved := os.Args
		t.Cleanup(func() { os.Args = saved })
		os.Args = []string{"runner", "--help"}
		assert.NotPanics(t, main)
	})
}
