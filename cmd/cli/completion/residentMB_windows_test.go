//go:build windows

package completion

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func Test_residentMB(t *testing.T) {
	t.Run("the working set of a running process is positive", func(t *testing.T) {
		assert.Positive(t, residentMB())
	})
}
