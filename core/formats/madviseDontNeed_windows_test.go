//go:build windows

package formats

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestAdviseDontNeed(t *testing.T) {
	t.Run("always a no-op on Windows", func(t *testing.T) {
		assert.NoError(t, AdviseDontNeed(nil))
		assert.NoError(t, AdviseDontNeed([]byte("some mapped bytes")))
	})
}
