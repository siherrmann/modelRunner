package core

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestParseKVOffload(t *testing.T) {
	t.Run("names in any case", func(t *testing.T) {
		for name, want := range map[string]KVOffload{"": KV_OFFLOAD_NONE, "memory": KV_OFFLOAD_NONE, " RAM ": KV_OFFLOAD_RAM, "Disk": KV_OFFLOAD_DISK} {
			got, err := ParseKVOffload(name)
			require.NoError(t, err)
			assert.Equal(t, want, got, name)
		}
	})
	t.Run("an unknown name is an error", func(t *testing.T) {
		_, err := ParseKVOffload("tape")
		assert.ErrorContains(t, err, `unknown KV offload "tape"`)
	})
}

func TestKVOffload_String(t *testing.T) {
	t.Run("reads back", func(t *testing.T) {
		for _, k := range []KVOffload{KV_OFFLOAD_NONE, KV_OFFLOAD_RAM, KV_OFFLOAD_DISK} {
			got, err := ParseKVOffload(k.String())
			require.NoError(t, err)
			assert.Equal(t, k, got)
		}
	})
}
