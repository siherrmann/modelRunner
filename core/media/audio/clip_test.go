package audio

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestNewClip(t *testing.T) {
	data := createCustomWAV(8000, 1, 16, 1, []float32{0, 0.5, -0.5})
	t.Run("a wav file", func(t *testing.T) {
		c, err := NewClip(data)
		require.NoError(t, err)
		assert.Equal(t, 8000, c.SampleRate)
		assert.Len(t, c.PCM, 3)
		again, err := NewClip(data)
		require.NoError(t, err)
		assert.Equal(t, c.Hash, again.Hash)
	})
	for name, data := range map[string][]byte{
		"no audio":     []byte("hello"),
		"nothing":      nil,
		"no recording": createCustomWAV(8000, 1, 16, 1, nil),
	} {
		t.Run(name, func(t *testing.T) {
			_, err := NewClip(data)
			assert.ErrorContains(t, err, "audio:")
		})
	}
}

func TestOpenClip(t *testing.T) {
	t.Run("a file", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "a.wav")
		require.NoError(t, os.WriteFile(path, createCustomWAV(16000, 1, 16, 1, []float32{0.1, 0.2}), 0o644))
		c, err := OpenClip(path)
		require.NoError(t, err)
		assert.Len(t, c.PCM, 2)
	})
	t.Run("no file", func(t *testing.T) {
		_, err := OpenClip(filepath.Join(t.TempDir(), "none.wav"))
		assert.ErrorIs(t, err, os.ErrNotExist)
	})
}
