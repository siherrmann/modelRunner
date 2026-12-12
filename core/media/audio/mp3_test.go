package audio

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const mp3Fixture = "testdata/speech_snippet.mp3"

func TestDecodeMP3(t *testing.T) {
	data, err := os.ReadFile(mp3Fixture)
	require.NoError(t, err)

	t.Run("decodes a real MP3 snippet at its native rate", func(t *testing.T) {
		pcm, rate, err := DecodeAudio(data)
		require.NoError(t, err)
		assert.Greater(t, rate, 0)
		require.NotEmpty(t, pcm)
		var peak float32
		for _, v := range pcm {
			require.LessOrEqual(t, v, float32(1.0))
			require.GreaterOrEqual(t, v, float32(-1.0))
			if v > peak {
				peak = v
			}
		}
		assert.Greater(t, peak, float32(0.001), "decoded audio is not silent")
	})

	t.Run("garbage is rejected", func(t *testing.T) {
		_, _, err := DecodeMP3(bytes.NewReader([]byte("definitely not an mp3 stream, long enough to read")))
		assert.Error(t, err)
	})
}

func TestIsMP3(t *testing.T) {
	assert.True(t, isMP3([]byte("ID3\x04\x00")))
	assert.True(t, isMP3([]byte{0xFF, 0xFB, 0x90}))
	assert.False(t, isMP3([]byte("RIFF")))
	assert.False(t, isMP3(nil))
}

func TestDecodeAudio(t *testing.T) {
	t.Run("WAV by magic bytes at native rate", func(t *testing.T) {
		wav := createCustomWAV(8000, 1, 16, 1, []float32{0, 0.5, -0.5, 0.25})
		pcm, rate, err := DecodeAudio(wav)
		require.NoError(t, err)
		assert.Equal(t, 8000, rate)
		assert.Len(t, pcm, 4)
	})

	t.Run("MP3 by magic bytes", func(t *testing.T) {
		data, err := os.ReadFile(mp3Fixture)
		require.NoError(t, err)
		pcm, _, err := DecodeAudio(data)
		require.NoError(t, err)
		assert.NotEmpty(t, pcm)
	})

	t.Run("unknown format", func(t *testing.T) {
		_, _, err := DecodeAudio([]byte("OggS...."))
		assert.ErrorContains(t, err, "unsupported audio format")
	})
}

func TestReadAudioFile(t *testing.T) {
	t.Run("mp3 regardless of extension", func(t *testing.T) {
		data, err := os.ReadFile(mp3Fixture)
		require.NoError(t, err)
		p := filepath.Join(t.TempDir(), "clip.bin")
		require.NoError(t, os.WriteFile(p, data, 0644))
		pcm, rate, err := ReadAudioFile(p)
		require.NoError(t, err)
		assert.NotEmpty(t, pcm)
		assert.Greater(t, rate, 0)
	})

	t.Run("missing file", func(t *testing.T) {
		_, _, err := ReadAudioFile(filepath.Join(t.TempDir(), "nope.mp3"))
		assert.ErrorIs(t, err, os.ErrNotExist)
	})
}
