package audio

import (
	"bytes"
	"encoding/binary"
	"io"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestReadWAVFile(t *testing.T) {
	t.Run("reads a standard 16-bit PCM file", func(t *testing.T) {
		wavData := createCustomWAV(16000, 1, 16, 1, []float32{0.0, 0.5, -0.5, 0.8})
		filePath := filepath.Join(t.TempDir(), "test.wav")
		require.NoError(t, os.WriteFile(filePath, wavData, 0644))

		pcm, sr, err := ReadWAVFile(filePath)
		require.NoError(t, err)
		assert.Equal(t, 16000, sr)
		require.Len(t, pcm, 4)
		assert.InDelta(t, 0.5, pcm[1], 0.05)
		assert.InDelta(t, -0.5, pcm[2], 0.05)
	})

	t.Run("missing file returns an error mentioning the path", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "missing.wav")
		_, _, err := ReadWAVFile(p)
		require.Error(t, err)
		assert.ErrorContains(t, err, "missing.wav")
		assert.ErrorIs(t, err, os.ErrNotExist)
	})

	t.Run("invalid file content returns a decode error", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "bad.wav")
		require.NoError(t, os.WriteFile(p, []byte("this is not a wav file"), 0644))
		_, _, err := ReadWAVFile(p)
		assert.ErrorContains(t, err, "RIFF")
	})
}

func Test_readChunk(t *testing.T) {
	t.Run("reads the chunk and leaves the rest", func(t *testing.T) {
		r := bytes.NewReader([]byte("abcd"))
		b, err := readChunk(r, 3)
		require.NoError(t, err)
		assert.Equal(t, []byte("abc"), b)
		assert.Equal(t, 1, r.Len())
	})

	t.Run("a size beyond the file reserves only what is there", func(t *testing.T) {
		b, err := readChunk(bytes.NewReader([]byte("ab")), math.MaxUint32)
		assert.ErrorIs(t, err, io.ErrUnexpectedEOF)
		assert.Equal(t, []byte("ab"), b)
		assert.Less(t, cap(b), 1<<16)
	})

	t.Run("a chunk without any byte is EOF, an empty one is not", func(t *testing.T) {
		_, err := readChunk(bytes.NewReader(nil), 4)
		assert.ErrorIs(t, err, io.EOF)
		_, err = readChunk(bytes.NewReader(nil), 0)
		assert.NoError(t, err)
	})
}

func TestDecodeWAVNative(t *testing.T) {
	samples := []float32{0.0, 0.5, -0.5, 0.8}

	t.Run("8-bit, 16-bit, 24-bit, 32-bit int and 32-bit float PCM", func(t *testing.T) {
		cases := []struct {
			name   string
			bits   uint16
			format uint16
			delta  float64
		}{
			{"8-bit", 8, 1, 0.02},
			{"16-bit", 16, 1, 0.001},
			{"24-bit", 24, 1, 0.0001},
			{"32-bit int", 32, 1, 0.0001},
			{"32-bit float", 32, 3, 0.0001},
		}
		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				pcm, sr, err := DecodeWAVNative(bytes.NewReader(createCustomWAV(16000, 1, c.bits, c.format, samples)))
				require.NoError(t, err)
				assert.Equal(t, 16000, sr)
				require.Len(t, pcm, len(samples))
				for i := range samples {
					assert.InDelta(t, samples[i], pcm[i], c.delta)
				}
			})
		}
	})

	t.Run("an odd chunk before the samples is skipped with its pad byte", func(t *testing.T) {
		plain := createCustomWAV(16000, 1, 16, 1, samples)
		want, _, err := DecodeWAVNative(bytes.NewReader(plain))
		require.NoError(t, err)
		const riffHeader = 12
		wav := append([]byte(nil), plain[:riffHeader]...)
		wav = append(wav, 'L', 'I', 'S', 'T', 3, 0, 0, 0, 'a', 'b', 'c', 0)
		wav = append(wav, plain[riffHeader:]...)
		got, _, err := DecodeWAVNative(bytes.NewReader(wav))
		require.NoError(t, err)
		assert.Equal(t, want, got)
	})

	t.Run("an unknown sample size is an error, not silence", func(t *testing.T) {
		_, _, err := DecodeWAVNative(bytes.NewReader(createCustomWAV(16000, 1, 12, 1, nil)))
		assert.ErrorContains(t, err, "12 bits per sample")
	})

	t.Run("stereo is averaged to mono", func(t *testing.T) {
		wav := createCustomWAV(16000, 2, 16, 1, []float32{0.5, -0.5, 0.25, 0.75})
		pcm, _, err := DecodeWAVNative(bytes.NewReader(wav))
		require.NoError(t, err)
		require.Len(t, pcm, 2)
		assert.InDelta(t, 0.0, pcm[0], 0.001)
		assert.InDelta(t, 0.5, pcm[1], 0.001)
	})

	t.Run("unknown chunks before data are skipped", func(t *testing.T) {
		base := createCustomWAV(16000, 1, 16, 1, []float32{0.5, -0.5})
		var buf bytes.Buffer
		buf.Write(base[:36]) // RIFF + WAVE + fmt chunk
		buf.WriteString("LIST")
		binary.Write(&buf, binary.LittleEndian, uint32(4))
		buf.WriteString("abcd")
		buf.Write(base[36:]) // data chunk
		pcm, _, err := DecodeWAVNative(&buf)
		require.NoError(t, err)
		require.Len(t, pcm, 2)
		assert.InDelta(t, 0.5, pcm[0], 0.001)
	})

	t.Run("truncated data chunk yields the available samples", func(t *testing.T) {
		wav := createCustomWAV(16000, 1, 16, 1, []float32{0.1, 0.2, 0.3, 0.4})
		pcm, _, err := DecodeWAVNative(bytes.NewReader(wav[:len(wav)-4]))
		require.NoError(t, err)
		assert.InDeltaSlice(t, []float32{0.1, 0.2}, pcm, 0.001, "no silence for what is missing")
	})

	t.Run("empty data chunk yields no samples", func(t *testing.T) {
		pcm, sr, err := DecodeWAVNative(bytes.NewReader(createCustomWAV(16000, 1, 16, 1, nil)))
		require.NoError(t, err)
		assert.Equal(t, 16000, sr)
		assert.Empty(t, pcm)
	})

	t.Run("header errors", func(t *testing.T) {
		wav := createCustomWAV(16000, 1, 16, 1, samples)
		cases := []struct {
			name string
			data []byte
			msg  string
		}{
			{"empty input", nil, "RIFF header"},
			{"not RIFF", []byte("NOT_RIFF_DATA_HEADER"), "expected RIFF"},
			{"missing size", []byte("RIFF\x04"), "RIFF size"},
			{"missing format", []byte("RIFF\x04\x00\x00\x00"), "format"},
			{"not WAVE", []byte("RIFF\x04\x00\x00\x00NOTW"), "expected WAVE"},
			{"no chunks at all", wav[:12], "subchunk header"},
			{"truncated chunk size", wav[:14], "subchunk header"},
			{"truncated fmt chunk", wav[:20], "fmt chunk"},
		}
		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				_, _, err := DecodeWAVNative(bytes.NewReader(c.data))
				assert.ErrorContains(t, err, c.msg)
			})
		}
	})

	t.Run("fmt chunk shorter than 16 bytes does not panic", func(t *testing.T) {
		var buf bytes.Buffer
		buf.WriteString("RIFF\x24\x00\x00\x00WAVEfmt ")
		binary.Write(&buf, binary.LittleEndian, uint32(4))
		buf.Write([]byte{1, 0, 1, 0})
		buf.WriteString("data")
		binary.Write(&buf, binary.LittleEndian, uint32(2))
		buf.Write([]byte{0, 0})
		data := buf.Bytes()
		_, _, err := DecodeWAVNative(bytes.NewReader(data))
		assert.Error(t, err)
	})

	t.Run("keeps the file sample rate", func(t *testing.T) {
		wav := createCustomWAV(44100, 1, 16, 1, make([]float32, 4410))
		pcm, rate, err := DecodeWAVNative(bytes.NewReader(wav))
		require.NoError(t, err)
		assert.Equal(t, 44100, rate)
		assert.Len(t, pcm, 4410)
	})
}

func TestWriteWAV(t *testing.T) {
	t.Run("writes a canonical header", func(t *testing.T) {
		var buf bytes.Buffer
		require.NoError(t, WriteWAV(&buf, []float32{0, 0.5, -0.5}, 16000, 1))
		b := buf.Bytes()
		require.Len(t, b, 44+6)
		assert.Equal(t, "RIFF", string(b[0:4]))
		assert.Equal(t, uint32(36+6), binary.LittleEndian.Uint32(b[4:8]))
		assert.Equal(t, "WAVE", string(b[8:12]))
		assert.Equal(t, "fmt ", string(b[12:16]))
		assert.Equal(t, uint16(1), binary.LittleEndian.Uint16(b[20:22]))
		assert.Equal(t, uint16(1), binary.LittleEndian.Uint16(b[22:24]))
		assert.Equal(t, uint32(16000), binary.LittleEndian.Uint32(b[24:28]))
		assert.Equal(t, uint32(32000), binary.LittleEndian.Uint32(b[28:32]))
		assert.Equal(t, uint16(2), binary.LittleEndian.Uint16(b[32:34]))
		assert.Equal(t, uint16(16), binary.LittleEndian.Uint16(b[34:36]))
		assert.Equal(t, "data", string(b[36:40]))
		assert.Equal(t, uint32(6), binary.LittleEndian.Uint32(b[40:44]))
	})

	t.Run("round trips through DecodeWAVNative", func(t *testing.T) {
		in := []float32{0, 0.25, -0.25, 0.9, -0.9}
		var buf bytes.Buffer
		require.NoError(t, WriteWAV(&buf, in, 16000, 1))
		out, sr, err := DecodeWAVNative(&buf)
		require.NoError(t, err)
		assert.Equal(t, 16000, sr)
		require.Len(t, out, len(in))
		for i := range in {
			assert.InDelta(t, in[i], out[i], 1e-4)
		}
	})

	t.Run("clamps out-of-range samples", func(t *testing.T) {
		var buf bytes.Buffer
		require.NoError(t, WriteWAV(&buf, []float32{2, -3}, 16000, 1))
		out, _, err := DecodeWAVNative(&buf)
		require.NoError(t, err)
		require.Len(t, out, 2)
		assert.InDelta(t, 1.0, out[0], 1e-3)
		assert.InDelta(t, -1.0, out[1], 1e-3)
	})

	t.Run("non-positive channels default to mono", func(t *testing.T) {
		var buf bytes.Buffer
		require.NoError(t, WriteWAV(&buf, []float32{0.1}, 8000, 0))
		assert.Equal(t, uint16(1), binary.LittleEndian.Uint16(buf.Bytes()[22:24]))
	})

	t.Run("stereo header fields", func(t *testing.T) {
		var buf bytes.Buffer
		require.NoError(t, WriteWAV(&buf, []float32{0.1, 0.2}, 8000, 2))
		b := buf.Bytes()
		assert.Equal(t, uint16(2), binary.LittleEndian.Uint16(b[22:24]))
		assert.Equal(t, uint32(32000), binary.LittleEndian.Uint32(b[28:32]))
		assert.Equal(t, uint16(4), binary.LittleEndian.Uint16(b[32:34]))
	})

	t.Run("empty pcm writes a header only", func(t *testing.T) {
		var buf bytes.Buffer
		require.NoError(t, WriteWAV(&buf, nil, 16000, 1))
		assert.Equal(t, 44, buf.Len())
	})

	t.Run("invalid sample rate is rejected", func(t *testing.T) {
		var buf bytes.Buffer
		for _, sr := range []int{0, -1} {
			assert.ErrorContains(t, WriteWAV(&buf, []float32{0}, sr, 1), "sample rate")
		}
		assert.Zero(t, buf.Len())
	})

	t.Run("writer failures are wrapped", func(t *testing.T) {
		err := WriteWAV(&failingWriter{failOn: 1}, []float32{0}, 16000, 1)
		assert.ErrorContains(t, err, "writing WAV header")
		err = WriteWAV(&failingWriter{failOn: 2}, []float32{0}, 16000, 1)
		assert.ErrorContains(t, err, "writing WAV samples")
	})
}
