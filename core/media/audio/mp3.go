package audio

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"os"

	"github.com/hajimehoshi/go-mp3"
)

// DecodeMP3 decodes an MP3 stream to mono float32 at the FILE sample rate (no
// resampling). The codec decode (entropy decoding, IMDCT, synthesis filterbank)
// is container/codec I/O performed by the pure-Go go-mp3 decoder, not model
// math; the model-side sample rate conversion happens on the device. The
// decoder yields interleaved 16-bit stereo, which is averaged to mono like the
// WAV path.
func DecodeMP3(r io.Reader) ([]float32, int, error) {
	dec, err := mp3.NewDecoder(r)
	if err != nil {
		return nil, 0, fmt.Errorf("failed to open MP3 stream: %w", err)
	}
	raw, err := io.ReadAll(dec)
	if err != nil {
		return nil, 0, fmt.Errorf("failed to decode MP3 stream: %w", err)
	}
	const frameBytes = 4 // 2 channels x int16
	n := len(raw) / frameBytes
	pcm := make([]float32, n)
	for i := 0; i < n; i++ {
		l := int16(binary.LittleEndian.Uint16(raw[i*frameBytes:]))
		rt := int16(binary.LittleEndian.Uint16(raw[i*frameBytes+2:]))
		pcm[i] = (float32(l) + float32(rt)) / (2 * 32768.0)
	}
	return pcm, dec.SampleRate(), nil
}

// isMP3 reports whether head looks like an MP3 stream: an ID3v2 tag or an MPEG
// audio frame sync (11 set bits).
func isMP3(head []byte) bool {
	if len(head) >= 3 && string(head[:3]) == "ID3" {
		return true
	}
	return len(head) >= 2 && head[0] == 0xFF && head[1]&0xE0 == 0xE0
}

// DecodeAudio decodes a WAV or MP3 stream (detected by magic bytes) to mono
// float32 at the stream native sample rate, without resampling.
func DecodeAudio(data []byte) ([]float32, int, error) {
	switch {
	case len(data) >= 4 && string(data[:4]) == "RIFF":
		return DecodeWAVNative(bytes.NewReader(data))
	case isMP3(data):
		return DecodeMP3(bytes.NewReader(data))
	default:
		return nil, 0, fmt.Errorf("unsupported audio format (expected WAV or MP3)")
	}
}

// ReadAudioFile loads a WAV or MP3 file (detected by content, so the extension
// does not matter) as mono float32 at the file native sample rate. This is the
// single audio-file loading boundary of the CLI and the media pipelines; a
// consumer that needs 16 kHz resamples on the device.
func ReadAudioFile(path string) ([]float32, int, error) {
	data, err := os.ReadFile(path) // #nosec G304 -- the caller names the file
	if err != nil {
		return nil, 0, fmt.Errorf("failed to open audio file %s: %w", path, err)
	}
	pcm, rate, err := DecodeAudio(data)
	if err != nil {
		return nil, 0, fmt.Errorf("failed to decode audio file %s: %w", path, err)
	}
	return pcm, rate, nil
}
