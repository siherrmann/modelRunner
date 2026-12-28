package audio

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"

	"github.com/siherrmann/gpuer/core/intconv"
)

// WAVHeader holds parsed parameters from a RIFF WAV file.
type WAVHeader struct {
	AudioFormat   uint16
	NumChannels   uint16
	SampleRate    uint32
	ByteRate      uint32
	BlockAlign    uint16
	BitsPerSample uint16
	DataSize      uint32
}

// ReadWAVFile decodes a WAV file to mono float32 at the FILE sample rate (no
// resampling; a consumer that needs another rate resamples on the device with
// Resample).
func ReadWAVFile(path string) ([]float32, int, error) {
	f, err := os.Open(path) // #nosec G304 -- the caller names the file
	if err != nil {
		return nil, 0, fmt.Errorf("failed to open WAV file %s: %w", path, err)
	}
	defer f.Close()

	return DecodeWAVNative(f)
}

// readChunk reads the size bytes of a chunk, with the errors of io.ReadFull. The size comes from the file, so memory grows with what is really there.
func readChunk(r io.Reader, size uint32) ([]byte, error) {
	b, err := io.ReadAll(io.LimitReader(r, int64(size)))
	switch {
	case err != nil:
		return b, err
	case size > 0 && len(b) == 0:
		return b, io.EOF
	case len(b) < int(size):
		return b, io.ErrUnexpectedEOF
	}
	return b, nil
}

// DecodeWAVNative decodes a RIFF WAV stream to mono float32 at the FILE sample
// rate (no resampling), so a consumer can resample on the device.
func DecodeWAVNative(r io.Reader) ([]float32, int, error) {
	var chunkID [4]byte
	if _, err := io.ReadFull(r, chunkID[:]); err != nil {
		return nil, 0, fmt.Errorf("failed to read RIFF header: %w", err)
	}
	if string(chunkID[:]) != "RIFF" {
		return nil, 0, fmt.Errorf("invalid WAV file: expected RIFF header, got %q", string(chunkID[:]))
	}

	var chunkSize uint32
	if err := binary.Read(r, binary.LittleEndian, &chunkSize); err != nil {
		return nil, 0, fmt.Errorf("failed to read RIFF size: %w", err)
	}

	var format [4]byte
	if _, err := io.ReadFull(r, format[:]); err != nil {
		return nil, 0, fmt.Errorf("failed to read format: %w", err)
	}
	if string(format[:]) != "WAVE" {
		return nil, 0, fmt.Errorf("invalid WAV file: expected WAVE format, got %q", string(format[:]))
	}

	var header WAVHeader
	var rawPCM []byte

	for {
		var subchunkID [4]byte
		var subchunkSize uint32
		if _, err := io.ReadFull(r, subchunkID[:]); err != nil {
			if err == io.EOF && len(rawPCM) > 0 {
				break
			}
			if len(rawPCM) > 0 {
				break
			}
			return nil, 0, fmt.Errorf("error reading subchunk header: %w", err)
		}
		if err := binary.Read(r, binary.LittleEndian, &subchunkSize); err != nil {
			return nil, 0, fmt.Errorf("failed to read subchunk size: %w", err)
		}

		id := string(subchunkID[:])
		if id == "fmt " {
			buf, err := readChunk(r, subchunkSize)
			if err != nil {
				return nil, 0, fmt.Errorf("failed to read fmt chunk: %w", err)
			}
			if len(buf) < 16 {
				return nil, 0, fmt.Errorf("fmt chunk too short: %d bytes, need at least 16", len(buf))
			}
			header.AudioFormat = binary.LittleEndian.Uint16(buf[0:2])
			header.NumChannels = binary.LittleEndian.Uint16(buf[2:4])
			header.SampleRate = binary.LittleEndian.Uint32(buf[4:8])
			header.ByteRate = binary.LittleEndian.Uint32(buf[8:12])
			header.BlockAlign = binary.LittleEndian.Uint16(buf[12:14])
			header.BitsPerSample = binary.LittleEndian.Uint16(buf[14:16])
		} else if id == "data" {
			var err error
			if rawPCM, err = readChunk(r, subchunkSize); err != nil && err != io.ErrUnexpectedEOF {
				return nil, 0, fmt.Errorf("failed to read PCM data chunk: %w", err)
			}
			header.DataSize = subchunkSize
			break
		} else {
			if _, err := io.CopyN(io.Discard, r, int64(subchunkSize)); err != nil {
				break
			}
		}
		if subchunkSize%2 == 1 { // chunks are padded to an even length
			if _, err := io.CopyN(io.Discard, r, 1); err != nil {
				return nil, 0, fmt.Errorf("failed to skip the pad byte of chunk %q: %w", id, err)
			}
		}
	}

	if header.NumChannels == 0 {
		header.NumChannels = 1
	}
	if header.SampleRate == 0 {
		header.SampleRate = 16000
	}
	if header.BitsPerSample == 0 {
		header.BitsPerSample = 16
	}

	numChannels := int(header.NumChannels)
	bitsPerSample := int(header.BitsPerSample)
	switch bitsPerSample {
	case 8, 16, 24, 32:
	default:
		return nil, 0, fmt.Errorf("audio: %d bits per sample are not supported", bitsPerSample)
	}
	bytesPerSample := bitsPerSample / 8

	totalSamples := len(rawPCM) / (bytesPerSample * numChannels)
	pcmMono := make([]float32, totalSamples)

	for i := 0; i < totalSamples; i++ {
		var sample float32 = 0
		for ch := 0; ch < numChannels; ch++ {
			offset := (i*numChannels + ch) * bytesPerSample
			if offset+bytesPerSample > len(rawPCM) {
				break
			}

			switch bitsPerSample {
			case 16:
				val := int16(binary.LittleEndian.Uint16(rawPCM[offset : offset+2]))
				sample += float32(val) / 32768.0
			case 24:
				b := rawPCM[offset : offset+3]
				sample += float32(int32(b[0])|int32(b[1])<<8|int32(intconv.Wrap[int8](b[2]))<<16) / 8388608.0
			case 32:
				bits := binary.LittleEndian.Uint32(rawPCM[offset : offset+4])
				if header.AudioFormat == 3 {
					sample += math.Float32frombits(bits)
				} else {
					val := int32(bits)
					sample += float32(val) / 2147483648.0
				}
			case 8:
				val := int(rawPCM[offset]) - 128
				sample += float32(val) / 128.0
			}
		}
		pcmMono[i] = sample / float32(numChannels)
	}

	return pcmMono, int(header.SampleRate), nil
}

// TODO: add comment
func WriteWAV(w io.Writer, pcm []float32, sampleRate, channels int) error {
	if channels <= 0 {
		channels = 1
	}
	if sampleRate <= 0 {
		return fmt.Errorf("audio: sample rate %d is not valid", sampleRate)
	}

	const bitsPerSample = 16
	blockAlign := channels * bitsPerSample / 8
	byteRate := sampleRate * blockAlign
	dataBytes := len(pcm) * bitsPerSample / 8

	hdr := new(bytes.Buffer)
	hdr.WriteString("RIFF")
	_ = binary.Write(hdr, binary.LittleEndian, intconv.To[uint32](36+dataBytes))
	hdr.WriteString("WAVE")
	hdr.WriteString("fmt ")
	_ = binary.Write(hdr, binary.LittleEndian, uint32(16))
	_ = binary.Write(hdr, binary.LittleEndian, uint16(1))
	_ = binary.Write(hdr, binary.LittleEndian, uint16(channels))
	_ = binary.Write(hdr, binary.LittleEndian, intconv.To[uint32](sampleRate))
	_ = binary.Write(hdr, binary.LittleEndian, intconv.To[uint32](byteRate))
	_ = binary.Write(hdr, binary.LittleEndian, uint16(blockAlign))
	_ = binary.Write(hdr, binary.LittleEndian, uint16(bitsPerSample))
	hdr.WriteString("data")
	_ = binary.Write(hdr, binary.LittleEndian, intconv.To[uint32](dataBytes))
	if _, err := w.Write(hdr.Bytes()); err != nil {
		return fmt.Errorf("audio: writing WAV header: %w", err)
	}

	buf := make([]byte, 2*len(pcm))
	for i, v := range pcm {
		if v > 1 {
			v = 1
		} else if v < -1 {
			v = -1
		}
		binary.LittleEndian.PutUint16(buf[i*2:], uint16(int16(v*32767)))
	}
	if _, err := w.Write(buf); err != nil {
		return fmt.Errorf("audio: writing WAV samples: %w", err)
	}
	return nil
}
