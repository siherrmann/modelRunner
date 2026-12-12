package safetensors

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
)

// synthTensor describes one tensor of a synthetic safetensors buffer.
type synthTensor struct {
	Dtype string
	Shape []uint64
	Raw   []byte
}

// createSyntheticSafetensors builds a valid safetensors byte buffer.
func createSyntheticSafetensors(t *testing.T, tensorData map[string]synthTensor) []byte {
	t.Helper()

	headerMap := make(map[string]any)
	var dataBuffer []byte

	for name, item := range tensorData {
		startOffset := uint64(len(dataBuffer))
		dataBuffer = append(dataBuffer, item.Raw...)
		endOffset := uint64(len(dataBuffer))

		headerMap[name] = SafetensorMeta{
			Dtype:       item.Dtype,
			Shape:       item.Shape,
			DataOffsets: []uint64{startOffset, endOffset},
		}
	}

	headerJSON, err := json.Marshal(headerMap)
	require.NoError(t, err)

	return rawSafetensors(headerJSON, dataBuffer)
}

// rawSafetensors assembles a buffer from an arbitrary header and payload.
func rawSafetensors(headerJSON []byte, payload []byte) []byte {
	headerLen := uint64(len(headerJSON))
	buf := make([]byte, 8+headerLen+uint64(len(payload)))
	binary.LittleEndian.PutUint64(buf[0:8], headerLen)
	copy(buf[8:8+headerLen], headerJSON)
	copy(buf[8+headerLen:], payload)
	return buf
}

// f32Bytes encodes float32 values little-endian.
func f32Bytes(vals ...float32) []byte {
	b := make([]byte, 4*len(vals))
	for i, v := range vals {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(v))
	}
	return b
}

// f32Zeros builds an F32 synthTensor with the given shape and zero data.
func f32Zeros(shape ...uint64) synthTensor {
	n := uint64(1)
	for _, d := range shape {
		n *= d
	}
	return synthTensor{Dtype: "F32", Shape: shape, Raw: make([]byte, n*4)}
}

// writeSafetensorsFile writes a synthetic safetensors file into dir.
func writeSafetensorsFile(t *testing.T, dir, name string, tensors map[string]synthTensor) string {
	t.Helper()
	p := filepath.Join(dir, name)
	require.NoError(t, os.WriteFile(p, createSyntheticSafetensors(t, tensors), 0o644))
	return p
}
