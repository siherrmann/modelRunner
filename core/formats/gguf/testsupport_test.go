package gguf

import (
	"bytes"
	"encoding/binary"
	"math"
	"testing"

	"github.com/stretchr/testify/require"
)

// syntheticTensor describes one tensor of a synthetic GGUF file.
type syntheticTensor struct {
	Name string
	Dims []uint64
	Type uint32
	Data []byte
}

// writeGGUFString appends a GGUF string (uint64 length + bytes).
func writeGGUFString(buf *bytes.Buffer, s string) {
	_ = binary.Write(buf, binary.LittleEndian, uint64(len(s)))
	buf.WriteString(s)
}

// f32Bytes encodes float32 values little endian.
func f32Bytes(vals ...float32) []byte {
	out := make([]byte, 4*len(vals))
	for i, v := range vals {
		binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(v))
	}
	return out
}

// f16Bytes encodes raw half precision bit patterns little endian.
func f16Bytes(vals ...uint16) []byte {
	out := make([]byte, 2*len(vals))
	for i, v := range vals {
		binary.LittleEndian.PutUint16(out[i*2:], v)
	}
	return out
}

// createSyntheticGGUF builds a complete in-memory GGUF v3 file.
func createSyntheticGGUF(t *testing.T, meta map[string]any, tensors []syntheticTensor) []byte {
	t.Helper()

	headerBuf := new(bytes.Buffer)

	_ = binary.Write(headerBuf, binary.LittleEndian, uint32(0x46554747))
	_ = binary.Write(headerBuf, binary.LittleEndian, uint32(3))
	_ = binary.Write(headerBuf, binary.LittleEndian, uint64(len(tensors)))
	_ = binary.Write(headerBuf, binary.LittleEndian, uint64(len(meta)))

	for k, v := range meta {
		writeGGUFString(headerBuf, k)
		switch val := v.(type) {
		case uint8:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(0))
			_ = headerBuf.WriteByte(val)
		case int8:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(1))
			_ = headerBuf.WriteByte(byte(val))
		case uint16:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(2))
			_ = binary.Write(headerBuf, binary.LittleEndian, val)
		case int16:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(3))
			_ = binary.Write(headerBuf, binary.LittleEndian, val)
		case uint32:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(4))
			_ = binary.Write(headerBuf, binary.LittleEndian, val)
		case int32:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(5))
			_ = binary.Write(headerBuf, binary.LittleEndian, val)
		case float32:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(6))
			_ = binary.Write(headerBuf, binary.LittleEndian, val)
		case bool:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(7))
			var b byte
			if val {
				b = 1
			}
			_ = headerBuf.WriteByte(b)
		case string:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(8))
			writeGGUFString(headerBuf, val)
		case []bool:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(9))
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(7))
			_ = binary.Write(headerBuf, binary.LittleEndian, uint64(len(val)))
			for _, x := range val {
				var b byte
				if x {
					b = 1
				}
				_ = headerBuf.WriteByte(b)
			}
		case []string:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(9))
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(8))
			_ = binary.Write(headerBuf, binary.LittleEndian, uint64(len(val)))
			for _, s := range val {
				writeGGUFString(headerBuf, s)
			}
		case []float32:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(9))
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(6))
			_ = binary.Write(headerBuf, binary.LittleEndian, uint64(len(val)))
			for _, f := range val {
				_ = binary.Write(headerBuf, binary.LittleEndian, f)
			}
		case []int64:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(9))
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(11))
			_ = binary.Write(headerBuf, binary.LittleEndian, uint64(len(val)))
			for _, x := range val {
				_ = binary.Write(headerBuf, binary.LittleEndian, x)
			}
		case []uint32:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(9))
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(4))
			_ = binary.Write(headerBuf, binary.LittleEndian, uint64(len(val)))
			for _, u := range val {
				_ = binary.Write(headerBuf, binary.LittleEndian, u)
			}
		case []int32:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(9))
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(5))
			_ = binary.Write(headerBuf, binary.LittleEndian, uint64(len(val)))
			for _, u := range val {
				_ = binary.Write(headerBuf, binary.LittleEndian, u)
			}
		case uint64:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(10))
			_ = binary.Write(headerBuf, binary.LittleEndian, val)
		case int64:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(11))
			_ = binary.Write(headerBuf, binary.LittleEndian, val)
		case float64:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(12))
			_ = binary.Write(headerBuf, binary.LittleEndian, val)
		default:
			require.Failf(t, "unsupported synthetic metadata type", "%T", v)
		}
	}

	var tensorOffset uint64
	var tensorDataBuf bytes.Buffer
	for _, tInfo := range tensors {
		writeGGUFString(headerBuf, tInfo.Name)
		_ = binary.Write(headerBuf, binary.LittleEndian, uint32(len(tInfo.Dims)))
		for _, d := range tInfo.Dims {
			_ = binary.Write(headerBuf, binary.LittleEndian, d)
		}
		_ = binary.Write(headerBuf, binary.LittleEndian, tInfo.Type)
		_ = binary.Write(headerBuf, binary.LittleEndian, tensorOffset)

		tensorDataBuf.Write(tInfo.Data)
		tensorOffset += uint64(len(tInfo.Data))
	}

	headerBytes := headerBuf.Bytes()
	alignment := 32
	padding := (alignment - (len(headerBytes) % alignment)) % alignment
	headerBytes = append(headerBytes, make([]byte, padding)...)

	return append(headerBytes, tensorDataBuf.Bytes()...)
}

// parseSynthetic builds and parses a synthetic file, closing it at test end.
func parseSynthetic(t *testing.T, meta map[string]any, tensors []syntheticTensor) *Reader {
	t.Helper()
	r, err := ParseBytes(createSyntheticGGUF(t, meta, tensors))
	require.NoError(t, err)
	t.Cleanup(func() { _ = r.Close() })
	return r
}

// sampleGGUF builds a file with many metadata kinds and tensor formats.
func sampleGGUF(t *testing.T) []byte {
	t.Helper()
	q40 := make([]byte, 18)
	binary.LittleEndian.PutUint16(q40[0:2], 0x3C00)
	q80 := make([]byte, 34)
	binary.LittleEndian.PutUint16(q80[0:2], 0x3C00)
	q4k := make([]byte, 144)
	binary.LittleEndian.PutUint16(q4k[0:2], 0x3C00)
	q6k := make([]byte, 210)
	binary.LittleEndian.PutUint16(q6k[208:210], 0x3C00)

	meta := map[string]any{
		"general.architecture":                   "llama",
		"llama.context_length":                   uint32(4096),
		"llama.attention.layer_norm_rms_epsilon": float32(1e-5),
		"general.alignment":                      uint64(32),
		"general.is_test":                        true,
		"tokenizer.ggml.tokens":                  []string{"<unk>", "<s>", "</s>"},
		"llama.rope.dimension_sections":          []float32{1.0, 2.0},
		"test.u8":                                uint8(8),
		"test.i8":                                int8(8),
		"test.u16":                               uint16(16),
		"test.i16":                               int16(16),
		"test.i32":                               int32(32),
		"test.i64":                               int64(64),
		"test.f64":                               float64(3.14159),
	}
	tensors := []syntheticTensor{
		{Name: "token_embd.weight", Dims: []uint64{4}, Type: 0, Data: f32Bytes(1, 2, 3, 4)},
		{Name: "blk.0.attn_q.weight", Dims: []uint64{4}, Type: 1, Data: f16Bytes(0x3C00, 0x4000, 0x4200, 0x4400)},
		{Name: "blk.0.attn_k.weight", Dims: []uint64{32}, Type: 2, Data: q40},
		{Name: "blk.0.attn_v.weight", Dims: []uint64{32}, Type: 8, Data: q80},
		{Name: "blk.0.ffn_gate.weight", Dims: []uint64{256}, Type: 12, Data: q4k},
		{Name: "blk.0.ffn_up.weight", Dims: []uint64{256}, Type: 14, Data: q6k},
	}
	return createSyntheticGGUF(t, meta, tensors)
}
