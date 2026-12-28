// Package weightstest builds small GGUF images for tests: a minimal GGUF v3
// writer plus a fixture that quantizes a random llama-family model into one.
package weightstest

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"sort"
	"testing"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/training/arch"
)

// KV is one metadata entry; Typ is 4 (uint32), 5 (int32), 6 (float32), 7 (bool), 8 (string) or 9 (array: Val is []bool, []int32 or
// []string).
type KV struct {
	Key string
	Typ uint32
	Val any
}

// Tensor is one tensor record; Dims are fastest-varying first, as GGUF stores them.
type Tensor struct {
	Name string
	Dims []uint64
	Typ  uint32
	Data []byte
}

func wstr(b *bytes.Buffer, s string) {
	_ = binary.Write(b, binary.LittleEndian, uint64(len(s)))
	b.WriteString(s)
}

func warr(b *bytes.Buffer, elem uint32, n int) {
	_ = binary.Write(b, binary.LittleEndian, elem)
	_ = binary.Write(b, binary.LittleEndian, intconv.To[uint64](n))
}

func boolByte(v bool) uint8 {
	if v {
		return 1
	}
	return 0
}

// WriteGGUF serialises a GGUF v3 image.
func WriteGGUF(kvs []KV, ts []Tensor) []byte {
	var b bytes.Buffer
	b.WriteString("GGUF")
	_ = binary.Write(&b, binary.LittleEndian, uint32(3))
	_ = binary.Write(&b, binary.LittleEndian, uint64(len(ts)))
	_ = binary.Write(&b, binary.LittleEndian, uint64(len(kvs)))
	for _, e := range kvs {
		wstr(&b, e.Key)
		_ = binary.Write(&b, binary.LittleEndian, e.Typ)
		switch v := e.Val.(type) {
		case string:
			wstr(&b, v)
		case bool:
			_ = binary.Write(&b, binary.LittleEndian, boolByte(v))
		case []bool:
			warr(&b, 7, len(v))
			for _, x := range v {
				_ = binary.Write(&b, binary.LittleEndian, boolByte(x))
			}
		case []int32:
			warr(&b, 5, len(v))
			_ = binary.Write(&b, binary.LittleEndian, v)
		case []string:
			warr(&b, 8, len(v))
			for _, x := range v {
				wstr(&b, x)
			}
		default:
			_ = binary.Write(&b, binary.LittleEndian, e.Val)
		}
	}
	var off uint64
	for _, t := range ts {
		wstr(&b, t.Name)
		_ = binary.Write(&b, binary.LittleEndian, intconv.To[uint32](len(t.Dims)))
		for _, d := range t.Dims {
			_ = binary.Write(&b, binary.LittleEndian, d)
		}
		_ = binary.Write(&b, binary.LittleEndian, t.Typ)
		_ = binary.Write(&b, binary.LittleEndian, off)
		off += (uint64(len(t.Data)) + 31) &^ 31
	}
	for b.Len()%32 != 0 {
		b.WriteByte(0)
	}
	for _, t := range ts {
		b.Write(t.Data)
		for b.Len()%32 != 0 {
			b.WriteByte(0)
		}
	}
	return b.Bytes()
}

func f32bytes(f []float32) []byte {
	b := make([]byte, 4*len(f))
	for i, v := range f {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(v))
	}
	return b
}

func bytesF32(b []byte) []float32 {
	f := make([]float32, len(b)/4)
	for i := range f {
		f[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return f
}

// Quant describes a quantization the fixture can use.
type Quant struct {
	Name   string
	Type   uint32 // ggml type
	Enc    func(src, dst []byte) error
	Dec    func(src, dst []byte) error
	Size   func(n int) int64
	Hidden int // a hidden size satisfying the block size
}

// Quants are the encodings with both an encoder and a decoder available.
var Quants = []Quant{
	{"q8_0", 8, formats.QuantizeF32ToQ8_0Bytes, formats.DequantizeQ8_0ToF32Bytes, formats.Q8_0BytesForElemCount, 32},
	{"q4_k", 12, formats.QuantizeF32ToQ4_KBytes, formats.DequantizeQ4_KToF32Bytes, formats.Q4_KBytesForElemCount, 256},
}

// Meta is checkpoint metadata for tests: int (stored as uint32), float64 (float32), string, bool, []bool, []int (int32) and []string
// values.
type Meta map[string]any

// KVs converts the metadata to GGUF entries, sorted by key.
func (m Meta) KVs() []KV {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var kvs []KV
	for _, k := range keys {
		switch v := m[k].(type) {
		case int:
			kvs = append(kvs, KV{k, 4, intconv.To[uint32](v)})
		case float64:
			kvs = append(kvs, KV{k, 6, float32(v)})
		case string:
			kvs = append(kvs, KV{k, 8, v})
		case bool:
			kvs = append(kvs, KV{k, 7, v})
		case []bool:
			kvs = append(kvs, KV{k, 9, v})
		case []int:
			iv := make([]int32, len(v))
			for i, x := range v {
				iv[i] = intconv.To[int32](x)
			}
			kvs = append(kvs, KV{k, 9, iv})
		case []string:
			kvs = append(kvs, KV{k, 9, v})
		default:
			panic(fmt.Sprintf("weightstest: unsupported metadata value %T for %s", v, k))
		}
	}
	return kvs
}

// Spec writes the metadata into a GGUF image, parses it like a real checkpoint (formats/gguf: the model description and the Hadamard
// folding) and resolves the architecture preset with vocab embedding rows.
func Spec(t testing.TB, m Meta, vocab int) (arch.Spec, error) {
	t.Helper()
	r, err := gguf.ParseBytes(WriteGGUF(m.KVs(), nil))
	if err != nil {
		t.Fatal(err)
	}
	h, err := r.Hadamard()
	if err != nil {
		return arch.Spec{}, err
	}
	return arch.FromConfig(gguf.NewGGUFExtractor(r).GetModelConfig(), h, vocab)
}

// Fixture builds a random llama-family model, quantizes every matrix into a
// GGUF image, and rewrites the reference model matrices to the dequantized
// values, so the reference and a model loaded from the image hold identical
// numbers.
func Fixture(t testing.TB, q Quant, seed int64) (ref *arch.Model, spec arch.Spec, image []byte) {
	t.Helper()
	meta := Meta{
		"general.architecture":                   "llama",
		"llama.block_count":                      2,
		"llama.embedding_length":                 q.Hidden,
		"llama.feed_forward_length":              2 * q.Hidden,
		"llama.attention.head_count":             4,
		"llama.attention.head_count_kv":          2,
		"llama.attention.layer_norm_rms_epsilon": 1e-5,
		"llama.rope.freq_base":                   10000.0,
	}
	spec, err := Spec(t, meta, 32)
	if err != nil {
		t.Fatal(err)
	}
	ref, err = arch.Build(spec, &arch.Random{Seed: seed, Std: 0.3, Noise: 0.1})
	if err != nil {
		t.Fatal(err)
	}
	var ts []Tensor
	for _, p := range ref.Graph.Params() {
		if len(p.W.Shape) == 2 {
			n := len(p.W.Data)
			dst := make([]byte, q.Size(n))
			if err := q.Enc(f32bytes(p.W.Data), dst); err != nil {
				t.Fatal(err)
			}
			back := make([]byte, 4*n)
			if err := q.Dec(dst, back); err != nil {
				t.Fatal(err)
			}
			copy(p.W.Data, bytesF32(back))
			ts = append(ts, Tensor{p.Name, []uint64{intconv.To[uint64](p.W.Shape[1]), intconv.To[uint64](p.W.Shape[0])}, q.Type, dst})
		} else {
			ts = append(ts, Tensor{p.Name, []uint64{intconv.To[uint64](p.W.Shape[0])}, 0, f32bytes(p.W.Data)})
		}
	}
	return ref, spec, WriteGGUF(meta.KVs(), ts)
}
