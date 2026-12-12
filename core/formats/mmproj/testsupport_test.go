package mmproj

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/stretchr/testify/require"
)

// metaKV is one GGUF metadata entry in the in-memory test file builder.
type metaKV struct {
	key   string
	typ   uint32
	value any
}

func mStr(k, v string) metaKV            { return metaKV{k, 8, v} }
func mU32(k string, v uint32) metaKV     { return metaKV{k, 4, v} }
func mBool(k string, v bool) metaKV      { return metaKV{k, 7, v} }
func mF32(k string, v float32) metaKV    { return metaKV{k, 6, v} }
func mF32s(k string, v []float32) metaKV { return metaKV{k, 9, v} }

// tensorKV is one F32 tensor in the in-memory test file builder.
type tensorKV struct {
	name string
	dims []uint64
	data []float32
}

func wStr(b *bytes.Buffer, s string) {
	_ = binary.Write(b, binary.LittleEndian, uint64(len(s)))
	b.WriteString(s)
}

// buildGGUF assembles a tiny, valid GGUF v3 file (F32 tensors only).
func buildGGUF(metas []metaKV, tensors []tensorKV) []byte {
	var b bytes.Buffer
	le := binary.LittleEndian
	_ = binary.Write(&b, le, uint32(0x46554747))
	_ = binary.Write(&b, le, uint32(3))
	_ = binary.Write(&b, le, uint64(len(tensors)))
	_ = binary.Write(&b, le, uint64(len(metas)))
	for _, m := range metas {
		wStr(&b, m.key)
		_ = binary.Write(&b, le, m.typ)
		switch v := m.value.(type) {
		case string:
			wStr(&b, v)
		case uint32:
			_ = binary.Write(&b, le, v)
		case float32:
			_ = binary.Write(&b, le, math.Float32bits(v))
		case bool:
			if v {
				b.WriteByte(1)
			} else {
				b.WriteByte(0)
			}
		case []float32:
			_ = binary.Write(&b, le, uint32(6))
			_ = binary.Write(&b, le, uint64(len(v)))
			for _, f := range v {
				_ = binary.Write(&b, le, math.Float32bits(f))
			}
		}
	}
	offset := uint64(0)
	for _, t := range tensors {
		wStr(&b, t.name)
		_ = binary.Write(&b, le, uint32(len(t.dims)))
		for _, d := range t.dims {
			_ = binary.Write(&b, le, d)
		}
		_ = binary.Write(&b, le, uint32(0))
		_ = binary.Write(&b, le, offset)
		size := uint64(len(t.data) * 4)
		offset += (size + 31) &^ 31
	}
	for b.Len()%32 != 0 {
		b.WriteByte(0)
	}
	for _, t := range tensors {
		start := b.Len()
		for _, f := range t.data {
			_ = binary.Write(&b, le, math.Float32bits(f))
		}
		for (b.Len()-start)%32 != 0 {
			b.WriteByte(0)
		}
	}
	return b.Bytes()
}

func parseTestGGUF(t *testing.T, metas []metaKV, tensors []tensorKV) *gguf.Reader {
	t.Helper()
	r, err := gguf.ParseBytes(buildGGUF(metas, tensors))
	require.NoError(t, err)
	return r
}

func writeTestGGUF(t *testing.T, metas []metaKV, tensors []tensorKV) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "mmproj.gguf")
	require.NoError(t, os.WriteFile(p, buildGGUF(metas, tensors), 0o644))
	return p
}

// f32t builds a 1-D tensor with n sequential values starting at base.
func f32t(name string, n int, base float32) tensorKV {
	d := make([]float32, n)
	for i := range d {
		d[i] = base + float32(i)
	}
	return tensorKV{name: name, dims: []uint64{uint64(n)}, data: d}
}

// visionMetas is a minimal valid vision-only mmproj metadata set.
func visionMetas() []metaKV {
	return []metaKV{
		mStr("general.architecture", "clip"),
		mBool("clip.has_vision_encoder", true),
		mStr("clip.vision.projector_type", "gemma4v"),
		mU32("clip.vision.embedding_length", 768),
		mU32("clip.vision.block_count", 2),
		mU32("clip.vision.attention.head_count", 12),
		mU32("clip.vision.feed_forward_length", 3072),
		mU32("clip.vision.projection_dim", 2560),
		mF32("clip.vision.attention.layer_norm_epsilon", 1e-6),
		mU32("clip.vision.patch_size", 16),
		mU32("clip.vision.image_size", 224),
		mF32s("clip.vision.image_mean", []float32{0.5, 0.5, 0.5}),
		mF32s("clip.vision.image_std", []float32{0.25, 0.25, 0.25}),
	}
}
