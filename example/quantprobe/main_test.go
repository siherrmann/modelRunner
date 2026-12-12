package main

import (
	"bytes"
	"encoding/binary"
	"io"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type ggufTensor struct {
	name string
	dims []uint64
	typ  uint32
}

func ggufStr(b *bytes.Buffer, s string) {
	_ = binary.Write(b, binary.LittleEndian, uint64(len(s)))
	b.WriteString(s)
}

// buildGGUF writes a minimal valid GGUF v3 file with the given uint32 metadata and tensors.
func buildGGUF(t *testing.T, meta map[string]uint32, tensors []ggufTensor) string {
	t.Helper()
	var b bytes.Buffer
	b.WriteString("GGUF")
	_ = binary.Write(&b, binary.LittleEndian, uint32(3))
	_ = binary.Write(&b, binary.LittleEndian, uint64(len(tensors)))
	_ = binary.Write(&b, binary.LittleEndian, uint64(len(meta)))
	for k, v := range meta {
		ggufStr(&b, k)
		_ = binary.Write(&b, binary.LittleEndian, uint32(4))
		_ = binary.Write(&b, binary.LittleEndian, v)
	}
	for _, ti := range tensors {
		ggufStr(&b, ti.name)
		_ = binary.Write(&b, binary.LittleEndian, uint32(len(ti.dims)))
		for _, d := range ti.dims {
			_ = binary.Write(&b, binary.LittleEndian, d)
		}
		_ = binary.Write(&b, binary.LittleEndian, ti.typ)
		_ = binary.Write(&b, binary.LittleEndian, uint64(0))
	}
	for b.Len()%32 != 0 {
		b.WriteByte(0)
	}
	b.Write(make([]byte, 4096))

	dir, err := os.MkdirTemp("", "quantprobe")
	require.NoError(t, err)
	t.Cleanup(func() { _ = os.RemoveAll(dir) })
	path := filepath.Join(dir, "probe.gguf")
	require.NoError(t, os.WriteFile(path, b.Bytes(), 0o644))
	return path
}

// runMain executes main() with the given args and returns captured stdout.
func runMain(t *testing.T, args ...string) string {
	t.Helper()
	oldArgs, oldOut := os.Args, os.Stdout
	rd, wr, err := os.Pipe()
	require.NoError(t, err)
	os.Args = append([]string{"quantprobe"}, args...)
	os.Stdout = wr
	defer func() { os.Args, os.Stdout = oldArgs, oldOut }()

	main()

	require.NoError(t, wr.Close())
	os.Stdout = oldOut
	out, err := io.ReadAll(rd)
	require.NoError(t, err)
	return string(out)
}

func Test_main(t *testing.T) {
	t.Run("missing argument prints usage instead of panicking", func(t *testing.T) {
		var out string
		require.NotPanics(t, func() { out = runMain(t) })
		assert.Contains(t, out, "usage:")
	})

	t.Run("closes the gguf file so it can be removed", func(t *testing.T) {
		p := buildGGUF(t, nil, []ggufTensor{{"x", []uint64{2}, 0}})
		_ = runMain(t, p)
		assert.NoError(t, os.Remove(p))
	})

	t.Run("Q4_1 and BF16 sizes are counted correctly", func(t *testing.T) {
		p := buildGGUF(t, nil, []ggufTensor{
			{"bf", []uint64{1024}, 30},
			{"q41", []uint64{1024}, 3},
		})
		out := runMain(t, p)
		assert.Regexp(t, `BF16[ ]+1[ ]+0[.]000[ ]+76[.]2%`, out)
		assert.Regexp(t, `Q4_1[ ]+1[ ]+0[.]000[ ]+23[.]8%`, out)
	})

	t.Run("missing file reports parse error", func(t *testing.T) {
		out := runMain(t, filepath.Join(t.TempDir(), "does-not-exist.gguf"))
		assert.Contains(t, out, "parse:")
		assert.NotContains(t, out, "TOTAL")
	})

	t.Run("invalid magic reports parse error", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "bad.gguf")
		require.NoError(t, os.WriteFile(p, bytes.Repeat([]byte{0x42}, 64), 0o644))
		out := runMain(t, p)
		assert.Contains(t, out, "parse:")
	})

	t.Run("summarizes tensors by type", func(t *testing.T) {
		p := buildGGUF(t, map[string]uint32{
			"qwen3next.block_count":     4,
			"qwen3next.ssm.conv_kernel": 4,
			"other.key":                 1,
		}, []ggufTensor{
			{"a.weight", []uint64{4, 4}, 0},
			{"b.weight", []uint64{64}, 8},
			{"c.weight", []uint64{256}, 12},
		})
		out := runMain(t, p)
		assert.Contains(t, out, "largest tensors:")
		assert.Contains(t, out, "F32")
		assert.Contains(t, out, "Q8_0")
		assert.Contains(t, out, "Q4_K")
		assert.Contains(t, out, "TOTAL")
		assert.Contains(t, out, "qwen3next.block_count")
		assert.Contains(t, out, "qwen3next.ssm.conv_kernel")
		assert.NotContains(t, out, "other.key")
		assert.Contains(t, out, "b.weight")
	})

	t.Run("lists ssm and expert metadata", func(t *testing.T) {
		p := buildGGUF(t, map[string]uint32{"llama.expert_count": 8}, []ggufTensor{{"x", []uint64{2}, 0}})
		out := runMain(t, p)
		assert.Contains(t, out, "llama.expert_count")
		assert.Contains(t, out, "TOTAL")
	})

	t.Run("unknown tensor type name falls back to tN", func(t *testing.T) {
		p := buildGGUF(t, nil, []ggufTensor{{"q", []uint64{256}, 10}})
		out := runMain(t, p)
		assert.Contains(t, out, "t10")
	})
}

func Test_tensorBytes(t *testing.T) {
	tests := []struct {
		name string
		typ  uint32
		n    int64
		want int64
	}{
		{"F32", 0, 64, 256},
		{"F16", 1, 64, 128},
		{"Q4_0", 2, 64, 36},
		{"Q4_1", 3, 64, 40},
		{"Q5_0", 6, 64, 44},
		{"Q5_1", 7, 64, 48},
		{"Q8_0", 8, 64, 68},
		{"Q2_K", 10, 256, 84},
		{"Q3_K", 11, 256, 110},
		{"Q4_K", 12, 256, 144},
		{"Q5_K", 13, 256, 176},
		{"Q6_K", 14, 256, 210},
		{"BF16", 30, 64, 128},
		{"unknown falls back to one byte per element", 99, 64, 64},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, tensorBytes(tc.typ, tc.n))
		})
	}
}
