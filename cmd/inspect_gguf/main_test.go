package main

import (
	"bytes"
	"encoding/binary"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func ggufString(buf *bytes.Buffer, s string) {
	_ = binary.Write(buf, binary.LittleEndian, uint64(len(s)))
	buf.WriteString(s)
}

// testTensor describes one tensor info entry written by buildGGUF.
type testTensor struct {
	name   string
	dims   []uint64
	typ    uint32
	offset uint64
}

// buildGGUF writes a minimal GGUF v3 file with string metadata and optional tensor infos.
func buildGGUF(t *testing.T, meta [][2]string, tensors ...testTensor) string {
	t.Helper()
	var buf bytes.Buffer
	buf.WriteString("GGUF")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(3))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(len(tensors)))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(len(meta)))
	for _, kv := range meta {
		ggufString(&buf, kv[0])
		_ = binary.Write(&buf, binary.LittleEndian, uint32(8))
		ggufString(&buf, kv[1])
	}
	for _, ti := range tensors {
		ggufString(&buf, ti.name)
		_ = binary.Write(&buf, binary.LittleEndian, uint32(len(ti.dims)))
		for _, d := range ti.dims {
			_ = binary.Write(&buf, binary.LittleEndian, d)
		}
		_ = binary.Write(&buf, binary.LittleEndian, ti.typ)
		_ = binary.Write(&buf, binary.LittleEndian, ti.offset)
	}
	if pad := buf.Len() % 32; pad != 0 {
		buf.Write(make([]byte, 32-pad))
	}
	buf.Write(make([]byte, 256))
	p := filepath.Join(t.TempDir(), "m.gguf")
	require.NoError(t, os.WriteFile(p, buf.Bytes(), 0o644))
	return p
}

// runMain runs main with the given args and returns captured stdout.
func runMain(t *testing.T, args ...string) string {
	t.Helper()
	oldArgs, oldOut := os.Args, os.Stdout
	r, w, err := os.Pipe()
	require.NoError(t, err)
	os.Args = append([]string{"inspect_gguf"}, args...)
	os.Stdout = w
	defer func() { os.Args, os.Stdout = oldArgs, oldOut }()
	func() {
		defer func() { _ = recover() }()
		main()
	}()
	require.NoError(t, w.Close())
	out, err := io.ReadAll(r)
	require.NoError(t, err)
	return string(out)
}

func Test_main(t *testing.T) {
	t.Run("prints sorted metadata and tensor total", func(t *testing.T) {
		p := buildGGUF(t, [][2]string{{"b.key", "two"}, {"a.key", "one"}})
		out := runMain(t, p)
		assert.Contains(t, out, "=== METADATA ===")
		assert.Contains(t, out, "=== TENSORS ===")
		assert.Contains(t, out, "a.key = one")
		assert.Contains(t, out, "b.key = two")
		assert.Less(t, strings.Index(out, "a.key"), strings.Index(out, "b.key"))
		assert.Contains(t, out, "total tensors: 0")
	})

	t.Run("lists tensors sorted with dims and type", func(t *testing.T) {
		p := buildGGUF(t, [][2]string{{"k", "v"}},
			testTensor{name: "z.weight", dims: []uint64{4, 2}, typ: 0, offset: 0},
			testTensor{name: "a.weight", dims: []uint64{8}, typ: 0, offset: 64},
		)
		out := runMain(t, p)
		ia, iz := strings.Index(out, "a.weight"), strings.Index(out, "z.weight")
		require.GreaterOrEqual(t, ia, 0)
		require.GreaterOrEqual(t, iz, 0)
		assert.Less(t, ia, iz)
		assert.Contains(t, out, "dims=[8] type=0")
		assert.Contains(t, out, "dims=[4 2] type=0")
		assert.Contains(t, out, "total tensors: 2")
	})

	t.Run("truncates long values", func(t *testing.T) {
		p := buildGGUF(t, [][2]string{{"long", strings.Repeat("x", 300)}})
		out := runMain(t, p)
		assert.Contains(t, out, strings.Repeat("x", 150)+"...(truncated)")
		assert.NotContains(t, out, strings.Repeat("x", 151))
	})

	t.Run("missing file panics", func(t *testing.T) {
		oldArgs := os.Args
		defer func() { os.Args = oldArgs }()
		os.Args = []string{"inspect_gguf", filepath.Join(t.TempDir(), "nope.gguf")}
		assert.Panics(t, main)
	})

	t.Run("invalid file panics", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "bad.gguf")
		require.NoError(t, os.WriteFile(p, bytes.Repeat([]byte{1}, 64), 0o644))
		oldArgs := os.Args
		defer func() { os.Args = oldArgs }()
		os.Args = []string{"inspect_gguf", p}
		assert.Panics(t, main)
	})
}
