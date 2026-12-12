package tokenrows

import (
	"os"
	"path/filepath"
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core/knowledge"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/modalities/llm/llmtest"
	"github.com/stretchr/testify/require"
)

// FLINT_TAP is the tap layer used on the toy checkpoint (4 layers).
const FLINT_TAP = 2

func newCPU(t *testing.T) *gpuer.Gpuer {
	t.Helper()
	g, err := gpuer.New(gpuer.PLATFORM_CPU)
	require.NoError(t, err)
	t.Cleanup(func() { _ = g.Close() })
	return g
}

func newTinyRunner(t *testing.T) *llm.ModelRunner {
	t.Helper()
	tok := &text.BPETokenizer{}
	require.NoError(t, tok.InitFromGGUF([]string{"<unk>", "<s>", "</s>", "<a>", "<b>"}, make([]float32, 5), map[string]int32{"<unk>": 0, "<s>": 1, "</s>": 2}, "llama"))
	return &llm.ModelRunner{Gpuer: newCPU(t), Tokenizer: tok}
}

func newModelFile(t *testing.T, size int) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "tiny.gguf")
	require.NoError(t, os.WriteFile(p, make([]byte, size), 0o644))
	return p
}

func newTinyReader(t *testing.T, o ReaderOptions) *Reader {
	t.Helper()
	r, err := NewReader(newTinyRunner(t), newModelFile(t, 10), o)
	require.NoError(t, err)
	return r
}

// newFlintRunner loads the toy checkpoint of the llm tests (a few KiB, CPU platform) and returns the runner and its file; the runner is closed at the end of the test.
func newFlintRunner(t *testing.T) (*llm.ModelRunner, string) {
	t.Helper()
	path, _ := llmtest.WriteTinyFlintGGUF(t, 5)
	mr, err := knowledge.OpenRunner(path, "cpu", 64<<20)
	require.NoError(t, err)
	t.Cleanup(func() { _ = mr.Close() })
	return mr, path
}

// newFlintReader is a Reader on the toy checkpoint at FLINT_TAP.
func newFlintReader(t *testing.T, o ReaderOptions) *Reader {
	t.Helper()
	mr, path := newFlintRunner(t)
	o.Layer = FLINT_TAP
	r, err := NewReader(mr, path, o)
	require.NoError(t, err)
	return r
}

// hostCopy copies the device rows to the host and frees them.
func hostCopy(t *testing.T, mr *llm.ModelRunner, rows *Rows) []float32 {
	t.Helper()
	host := make([]float32, len(rows.Tokens)*rows.D)
	require.NoError(t, mr.Gpuer.Driver.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&host[0])), len(host)*4), rows.X))
	require.NoError(t, mr.Gpuer.Driver.Free(rows.X))
	return host
}
