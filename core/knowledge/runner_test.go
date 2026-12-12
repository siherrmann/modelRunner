package knowledge

import (
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/modalities/llm/llmtest"
)

func TestOpenRunner(t *testing.T) {
	t.Run("UnknownPlatform", func(t *testing.T) {
		_, err := OpenRunner("m.gguf", "no-such-platform", 0)
		require.Error(t, err)
	})
	t.Run("MissingModelFile", func(t *testing.T) {
		model := filepath.Join(t.TempDir(), "missing.gguf")
		_, err := OpenRunner(model, "cpu", 1<<20)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "knowledge: open")
		assert.Contains(t, err.Error(), model)
	})
	t.Run("TinyModelWithBudget", func(t *testing.T) {
		path, _ := llmtest.WriteTinyFlintGGUF(t, 5)
		mr, err := OpenRunner(path, "cpu", 64<<20)
		require.NoError(t, err)
		require.NotNil(t, mr)
		assert.NotNil(t, mr.Tokenizer)
		assert.NoError(t, mr.Close())
	})
	t.Run("TinyModelDefaultBudget", func(t *testing.T) {
		path, _ := llmtest.WriteTinyFlintGGUF(t, 5)
		mr, err := OpenRunner(path, "cpu", 0)
		require.NoError(t, err)
		require.NotNil(t, mr)
		assert.NoError(t, mr.Close())
	})
}
