package tests

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// TODO: add comment
func TestQwenEmbeddingTableCoversVocab(t *testing.T) {
	requireE2E(t)
	modelPath := cachedModelPath(t, QWEN_HYBRID_MODEL)
	mr, err := llm.NewModelRunner(modelPath, llm.RunnerOptions{
		Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM,
	})
	require.NoError(t, err)
	defer mr.Close()

	cfg := mr.Extractor.GetModelConfig()
	for _, name := range []string{"token_embd.weight", "output.weight", "output_norm.weight"} {
		ti, ok := mr.Reader.Tensors()[name]
		if !ok {
			t.Logf("%-20s ABSENT", name)
			continue
		}
		t.Logf("%-20s dims=%v type=%d bytes=%d", name, ti.Dims, ti.Type, ti.SizeInBytes)
	}
	t.Logf("declared vocabularySize = %d, hiddenDim = %d", cfg.VocabularySize, cfg.EmbeddingDim)
	if te, ok := mr.Reader.Tensors()["token_embd.weight"]; ok {
		rows := te.Dims[len(te.Dims)-1]
		t.Logf("token_embd rows = %d vs declared vocab = %d", rows, cfg.VocabularySize)
		require.GreaterOrEqual(t, uint64(rows), uint64(cfg.VocabularySize),
			"token_embd has fewer rows than the declared vocabulary: any id in between reads past the buffer")
	}
}
