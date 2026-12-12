package tests

import (
	"context"
	"fmt"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/modalities/vlm"
)

// TestChunkStore_images checks that the chunk store keys an image prompt by the image: a repeated image comes from the
// store and answers exactly as a fresh prefill does, another image behind the same placeholder tokens is prefilled.
func TestChunkStore_images(t *testing.T) {
	requireE2E(t)
	var sb strings.Builder
	for i := 1; i < 60; i++ {
		fmt.Fprintf(&sb, "Note %d: the reference value for entry %d is %d.\n", i, i, (i*97)%10007)
	}
	sb.WriteString("Which reference value does entry 7 have? Answer in one sentence.")
	prompt := sb.String()
	model := cachedModelPath(t, "SmolVLM-256M-Instruct-Q8_0.gguf")
	proj := cachedModelPath(t, "mmproj-SmolVLM-256M-Instruct-Q8_0.gguf")
	mountain, document := filepath.Join("..", ".cache", "test_mountain.jpg"), filepath.Join("..", ".cache", "test_document.png")
	require.FileExists(t, mountain)
	require.FileExists(t, document)

	answer := func(t *testing.T, dir, image string) (string, llm.BatchedStats) {
		t.Helper()
		r, err := vlm.NewVisionLanguageRunner(llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, KVCacheSeqs: 1, ChunkStoreDir: dir}, model, proj)
		require.NoError(t, err)
		defer r.Close()
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
		defer cancel()
		var st llm.BatchedStats
		out, err := r.CreateCompletion(ctx, image, prompt, 24, nil, &st)
		require.NoError(t, err)
		return out, st
	}

	dir := t.TempDir()
	fresh, _ := answer(t, "", mountain)
	first, st1 := answer(t, dir, mountain)
	again, st2 := answer(t, dir, mountain)
	other, st3 := answer(t, dir, document)
	otherFresh, _ := answer(t, "", document)

	t.Run("the first run with an empty store prefills everything", func(t *testing.T) {
		assert.Zero(t, st1.CachedTokens)
		assert.Equal(t, fresh, first)
	})
	t.Run("the same image comes from the store and answers the same", func(t *testing.T) {
		assert.Greater(t, st2.CachedTokens, 256)
		assert.Equal(t, fresh, again)
	})
	t.Run("another image behind the same placeholders is not taken from the store", func(t *testing.T) {
		assert.Zero(t, st3.CachedTokens, "the image opens the prompt, so nothing before it is shared")
		assert.Equal(t, otherFresh, other)
	})
}
