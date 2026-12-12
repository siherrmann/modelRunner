package modelmanager

import (
	"os"
	"path/filepath"
)

// DEFAULT_MAX_BATCH is the number of KV rows (conversations) a model without
// MaxBatch gets.
const DEFAULT_MAX_BATCH = 4

// DefaultPackedCacheDir is where each model packed cold weights are kept between
// loads, so switching back to a model skips the dequantize/repack pass (see
// llm.RunnerOptions.PackedCacheDir): the folder coder/packed in the user cache
// dir, "" when the machine has none. It costs roughly the size of every model
// used on disk; Options.PackedCacheDir names another folder.
func DefaultPackedCacheDir() string {
	base, err := os.UserCacheDir()
	if err != nil {
		return ""
	}
	return filepath.Join(base, "coder", "packed")
}
