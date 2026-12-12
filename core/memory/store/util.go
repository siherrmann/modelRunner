package store

import (
	"encoding/json"
	"os"
	"path/filepath"
	"sort"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

// writeJSON replaces path atomically (temp file + rename) with the JSON of v. Used for the small administrative files (registry, principals, rollback
// journal); the memory content itself never goes through it.
func writeJSON(path string, v any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, b, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// joinPath is filepath.Join (a short name for the many run-file paths).
func joinPath(elem ...string) string { return filepath.Join(elem...) }

// sortSlice sorts s with less.
func sortSlice[T any](s []T, less func(a, b T) bool) {
	sort.Slice(s, func(i, j int) bool { return less(s[i], s[j]) })
}

// lastID is the highest id handed out when next is the next free one (0 when none was).
func lastID(next models.BlockID) models.BlockID {
	if next == 0 {
		return 0
	}
	return next - 1
}
