package lora

import (
	"os"
	"path/filepath"

	"github.com/siherrmann/gpuer/core/learn/adapter"
)

// Commit stores the adapter as a new checkpoint in st. c supplies Base, Source, Note and
// Metrics (see adapter.Checkpoint); the adapter file is written to a temporary location, copied
// into the store, and removed. Parent defaults to the store's active checkpoint.
func (a *Adapter) Commit(st *adapter.Store, c adapter.Checkpoint, extra Meta) (adapter.Checkpoint, error) {
	dir, err := os.MkdirTemp("", "adapter-commit-*")
	if err != nil {
		return adapter.Checkpoint{}, err
	}
	defer os.RemoveAll(dir)
	path := filepath.Join(dir, "adapter.safetensors")
	if extra == nil {
		extra = Meta{}
	}
	if c.Base != "" {
		extra["base"] = c.Base
	}
	if err := a.Save(path, extra); err != nil {
		return adapter.Checkpoint{}, err
	}
	return st.Commit(path, c)
}
