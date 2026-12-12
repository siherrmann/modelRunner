package eval

import (
	"github.com/siherrmann/gpuer/core/vec"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// newRAMForTest is an in-RAM memory over the structure (the constructor differs from the pre-W3.5 tree only here).
func newRAMForTest() *store.Memory {
	return store.NewRAMMemory(store.NewStructure(vec.NewHashEmbedder(64), store.DefaultStructConfig()))
}
