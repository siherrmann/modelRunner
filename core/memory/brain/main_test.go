package brain

import (
	"fmt"
	"os"
	"testing"

	"github.com/siherrmann/modelrunner/core/memory/store"
)

// TestMain checks design R4 (plans/memory-v2-store-design.md 6.1) over the whole package: no test of the brain may hold a Snapshot across a Maintenance
// write of the same memory or read from a closed one. The epoch comparison of the store counts such reads; the run fails if it counted any.
func TestMain(m *testing.M) {
	code := m.Run()
	if n := store.StaleSnapshotReads.Load(); n != 0 && code == 0 {
		fmt.Fprintf(os.Stderr, "%d stale snapshot reads (a Snapshot was held across a Maintenance write)\n", n)
		code = 1
	}
	os.Exit(code)
}
