// Scopes and principals (ex package principals, W2.4): the multi-tenant, infinitely growing memory layer: two scopes, GLOBAL (shared knowledge, e.g. a
// medical corpus) and USER (the one endless conversation stream of a user). A request sees global + its own user store and never another user's.
//
// Each scope is a store/2 directory (cs_engine.go): immutable runs, a manifest, the content WAL. Everything of a user lives under one directory, so
// deletion and export are file operations plus exact dangling-pointer cleanup.

package store

import (
	"regexp"
	"time"

	"github.com/siherrmann/gpuer/storage/lsm"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

var userRe = regexp.MustCompile(`^[A-Za-z0-9._@-]{1,128}$`)

// ValidUser reports whether id is an acceptable user id (no path syntax).
func ValidUser(id string) bool { return userRe.MatchString(id) && id != "." && id != ".." }

// Config configures a Manager.
type Config struct {
	// Tokenizer is the fingerprint of the tokenizer the stored token ids belong to; Dim the dimension of the structure embedding. Both go into the FORMAT file
	// of every directory; opening a directory written for another tokenizer or dimension is a *models.FormatError.
	Tokenizer string
	Dim       int
	// SoftUnits / SoftBytes: a commit that leaves the unsealed tail at or above one of them seals it (default 2^16 units / 24 MiB of WAL). HardUnits
	// (default 2^18) is the backpressure limit when sealing keeps failing.
	SoftUnits, HardUnits int64
	SoftBytes            int64
	CompactRuns          int // level-0 runs merged into one (default 4; negative: never)
	Quota                models.Quota
	MaxOpenUser          int               // open user scopes (default 256)
	Sink                 models.ForgetSink // told about exactly deleted blocks (nil = nobody)
	Lease                time.Duration     // how long a Snapshot may pin runs (default 10 minutes)
	// Scan policy of the structure for the sealed unit pages (StructConfig; 0 = the default): up to ScanAll pages every unit is a candidate of a question's seeds,
	// beyond that the QueryPages pages with the closest head centroid; a new unit's similarity edges look at LinkPages pages.
	ScanAll, QueryPages, LinkPages int
	FS                             lsm.FS // default the real file system (crash tests wrap it in lsm.FaultFS)
}

func (c *Config) fill() {
	if c.Tokenizer == "" {
		c.Tokenizer = "text"
	}
	if c.Dim <= 0 {
		c.Dim = 64
	}
	if c.MaxOpenUser <= 0 {
		c.MaxOpenUser = 256
	}
}
