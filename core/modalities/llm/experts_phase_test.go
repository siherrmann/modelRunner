package llm

import "testing"

// A prefill tile routes a hundred rows at once, a decode step one: with a single score table the counts of an ingestion outweighed the
// decode history for ~1800 decode steps and the cache stayed tuned to the ingested text (decode 118 -> 73 tok/s after a 4k ingest, back only slowly).
// With a table per phase the first decode refresh after an ingestion already restores the decode working set.
func TestExpertCacheKeepsDecodeHistoryAcrossPrefill(t *testing.T) {
	const unit = 1 << 20
	s := &expertStore{layers: 2, experts: 8, unitBytes: unit, isMoE: []bool{true, true}, vram: make([]bool, 2)}
	dev := &expSimDev{cum: make([]uint32, 16)}
	s.initCache(4, nil, dev)
	c := s.cache
	decodeSet, prefillSet := []int{1, 2, 3, 4}, []int{9, 10, 11, 12}
	use := func(set []int, n uint32) {
		for _, i := range set {
			dev.cum[i] += n
		}
	}
	resident := func(set []int) int {
		n := 0
		for _, i := range set {
			if c.slotOf[i] >= 0 {
				n++
			}
		}
		return n
	}
	// decode history: the working set of a conversation
	for r := 0; r < 20; r++ {
		use(decodeSet, 8)
		if _, err := c.refresh(); err != nil {
			t.Fatal(err)
		}
	}
	if resident(decodeSet) != 4 {
		t.Fatalf("decode working set not resident: %d/4", resident(decodeSet))
	}
	// an ingestion: tiles route 100x more per refresh, the cache follows it
	for r := 0; r < 40; r++ {
		use(prefillSet, 800)
		if _, err := c.refreshPrefill(512); err != nil {
			t.Fatal(err)
		}
	}
	if resident(prefillSet) != 4 {
		t.Fatalf("prefill working set not resident after the ingestion: %d/4", resident(prefillSet))
	}
	// back to decoding: the very first decode refresh restores the decode set
	use(decodeSet, 8)
	if _, err := c.refresh(); err != nil {
		t.Fatal(err)
	}
	if resident(decodeSet) != 4 {
		t.Fatalf("after the first decode refresh the decode working set is back: %d/4 (prefill set %d/4)", resident(decodeSet), resident(prefillSet))
	}
}

// The prompt of a turn (a small prefill tile) routes like its answer and counts as decode history; only big tiles get their own table.
func TestExpertCachePromptTilesCountAsDecodeHistory(t *testing.T) {
	const unit = 1 << 20
	s := &expertStore{layers: 2, experts: 8, unitBytes: unit, isMoE: []bool{true, true}, vram: make([]bool, 2)}
	dev := &expSimDev{cum: make([]uint32, 16)}
	s.initCache(4, nil, dev)
	c := s.cache
	dev.cum[3] = 50
	if _, err := c.refreshPrefill(60); err != nil {
		t.Fatal(err)
	}
	if c.score[3] == 0 || c.scorePre[3] != 0 {
		t.Fatalf("a 60-row prompt tile must feed the decode table (decode %v, prefill %v)", c.score[3], c.scorePre[3])
	}
	dev.cum[5] = 50
	if _, err := c.refreshPrefill(512); err != nil {
		t.Fatal(err)
	}
	if c.score[5] != 0 || c.scorePre[5] == 0 {
		t.Fatalf("a 512-row ingestion tile must feed the prefill table (decode %v, prefill %v)", c.score[5], c.scorePre[5])
	}
}

// expSimDev is a recorder device for the expert-cache policy tests (no GPU): readUsage returns the cumulative use counters the test sets.
type expSimDev struct{ cum []uint32 }

func (d *expSimDev) sync() error                  { return nil }
func (d *expSimDev) readUsage(dst []uint32) error { copy(dst, d.cum); return nil }
func (d *expSimDev) toHost(int)                   {}
func (d *expSimDev) toSlot(int, int32) error      { return nil }
func (d *expSimDev) uploadTable() error           { return nil }
