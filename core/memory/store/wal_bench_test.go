package store

import (
	"testing"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

// benchBatch is a batch of 1024 tokens (8 blocks of 128) with 22 units of 46 tokens, a centroid of 64 halves and about 7 edges per unit: the shape of the
// W4.0 measurement (Code corpus), ~7-11 KB per record.
func benchBatch(i int) *models.WALBatch {
	b := &models.WALBatch{Begin: models.WALBegin{Source: models.Source{ID: 1, Kind: models.SourceFile, Path: "a/b.go"}, Member: 1}}
	for k := 0; k < 8; k++ {
		toks := make([]int32, 128)
		for j := range toks {
			toks[j] = int32((i*131 + k*17 + j*j) % 26000)
		}
		b.Blocks = append(b.Blocks, models.WALBlock{ID: models.BlockID(i*8 + k), Tokens: toks})
	}
	for u := 0; u < 22; u++ {
		c := make([]uint16, 64)
		for j := range c {
			c[j] = uint16(0x3000 + (u*j)%512)
		}
		b.Units = append(b.Units, models.WALUnit{ID: models.UnitID(i*22 + u), Start: uint64(i*1024 + u*46), End: uint64(i*1024 + u*46 + 46), Cent: c, Rare: []uint32{uint32(u), uint32(i)}})
		for e := 0; e < 7 && i*22+u > 8; e++ {
			b.Edges = append(b.Edges, models.WALEdge{U: models.UnitID(i*22 + u), V: models.UnitID(i*22 + u - 1 - e*3), Ch: [4]uint16{0x3c00, 0x3800, 0, 0}})
		}
	}
	return b
}

// BenchmarkWALAppendSync: encode + write of 1024-token batches with the fsync per commit (what a chat turn / document chunk costs).
func BenchmarkWALAppendSync(b *testing.B) {
	w, err := OpenWAL(b.TempDir(), WALOptions{})
	if err != nil {
		b.Fatal(err)
	}
	defer w.Close()
	w.Replay(models.WALPos{}, 0, nil)
	bt := benchBatch(1)
	b.SetBytes(1024)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, _, err := w.Append(bt); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkReplayTail replays a tail of 1024 batches = 1 048 576 tokens, 22 528 units, ~148 k edges (no linking, postings derived from the blocks).
func BenchmarkReplayTail(b *testing.B) {
	dir := b.TempDir()
	w, _ := OpenWAL(dir, WALOptions{})
	w.Replay(models.WALPos{}, 0, nil)
	for i := 0; i < 1024; i++ {
		if _, _, err := w.Append(benchBatch(i)); err != nil {
			b.Fatal(err)
		}
	}
	w.Close()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		w, err := OpenWAL(dir, WALOptions{})
		if err != nil {
			b.Fatal(err)
		}
		tl, res, err := w.ReplayTail(models.WALPos{}, 0, 0)
		if err != nil || res.Batches != 1024 || tl.Agg().Tokens != 1<<20 {
			b.Fatalf("%v %+v", err, res)
		}
		w.Close()
	}
	b.ReportMetric(float64(1<<20)/b.Elapsed().Seconds()*float64(b.N)/1e6, "Mtok/s")
}
