package store

import (
	"encoding/hex"
	"errors"
	"flag"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

var updateGolden = flag.Bool("update", false, "rewrite the golden files in testdata/")

// walBatch builds a small deterministic batch number i (epoch is assigned by the WAL).
func walBatch(i int) *models.WALBatch {
	toks := make([]int32, 3+i%4)
	for j := range toks {
		toks[j] = int32(10*i + j)
	}
	b := &models.WALBatch{
		Begin:  models.WALBegin{Source: models.Source{ID: uint64(1 + i%2), Kind: models.SourceChat, Title: fmt.Sprintf("chat %d", i%2)}, Member: 1, TimeMs: int64(1000 + i)},
		Blocks: []models.WALBlock{{ID: models.BlockID(i), Tokens: toks, Pos0: uint64(10 * i)}},
		Units:  []models.WALUnit{{ID: models.UnitID(i), Start: uint64(10 * i), End: uint64(10*i + len(toks)), Cent: []uint16{uint16(i), 0x3c00}, Rare: []uint32{uint32(i)}}},
		Marks:  []models.WALMark{{Pos: uint64(10*i + len(toks))}},
	}
	if i > 1 {
		b.Edges = []models.WALEdge{{U: models.UnitID(i), V: models.UnitID(i - 1), Ch: [4]uint16{0x3c00, 0, 0, 0}}}
	}
	return b
}

func openRecovered(t *testing.T, dir string) (*WAL, *Tail, ReplayResult) {
	t.Helper()
	w, err := OpenWAL(dir, WALOptions{})
	if err != nil {
		t.Fatal(err)
	}
	tl, res, err := w.ReplayTail(models.WALPos{}, 0, 0)
	if err != nil {
		t.Fatalf("replay: %v", err)
	}
	return w, tl, res
}

func TestWALAppendReplay(t *testing.T) {
	dir := t.TempDir()
	w, err := OpenWAL(dir, WALOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := w.Append(walBatch(1)); !errors.Is(err, ErrWALNotRecovered) {
		t.Fatalf("append before replay: %v", err)
	}
	if _, err := w.Replay(models.WALPos{}, 0, nil); err != nil {
		t.Fatal(err)
	}
	var ends []models.WALPos
	for i := 1; i <= 5; i++ {
		ep, end, err := w.Append(walBatch(i))
		if err != nil || ep != models.Epoch(i) {
			t.Fatalf("append %d: epoch %d err %v", i, ep, err)
		}
		if len(ends) > 0 && !ends[len(ends)-1].Less(end) {
			t.Fatalf("positions do not grow: %v then %v", ends[len(ends)-1], end)
		}
		ends = append(ends, end)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}

	w, tl, res := openRecovered(t, dir)
	if res.Batches != 5 || res.Last != 5 || res.TornBytes != 0 || w.Last() != 5 || tl.Epoch != 5 {
		t.Fatalf("replay = %+v last %d", res, w.Last())
	}
	if res.End != ends[4] {
		t.Fatalf("end %v, want %v", res.End, ends[4])
	}
	if len(tl.Blocks) != 5 || len(tl.Units) != 5 || len(tl.Edges) != 4 || len(tl.Marks) != 5 {
		t.Fatalf("tail has %d blocks %d units %d edges %d marks", len(tl.Blocks), len(tl.Units), len(tl.Edges), len(tl.Marks))
	}
	// the stored data comes back unchanged (no re-computation)
	for i := 1; i <= 5; i++ {
		want := walBatch(i)
		if !reflect.DeepEqual(tl.Blocks[i-1], want.Blocks[0]) || !reflect.DeepEqual(tl.Units[i-1], want.Units[0]) {
			t.Fatalf("batch %d changed in the WAL: %+v %+v", i, tl.Blocks[i-1], tl.Units[i-1])
		}
	}
	// the epoch continues after a restart; the new batch lands in a new segment
	ep, _, err := w.Append(walBatch(6))
	if err != nil || ep != 6 {
		t.Fatalf("append after restart: %d %v", ep, err)
	}
	w.Close()
	w, tl, res = openRecovered(t, dir)
	defer w.Close()
	if res.Batches != 6 || tl.Epoch != 6 {
		t.Fatalf("second replay = %+v", res)
	}
	// replay after a prefix: skip by position and by epoch
	res2, err := w.Replay(ends[2], 3, nil)
	if err != nil || res2.Batches != 3 || res2.Before != 3 || res2.Last != 6 {
		t.Fatalf("replay from the third batch: %+v %v", res2, err)
	}
	res3, err := w.Replay(models.WALPos{}, 4, nil)
	if err != nil || res3.Batches != 2 || res3.Skipped != 4 {
		t.Fatalf("replay after epoch 4 from the start: %+v %v", res3, err)
	}
	if r, err := w.Replay(models.WALPos{}, 2, nil); err != nil || r.Batches != 4 {
		t.Fatalf("replay after epoch 2 (epochs 3.. follow without a hole): %+v %v", r, err)
	}
	if _, err := w.Replay(models.WALPos{}, 0, func(b *models.WALBatch) error { return errors.New("stop") }); err == nil || err.Error() != "stop" {
		t.Fatalf("callback error not returned: %v", err)
	}
}

// copyDir copies a WAL directory (files only) so a variant can be damaged.
func copyDir(t *testing.T, src, dst string) {
	t.Helper()
	ents, err := os.ReadDir(src)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(dst, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, e := range ents {
		b, err := os.ReadFile(filepath.Join(src, e.Name()))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dst, e.Name()), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

func buildWAL(t *testing.T, n int) (dir string, ends []models.WALPos) {
	t.Helper()
	dir = t.TempDir()
	w, err := OpenWAL(dir, WALOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := w.Replay(models.WALPos{}, 0, nil); err != nil {
		t.Fatal(err)
	}
	for i := 1; i <= n; i++ {
		_, end, err := w.Append(walBatch(i))
		if err != nil {
			t.Fatal(err)
		}
		ends = append(ends, end)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	return dir, ends
}

// TestWALTornWriteEveryByte: the segment file is cut at EVERY byte length (a crash can leave any prefix of the last write). After each cut exactly the
// batches whose whole record is inside the prefix are there, never a partial one; the WAL accepts the next batch with the next epoch, and a second
// restart sees old and new batches.
func TestWALTornWriteEveryByte(t *testing.T) {
	src, ends := buildWAL(t, 6)
	seg := filepath.Join(src, "00000000.seg")
	full, err := os.ReadFile(seg)
	if err != nil {
		t.Fatal(err)
	}
	if int64(len(full)) != int64(ends[5].Off) {
		t.Fatalf("segment is %d bytes, last record ends at %d", len(full), ends[5].Off)
	}
	work := t.TempDir()
	for cut := 0; cut <= len(full); cut++ {
		want := 0
		for _, e := range ends {
			if int(e.Off) <= cut {
				want++
			}
		}
		dir := filepath.Join(work, fmt.Sprint(cut))
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "00000000.seg"), full[:cut], 0o644); err != nil {
			t.Fatal(err)
		}
		w, tl, res := openRecovered(t, dir)
		if res.Batches != want || len(tl.Blocks) != want {
			t.Fatalf("cut at %d/%d bytes: %d batches visible, want %d", cut, len(full), res.Batches, want)
		}
		for i := 0; i < want; i++ {
			if tl.Blocks[i].ID != models.BlockID(i+1) {
				t.Fatalf("cut %d: block %d is %d", cut, i, tl.Blocks[i].ID)
			}
		}
		var intactEnd int
		if want > 0 {
			intactEnd = int(ends[want-1].Off)
		}
		if res.TornBytes != int64(cut-intactEnd) {
			t.Fatalf("cut %d: TornBytes = %d, want %d", cut, res.TornBytes, cut-intactEnd)
		}
		ep, _, err := w.Append(walBatch(100))
		if err != nil || ep != models.Epoch(want+1) {
			t.Fatalf("cut %d: append after recovery: epoch %d err %v", cut, ep, err)
		}
		w.Close()
		w, tl, res = openRecovered(t, dir)
		if res.Batches != want+1 || tl.Blocks[want].ID != 100 {
			t.Fatalf("cut %d: after the second restart %d batches (last block %v), want %d", cut, res.Batches, tl.Blocks[len(tl.Blocks)-1].ID, want+1)
		}
		w.Close()
		if cut%97 == 0 {
			os.RemoveAll(dir) // keep the temp dir small
		}
	}
}

// TestWALBitFlipEveryByte: one flipped bit anywhere in the last record drops exactly that batch (header CRC or payload CRC), earlier batches stay.
func TestWALBitFlipEveryByte(t *testing.T) {
	src, ends := buildWAL(t, 4)
	full, _ := os.ReadFile(filepath.Join(src, "00000000.seg"))
	start := int(ends[2].Off)
	for off := start; off < len(full); off++ {
		dir := t.TempDir()
		b := append([]byte(nil), full...)
		b[off] ^= 1 << (off % 8)
		if err := os.WriteFile(filepath.Join(dir, "00000000.seg"), b, 0o644); err != nil {
			t.Fatal(err)
		}
		w, _, res := openRecovered(t, dir)
		if res.Batches != 3 || res.Last != 3 {
			t.Fatalf("bit flip at byte %d of the last record: %d batches, want 3", off-start, res.Batches)
		}
		w.Close()
	}
}

// TestWALDamageInTheMiddleIsAGap: damage inside a segment that later segments follow must not be silently skipped.
func TestWALDamageInTheMiddleIsAGap(t *testing.T) {
	dir := t.TempDir()
	w, _, _ := openRecovered(t, dir)
	var ends []models.WALPos
	for i := 1; i <= 2; i++ {
		_, e, _ := w.Append(walBatch(i))
		ends = append(ends, e)
	}
	w.Rotate()
	for i := 3; i <= 4; i++ {
		_, e, _ := w.Append(walBatch(i))
		ends = append(ends, e)
	}
	w.Close()
	if ends[1].Seg != 0 || ends[2].Seg != 1 {
		t.Fatalf("segments: %v", ends)
	}
	// intact: four batches over two segments
	w, _, res := openRecovered(t, dir)
	if res.Batches != 4 {
		t.Fatalf("two segments: %+v", res)
	}
	w.Close()
	seg0 := filepath.Join(dir, "00000000.seg")
	b, _ := os.ReadFile(seg0)
	b[int(ends[0].Off)+25] ^= 0xFF // inside the second record of segment 0
	os.WriteFile(seg0, b, 0o644)
	w, err := OpenWAL(dir, WALOptions{})
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	if _, _, err := w.ReplayTail(models.WALPos{}, 0, 0); !errors.Is(err, ErrWALGap) {
		t.Fatalf("hole in the middle: err = %v, want ErrWALGap", err)
	}
	if _, _, err := w.Append(walBatch(9)); !errors.Is(err, ErrWALNotRecovered) {
		t.Fatalf("append after a failed replay: %v", err)
	}
}

func TestWALBadRecords(t *testing.T) {
	dir := t.TempDir()
	w, _, _ := openRecovered(t, dir)
	defer w.Close()
	if _, _, err := w.Append(walBatch(1)); err != nil {
		t.Fatal(err)
	}
	// intact CRC, undecodable payload
	if _, err := w.log.Append(models.WALKindBatch, []byte{1, 2, 3}); err != nil {
		t.Fatal(err)
	}
	if _, err := w.Replay(models.WALPos{}, 0, nil); !errors.Is(err, ErrWALBadRecord) {
		t.Fatalf("garbage payload: %v", err)
	}
	dir2 := t.TempDir()
	w2, _, _ := openRecovered(t, dir2)
	defer w2.Close()
	if _, err := w2.log.Append(2, []byte{1}); /* a kind the content WAL does not know */ err != nil {
		t.Fatal(err)
	}
	if _, err := w2.Replay(models.WALPos{}, 0, nil); !errors.Is(err, ErrWALBadRecord) {
		t.Fatalf("foreign record kind: %v", err)
	}
	// an unencodable batch consumes no epoch and writes nothing
	dir3 := t.TempDir()
	w3, _, _ := openRecovered(t, dir3)
	defer w3.Close()
	bad := walBatch(1)
	bad.Units[0].End = bad.Units[0].Start - 1
	if _, _, err := w3.Append(bad); !errors.Is(err, models.ErrWALField) {
		t.Fatalf("bad unit: %v", err)
	}
	if ep, _, err := w3.Append(walBatch(1)); err != nil || ep != 1 {
		t.Fatalf("epoch after a rejected batch: %d %v", ep, err)
	}
}

func TestWALTruncate(t *testing.T) {
	dir := t.TempDir()
	w, _, _ := openRecovered(t, dir)
	var ends []models.WALPos
	for seg := 0; seg < 3; seg++ {
		for j := 0; j < 2; j++ {
			_, e, err := w.Append(walBatch(len(ends) + 1))
			if err != nil {
				t.Fatal(err)
			}
			ends = append(ends, e)
		}
		w.Rotate()
	}
	// the seal of epochs <= 4 named ends[3] (the end of the sealed segment 1): segments 0 and 1 are consumed, segment 2 stays
	n, err := w.Truncate(ends[3])
	if err != nil || n != 2 {
		t.Fatalf("truncate removed %d segments: %v", n, err)
	}
	if _, err := os.Stat(filepath.Join(dir, "00000000.seg")); !os.IsNotExist(err) {
		t.Fatalf("segment 0 still there: %v", err)
	}
	w.Close()
	w, err = OpenWAL(dir, WALOptions{})
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	res, err := w.Replay(ends[3], 4, nil)
	if err != nil || res.Batches != 2 || res.Last != 6 {
		t.Fatalf("replay after truncate: %+v %v", res, err)
	}
	// without the manifest position the hole is reported
	if _, err := w.Replay(models.WALPos{}, 0, nil); !errors.Is(err, ErrWALGap) {
		t.Fatalf("replay from 0 over a truncated WAL: %v", err)
	}
}

// TestWALSegmentGolden pins the bytes of a WAL segment (seglog header with Align 1 + the batch payloads): the on-disk contract of store/2.
func TestWALSegmentGolden(t *testing.T) {
	dir := t.TempDir()
	w, _, _ := openRecovered(t, dir)
	for i := 1; i <= 2; i++ {
		if _, _, err := w.Append(walBatch(i)); err != nil {
			t.Fatal(err)
		}
	}
	w.Close()
	got, err := os.ReadFile(filepath.Join(dir, "00000000.seg"))
	if err != nil {
		t.Fatal(err)
	}
	var sb strings.Builder
	for i := 0; i < len(got); i += 32 {
		sb.WriteString(hex.EncodeToString(got[i:min(i+32, len(got))]))
		sb.WriteByte('\n')
	}
	path := filepath.Join("testdata", "wal_segment.hex")
	if *updateGolden {
		os.MkdirAll("testdata", 0o755)
		if err := os.WriteFile(path, []byte(sb.String()), 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	want, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("golden missing (run with -update once): %v", err)
	}
	if strings.ReplaceAll(string(want), "\r\n", "\n") != sb.String() {
		t.Fatalf("WAL segment bytes changed (format change needs a new ver):\n got %s\nwant %s", hex.EncodeToString(got), strings.ReplaceAll(string(want), "\n", ""))
	}
}

func TestTailDerived(t *testing.T) {
	tl := NewTail(10)
	b1 := &models.WALBatch{
		Begin:   models.WALBegin{Epoch: 1, Source: models.Source{ID: 5, Title: "a"}},
		Vocab:   []models.WALVocab{{First: 10, Words: []string{"x", "y"}}},
		Blocks:  []models.WALBlock{{ID: 1, Tokens: []int32{7, 7, 8}}, {ID: 2, Tokens: []int32{8}}},
		Units:   []models.WALUnit{{ID: 1, Start: 0, End: 4, Cent: []uint16{1, 2}}},
		HasCkpt: true, Ckpt: []byte{1},
	}
	b2 := &models.WALBatch{
		Begin:      models.WALBegin{Epoch: 2, Source: models.Source{ID: 5, Title: "b"}},
		Vocab:      []models.WALVocab{{First: 12, Words: []string{"z"}}},
		Blocks:     []models.WALBlock{{ID: 3, Tokens: []int32{7}}},
		Tombstones: []models.WALTombstone{{Spec: models.RevertSpec{Kind: models.RevertRefs}, Refs: []models.BlockID{2}}},
		HasCkpt:    true, Ckpt: []byte{2, 2},
	}
	for _, b := range []*models.WALBatch{b1, b2} {
		if err := tl.Apply(b); err != nil {
			t.Fatal(err)
		}
	}
	if tl.DF(7) != 2 || tl.DF(8) != 2 || tl.DF(99) != 0 {
		t.Fatalf("df(7)=%d df(8)=%d", tl.DF(7), tl.DF(8))
	}
	if p := tl.Postings(7); !reflect.DeepEqual(p, []TailPosting{{1, 2, 1}, {3, 1, 2}}) {
		t.Fatalf("postings(7) = %v", p)
	}
	if e, ok := tl.Dead(2); !ok || e != 2 {
		t.Fatalf("dead(2) = %v %v", e, ok)
	}
	if _, ok := tl.Dead(1); ok {
		t.Fatal("block 1 is not dead")
	}
	if !reflect.DeepEqual(tl.Vocab, []string{"x", "y", "z"}) || !reflect.DeepEqual(tl.Ckpt, []byte{2, 2}) || tl.Sources[5].Title != "b" {
		t.Fatalf("vocab %v ckpt %v sources %v", tl.Vocab, tl.Ckpt, tl.Sources)
	}
	if a := tl.Agg(); a != (TailAgg{Batches: 2, Blocks: 3, Units: 1, Tokens: 5, Lo: 1, Hi: 2}) {
		t.Fatalf("agg = %+v", a)
	}
	// a hole in the vocabulary and a repeated epoch are errors
	if err := tl.Apply(&models.WALBatch{Begin: models.WALBegin{Epoch: 3}, Vocab: []models.WALVocab{{First: 20}}}); err == nil {
		t.Fatal("vocabulary hole accepted")
	}
	if err := tl.Apply(&models.WALBatch{Begin: models.WALBegin{Epoch: 2}}); err == nil {
		t.Fatal("repeated epoch accepted")
	}
}

// TestReplayNeverLinks pins the rule "replay applies derived data, it never relinks units": the WAL files may use only models, seglog, lsm and intconv and none of
// the identifiers of the segmenter/linker/emergent index.
func TestReplayNeverLinks(t *testing.T) {
	forbidden := map[string]bool{"linkUnit": true, "Segmenter": true, "NewSegmenter": true, "HashEmbedder": true, "Embedder": true, "Memory": true, "Structure": true, "NewStructure": true,
		"blockIndex": true, "Flush": true, "Settle": true, "Scope": true, "Manager": true}
	allowedImport := map[string]bool{"errors": true, "fmt": true, "sort": true, "sync": true, "io/fs": true, "path/filepath": true, "os": true, "strconv": true, "strings": true,
		"github.com/siherrmann/gpuer/storage/seglog": true, "github.com/siherrmann/gpuer/storage/lsm": true, "github.com/siherrmann/modelrunner/core/memory/models": true,
		"github.com/siherrmann/modelrunner/core/intconv": true}
	for _, f := range []string{"wal.go", "wal_replay.go", "format.go"} {
		fset := token.NewFileSet()
		af, err := parser.ParseFile(fset, f, nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		for _, im := range af.Imports {
			if p := strings.Trim(im.Path.Value, `"`); !allowedImport[p] {
				t.Errorf("%s imports %s", f, p)
			}
		}
		ast.Inspect(af, func(n ast.Node) bool {
			if id, ok := n.(*ast.Ident); ok && forbidden[id.Name] {
				t.Errorf("%s uses %s at %s: WAL code must not touch the segmenter/linker/index", f, id.Name, fset.Position(id.Pos()))
			}
			return true
		})
	}
}
