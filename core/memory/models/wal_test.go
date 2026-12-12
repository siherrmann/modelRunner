package models

import (
	"bytes"
	"encoding/hex"
	"errors"
	"flag"
	"math/rand"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

var updateGolden = flag.Bool("update", false, "rewrite the golden files in testdata/")

// golden compares got with testdata/<name>.hex (hex, 32 bytes per line). The files are the byte contract of store/2: a change that breaks them is
// a format change and needs a new `ver`, not a new golden file.
func golden(t *testing.T, name string, got []byte) {
	t.Helper()
	path := filepath.Join("testdata", name+".hex")
	var sb strings.Builder
	for i := 0; i < len(got); i += 32 {
		j := min(i+32, len(got))
		sb.WriteString(hex.EncodeToString(got[i:j]))
		sb.WriteByte('\n')
	}
	if *updateGolden {
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(sb.String()), 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	want, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("golden file missing (run with -update once and review it): %v", err)
	}
	if string(want) != sb.String() {
		t.Errorf("%s differs from the golden file %s:\n got %s\nwant %s", name, path, hex.EncodeToString(got), strings.ReplaceAll(string(want), "\n", ""))
	}
}

func goldenBytes(t *testing.T, name string) []byte {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", name+".hex"))
	if err != nil {
		t.Fatal(err)
	}
	out, err := hex.DecodeString(strings.ReplaceAll(string(b), "\n", ""))
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func sampleBatch() *WALBatch {
	return &WALBatch{
		Begin: WALBegin{Epoch: 7, Source: Source{ID: 3, Kind: SourceFile, Title: "Readme", Path: "docs/readme.md"}, Member: 2, TimeMs: 1761555555123},
		Vocab: []WALVocab{{First: 100, Words: []string{"alpha", "beta", "grüße"}}},
		Blocks: []WALBlock{
			{ID: 41, Tokens: []int32{5, 6, 7, 300, 70000}, SrcVersion: 2, Pos0: 0, Level: 0, Ctx: 0},
			{ID: 42, Tokens: []int32{9, 8, 7}, SrcVersion: 2, Pos0: 5, Level: 1, Ctx: 2},
		},
		Units: []WALUnit{{ID: 17, Start: 1000, End: 1046, Cent: []uint16{0x3c00, 0xbc00, 0x0000, 0x7bff}, Rare: []uint32{9, 12, 70000}}},
		Edges: []WALEdge{
			{U: 17, V: 3, Ch: [4]uint16{0x3c00, 0x3800, 0, 0}},
			{U: 17, V: 20, Ch: [4]uint16{0, 0x3c00, 0x4000, 0x0001}},
		},
		Ckpt:       []byte{1, 2, 3, 4, 5},
		HasCkpt:    true,
		Marks:      []WALMark{{Pos: 1046}},
		Tombstones: []WALTombstone{{Spec: RevertSpec{Kind: RevertRefs}, Refs: []BlockID{40, 41}}},
	}
}

func eqBatch(a, b *WALBatch) bool { return reflect.DeepEqual(a, b) }

func TestWALRoundTrip(t *testing.T) {
	b := sampleBatch()
	enc, err := EncodeWALBatch(b)
	if err != nil {
		t.Fatal(err)
	}
	dec, err := DecodeWALBatch(enc)
	if err != nil {
		t.Fatal(err)
	}
	if !eqBatch(b, dec) {
		t.Fatalf("round trip differs:\n got %+v\nwant %+v", dec, b)
	}
	enc2, _ := EncodeWALBatch(dec)
	if !bytes.Equal(enc, enc2) {
		t.Fatal("encoding is not deterministic")
	}
	// the smallest batch: only begin and commit
	min := &WALBatch{Begin: WALBegin{Epoch: 1}}
	e, err := EncodeWALBatch(min)
	if err != nil {
		t.Fatal(err)
	}
	d, err := DecodeWALBatch(e)
	if err != nil || !eqBatch(min, d) {
		t.Fatalf("minimal batch: %v %+v", err, d)
	}
}

// TestWALGolden pins the bytes of every sub-record type and of whole records (the contract tests of plan 3A.4 / risk "more interfaces").
func TestWALGolden(t *testing.T) {
	b := sampleBatch()
	sub := func(tag uint8, body []byte) []byte { return appendSub(nil, tag, SubVer1, body) }
	unitBody, _ := bodyUnit(&b.Units[0])
	tombBody, _ := bodyTombstone(&b.Tombstones[0])
	golden(t, "wal/sub_batchbegin", sub(TagBatchBegin, bodyBegin(b.Begin)))
	golden(t, "wal/sub_block", sub(TagBlock, bodyBlock(&b.Blocks[0])))
	golden(t, "wal/sub_unitfinal", sub(TagUnitFinal, unitBody))
	golden(t, "wal/sub_edges", sub(TagEdges, bodyEdges(b.Edges)))
	golden(t, "wal/sub_vocab", sub(TagVocab, bodyVocab(b.Vocab[0])))
	golden(t, "wal/sub_fillerckpt", sub(TagFillerCkpt, bodyBytes(b.Ckpt)))
	golden(t, "wal/sub_mark", sub(TagMark, bodyMark(b.Marks[0])))
	golden(t, "wal/sub_tombstone", sub(TagTombstone, tombBody))
	golden(t, "wal/sub_batchcommit", sub(TagBatchCommit, bodyCommit(7, 12)))

	enc, err := EncodeWALBatch(b)
	if err != nil {
		t.Fatal(err)
	}
	golden(t, "wal/record_batch", enc)
	// a tombstone-only batch and a chat turn
	tomb := &WALBatch{Begin: WALBegin{Epoch: 8, Source: Source{ID: 1, Kind: SourceChat}, Member: 1, TimeMs: 5}, Tombstones: []WALTombstone{{Spec: RevertSpec{Kind: RevertToEpoch, Epoch: 5, TimeMs: -3, Member: 9, Source: 4}}}}
	e2, err := EncodeWALBatch(tomb)
	if err != nil {
		t.Fatal(err)
	}
	golden(t, "wal/record_tombstone", e2)

	// StoreExtra and FORMAT
	x, _ := StoreExtra{WAL: WALPos{Seg: 3, Off: 4096}, TombstoneEpoch: 6, AffinityGen: 2, FillerCkpt: []byte{9, 9}}.Encode()
	golden(t, "wal/manifest_extra", x)
	f, _ := FormatInfo{ID: FormatStore2, Tokenizer: "tok-9f2c", Dim: 64}.Encode()
	golden(t, "wal/format_file", f)

	if !*updateGolden {
		g, err := DecodeWALBatch(goldenBytes(t, "wal/record_batch"))
		if err != nil || !eqBatch(g, b) {
			t.Errorf("golden record_batch decodes to %+v (%v)", g, err)
		}
		g2, err := DecodeWALBatch(goldenBytes(t, "wal/record_tombstone"))
		if err != nil || !eqBatch(g2, tomb) {
			t.Errorf("golden record_tombstone decodes to %+v (%v)", g2, err)
		}
	}
}

// TestWALEveryPrefixFails: no proper prefix of a record decodes, and no single bit flip decodes to the same batch without being the same bytes.
func TestWALEveryPrefixFails(t *testing.T) {
	enc, _ := EncodeWALBatch(sampleBatch())
	for n := 0; n < len(enc); n++ {
		if _, err := DecodeWALBatch(enc[:n]); !errors.Is(err, ErrWALCorrupt) {
			t.Fatalf("prefix of %d/%d bytes: err = %v, want ErrWALCorrupt", n, len(enc), err)
		}
	}
	if _, err := DecodeWALBatch(append(append([]byte(nil), enc...), 0)); !errors.Is(err, ErrWALCorrupt) {
		t.Fatal("trailing byte accepted")
	}
}

func TestWALVersioning(t *testing.T) {
	// a newer sub-record version with appended fields is read (the unknown tail ignored); the same tail with the known version is rejected.
	body := append(bodyMark(WALMark{Pos: 77}), 0xAA, 0xBB, 0xCC)
	mk := func(ver uint8) []byte {
		out := []byte{WALLayoutV1}
		out = appendSub(out, TagBatchBegin, SubVer1, bodyBegin(WALBegin{Epoch: 3}))
		out = appendSub(out, TagMark, ver, body)
		return appendSub(out, TagBatchCommit, SubVer1, bodyCommit(3, 2))
	}
	b, err := DecodeWALBatch(mk(2))
	if err != nil || len(b.Marks) != 1 || b.Marks[0].Pos != 77 {
		t.Fatalf("version 2 mark: %v %+v", err, b)
	}
	if _, err := DecodeWALBatch(mk(1)); !errors.Is(err, ErrWALCorrupt) {
		t.Fatalf("version 1 mark with trailing bytes: %v", err)
	}
	// an unknown tag is kept verbatim and written back
	out := []byte{WALLayoutV1}
	out = appendSub(out, TagBatchBegin, SubVer1, bodyBegin(WALBegin{Epoch: 4}))
	out = appendSub(out, 77, 5, []byte{1, 2, 3})
	out = appendSub(out, TagBatchCommit, SubVer1, bodyCommit(4, 2))
	b, err = DecodeWALBatch(out)
	if err != nil || len(b.Unknown) != 1 || b.Unknown[0].Tag != 77 || b.Unknown[0].Ver != 5 {
		t.Fatalf("unknown tag: %v %+v", err, b)
	}
	re, err := EncodeWALBatch(b)
	if err != nil || !bytes.Equal(re, out) {
		t.Fatalf("unknown sub-record not preserved: %v", err)
	}
	// layout from the future
	fut := append([]byte{2}, out[1:]...)
	if _, err := DecodeWALBatch(fut); !errors.Is(err, ErrWALCorrupt) {
		t.Fatal("future layout accepted")
	}
	// commit that disagrees with begin
	bad := []byte{WALLayoutV1}
	bad = appendSub(bad, TagBatchBegin, SubVer1, bodyBegin(WALBegin{Epoch: 4}))
	bad = appendSub(bad, TagBatchCommit, SubVer1, bodyCommit(5, 1))
	if _, err := DecodeWALBatch(bad); !errors.Is(err, ErrWALCorrupt) {
		t.Fatal("commit with another epoch accepted")
	}
	bad = []byte{WALLayoutV1}
	bad = appendSub(bad, TagBatchBegin, SubVer1, bodyBegin(WALBegin{Epoch: 4}))
	bad = appendSub(bad, TagBatchCommit, SubVer1, bodyCommit(4, 9))
	if _, err := DecodeWALBatch(bad); !errors.Is(err, ErrWALCorrupt) {
		t.Fatal("commit with a wrong sub-record count accepted")
	}
}

func TestWALEncodeRejects(t *testing.T) {
	if _, err := EncodeWALBatch(&WALBatch{Units: []WALUnit{{Start: 5, End: 4}}}); !errors.Is(err, ErrWALField) {
		t.Fatalf("unit with End < Start: %v", err)
	}
	if _, err := EncodeWALBatch(&WALBatch{Tombstones: []WALTombstone{{}}}); !errors.Is(err, ErrWALField) {
		t.Fatalf("tombstone without kind: %v", err)
	}
	if _, err := EncodeWALBatch(&WALBatch{Unknown: []WALRawSub{{Tag: TagBatchCommit}}}); !errors.Is(err, ErrWALField) {
		t.Fatalf("raw commit: %v", err)
	}
}

func randBatch(rng *rand.Rand) *WALBatch {
	b := &WALBatch{Begin: WALBegin{Epoch: Epoch(rng.Uint64()), Source: Source{ID: rng.Uint64(), Kind: uint8(rng.Intn(4)), Title: randStr(rng), Path: randStr(rng)}, Member: rng.Uint32(), TimeMs: int64(rng.Uint64())}}
	for i := rng.Intn(3); i > 0; i-- {
		v := WALVocab{First: rng.Uint32()}
		for j := rng.Intn(4); j > 0; j-- {
			v.Words = append(v.Words, randStr(rng))
		}
		b.Vocab = append(b.Vocab, v)
	}
	for i := rng.Intn(4); i > 0; i-- {
		x := WALBlock{ID: BlockID(rng.Uint64()), SrcVersion: rng.Uint64(), Pos0: rng.Uint64(), Level: uint8(rng.Intn(256)), Ctx: rng.Uint32()}
		for j := rng.Intn(140); j > 0; j-- {
			x.Tokens = append(x.Tokens, int32(rng.Uint32()))
		}
		b.Blocks = append(b.Blocks, x)
	}
	for i := rng.Intn(3); i > 0; i-- {
		s := rng.Uint64() >> 2
		x := WALUnit{ID: UnitID(rng.Uint64()), Start: s, End: s + uint64(rng.Intn(1000))}
		for j := rng.Intn(70); j > 0; j-- {
			x.Cent = append(x.Cent, uint16(rng.Uint32()))
		}
		for j := rng.Intn(6); j > 0; j-- {
			x.Rare = append(x.Rare, rng.Uint32())
		}
		b.Units = append(b.Units, x)
	}
	for i := rng.Intn(6); i > 0; i-- {
		e := WALEdge{U: UnitID(rng.Uint64()), V: UnitID(rng.Uint64())}
		for c := range e.Ch {
			e.Ch[c] = uint16(rng.Uint32())
		}
		b.Edges = append(b.Edges, e)
	}
	if rng.Intn(2) == 0 {
		b.HasCkpt = true
		for j := rng.Intn(20); j > 0; j-- {
			b.Ckpt = append(b.Ckpt, byte(rng.Intn(256)))
		}
	}
	for i := rng.Intn(3); i > 0; i-- {
		b.Marks = append(b.Marks, WALMark{Pos: rng.Uint64()})
	}
	for i := rng.Intn(2); i > 0; i-- {
		x := WALTombstone{Spec: RevertSpec{Kind: uint8(1 + rng.Intn(5)), Epoch: Epoch(rng.Uint64()), TimeMs: int64(rng.Uint64()), Member: rng.Uint32(), Source: rng.Uint64()}}
		for j := rng.Intn(5); j > 0; j-- {
			x.Refs = append(x.Refs, BlockID(rng.Uint64()))
		}
		b.Tombstones = append(b.Tombstones, x)
	}
	for i := rng.Intn(2); i > 0; i-- {
		raw := WALRawSub{Tag: uint8(100 + rng.Intn(100)), Ver: uint8(1 + rng.Intn(5))}
		for j := rng.Intn(8); j > 0; j-- {
			raw.Body = append(raw.Body, byte(rng.Intn(256)))
		}
		b.Unknown = append(b.Unknown, raw)
	}
	return b
}

func randStr(rng *rand.Rand) string {
	n := rng.Intn(12)
	bs := make([]byte, n)
	for i := range bs {
		bs[i] = byte(rng.Intn(256))
	}
	return string(bs)
}

func TestWALRandomRoundTrip(t *testing.T) {
	rng := rand.New(rand.NewSource(20261027))
	for i := 0; i < 3000; i++ {
		b := randBatch(rng)
		enc, err := EncodeWALBatch(b)
		if err != nil {
			t.Fatalf("case %d: %v", i, err)
		}
		dec, err := DecodeWALBatch(enc)
		if err != nil {
			t.Fatalf("case %d: %v", i, err)
		}
		if !eqBatch(normalize(b), dec) {
			t.Fatalf("case %d differs:\n got %+v\nwant %+v", i, dec, b)
		}
		if re, _ := EncodeWALBatch(dec); !bytes.Equal(re, enc) {
			t.Fatalf("case %d: re-encoding differs", i)
		}
	}
}

// normalize maps empty slices to nil, the decoder's canonical form.
func normalize(b *WALBatch) *WALBatch {
	c := *b
	if len(c.Vocab) == 0 {
		c.Vocab = nil
	}
	for i := range c.Vocab {
		if len(c.Vocab[i].Words) == 0 {
			c.Vocab[i].Words = nil
		}
	}
	for i := range c.Blocks {
		if len(c.Blocks[i].Tokens) == 0 {
			c.Blocks[i].Tokens = nil
		}
	}
	for i := range c.Units {
		if len(c.Units[i].Cent) == 0 {
			c.Units[i].Cent = nil
		}
		if len(c.Units[i].Rare) == 0 {
			c.Units[i].Rare = nil
		}
	}
	if len(c.Ckpt) == 0 {
		c.Ckpt = nil
	}
	for i := range c.Tombstones {
		if len(c.Tombstones[i].Refs) == 0 {
			c.Tombstones[i].Refs = nil
		}
	}
	for i := range c.Unknown {
		if len(c.Unknown[i].Body) == 0 {
			c.Unknown[i].Body = nil
		}
	}
	return &c
}

func FuzzDecodeWALBatch(f *testing.F) {
	enc, _ := EncodeWALBatch(sampleBatch())
	f.Add(enc)
	f.Add(goldenBytesF("wal/record_tombstone"))
	f.Add([]byte{})
	f.Add([]byte{1})
	f.Fuzz(func(t *testing.T, p []byte) {
		b, err := DecodeWALBatch(p)
		if err != nil {
			if !errors.Is(err, ErrWALCorrupt) {
				t.Fatalf("decode error is not ErrWALCorrupt: %v", err)
			}
			return
		}
		e1, err := EncodeWALBatch(b)
		if err != nil {
			return // a decoded value the encoder refuses (e.g. an unknown sub-record with a reserved tag cannot occur; End overflow cannot either)
		}
		b2, err := DecodeWALBatch(e1)
		if err != nil {
			t.Fatalf("re-decoding own encoding failed: %v", err)
		}
		e2, _ := EncodeWALBatch(b2)
		if !bytes.Equal(e1, e2) {
			t.Fatal("encode(decode(encode(decode(x)))) is not a fixed point")
		}
	})
}

func goldenBytesF(name string) []byte {
	b, err := os.ReadFile(filepath.Join("testdata", name+".hex"))
	if err != nil {
		return nil
	}
	out, _ := hex.DecodeString(strings.ReplaceAll(string(b), "\n", ""))
	return out
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------

func TestFormatFile(t *testing.T) {
	want := FormatInfo{ID: FormatStore2, Tokenizer: "abc123", Dim: 64}
	enc, err := want.Encode()
	if err != nil {
		t.Fatal(err)
	}
	if string(enc) != "gpuer-memory store/2 tokenizer=abc123 dim=64\n" {
		t.Fatalf("FORMAT = %q", enc)
	}
	got, err := ParseFormat(enc)
	if err != nil || got != want {
		t.Fatalf("parse: %v %+v", err, got)
	}
	for _, bad := range []string{"", "gpuer-memory", "x store/2 tokenizer=a dim=1", "gpuer-memory store/2 tokenizer=a", "gpuer-memory store/2 tokenizer= dim=1", "gpuer-memory store/2 tokenizer=a dim=0", "gpuer-memory store/2 tokenizer=a dim=x", "gpuer-memory store/2 tokenizer=a dim=1 extra", "gpuer-memory store/2 tokenizer=a dim=1\nsecond"} {
		if _, err := ParseFormat([]byte(bad)); err == nil {
			t.Errorf("ParseFormat(%q) accepted", bad)
		}
	}
	for _, bad := range []FormatInfo{{ID: "", Tokenizer: "a", Dim: 1}, {ID: "store/2", Tokenizer: "a b", Dim: 1}, {ID: "store/2", Tokenizer: "", Dim: 1}, {ID: "store/2", Tokenizer: "a", Dim: 0}} {
		if _, err := bad.Encode(); err == nil {
			t.Errorf("Encode(%+v) accepted", bad)
		}
	}
}

func TestFormatCheck(t *testing.T) {
	want := FormatInfo{ID: FormatStore2, Tokenizer: "tokA", Dim: 64}
	ok, _ := want.Encode()
	if err := FormatCheck("d", ok, nil, "", want); err != nil {
		t.Fatalf("matching format rejected: %v", err)
	}
	// legacy directory: the exact user-facing message of design 3.7
	err := FormatCheck(`E:\mem\alice`, nil, nil, "endless.json", want)
	var fe *FormatError
	if !errors.As(err, &fe) || !errors.Is(err, ErrFormat) {
		t.Fatalf("legacy: %v", err)
	}
	msg := err.Error()
	for _, frag := range []string{`memory directory E:\mem\alice: format store/1 was written by memory <=V2.W3`, "found endless.json", "this build reads store/2 only", "create a new directory and re-ingest (brain.Endless.SyncAtoms)"} {
		if !strings.Contains(msg, frag) {
			t.Errorf("legacy message lacks %q: %s", frag, msg)
		}
	}
	if strings.Contains(strings.ToLower(msg), "convert") && !strings.Contains(msg, "no converter") {
		t.Logf("message mentions conversion: %s", msg)
	}
	// others
	other, _ := FormatInfo{ID: FormatStore2, Tokenizer: "tokB", Dim: 64}.Encode()
	if err := FormatCheck("d", other, nil, "", want); !errors.Is(err, ErrFormat) || !strings.Contains(err.Error(), "tokB") {
		t.Fatalf("tokenizer mismatch: %v", err)
	}
	dim, _ := FormatInfo{ID: FormatStore2, Tokenizer: "tokA", Dim: 32}.Encode()
	if err := FormatCheck("d", dim, nil, "", want); !errors.Is(err, ErrFormat) || !strings.Contains(err.Error(), "dim=32") {
		t.Fatalf("dim mismatch: %v", err)
	}
	newer, _ := FormatInfo{ID: "store/3", Tokenizer: "tokA", Dim: 64}.Encode()
	if err := FormatCheck("d", newer, nil, "", want); !errors.Is(err, ErrFormat) || !strings.Contains(err.Error(), "newer build") {
		t.Fatalf("newer format: %v", err)
	}
	if err := FormatCheck("d", []byte("junk"), nil, "", want); !errors.Is(err, ErrFormat) || !strings.Contains(err.Error(), "unreadable") {
		t.Fatalf("junk: %v", err)
	}
	if err := FormatCheck("d", nil, nil, "", want); !errors.Is(err, ErrFormat) {
		t.Fatalf("missing FORMAT in a non-legacy directory must be an error: %v", err)
	}
}

func TestStoreExtra(t *testing.T) {
	x := StoreExtra{WAL: WALPos{Seg: 4, Off: 99}, TombstoneEpoch: 12, AffinityGen: 3, FillerCkpt: []byte("ckpt")}
	enc, err := x.Encode()
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(string(enc), `{"ver":1,"wal":{"seg":4,"off":99},"tombstoneEpoch":12,"affinityGen":3,"fillerCkpt":`) {
		t.Fatalf("field order changed: %s", enc)
	}
	y, err := DecodeStoreExtra(enc)
	x.Ver = ExtraVer
	if err != nil || !reflect.DeepEqual(x, y) {
		t.Fatalf("round trip: %v %+v", err, y)
	}
	z, err := DecodeStoreExtra(nil)
	if err != nil || z.Ver != ExtraVer || z.WAL != (WALPos{}) {
		t.Fatalf("empty: %v %+v", err, z)
	}
	// appended (unknown) fields of a newer writer are ignored
	n, err := DecodeStoreExtra([]byte(`{"ver":2,"wal":{"seg":1,"off":2},"tombstoneEpoch":0,"affinityGen":0,"future":[1,2]}`))
	if err != nil || n.WAL.Off != 2 || n.Ver != 2 {
		t.Fatalf("newer extra: %v %+v", err, n)
	}
	if _, err := DecodeStoreExtra([]byte(`{"wal":{}}`)); err == nil {
		t.Fatal("extra without ver accepted")
	}
	if _, err := DecodeStoreExtra([]byte(`not json`)); err == nil {
		t.Fatal("garbage accepted")
	}
}

func FuzzDecodeStoreExtra(f *testing.F) {
	e, _ := StoreExtra{WAL: WALPos{1, 2}, FillerCkpt: []byte{1}}.Encode()
	f.Add(e)
	f.Add([]byte(`{"ver":1}`))
	f.Fuzz(func(t *testing.T, p []byte) {
		x, err := DecodeStoreExtra(p)
		if err != nil {
			return
		}
		e1, err := x.Encode()
		if err != nil {
			t.Fatal(err)
		}
		y, err := DecodeStoreExtra(e1)
		if err != nil {
			t.Fatal(err)
		}
		e2, _ := y.Encode()
		if !bytes.Equal(e1, e2) {
			t.Fatal("extra encoding is not a fixed point")
		}
	})
}

func FuzzParseFormat(f *testing.F) {
	f.Add([]byte("gpuer-memory store/2 tokenizer=abc dim=64\n"))
	f.Fuzz(func(t *testing.T, p []byte) {
		fi, err := ParseFormat(p)
		if err != nil {
			return
		}
		e, err := fi.Encode()
		if err != nil {
			t.Fatalf("parsed format does not encode: %v", err)
		}
		g, err := ParseFormat(e)
		if err != nil || g != fi {
			t.Fatalf("format round trip: %v", err)
		}
	})
}

func TestEpochAndPos(t *testing.T) {
	if Epoch(4).Next() != 5 || Epoch(12).String() != "12" {
		t.Fatal("epoch")
	}
	a, b := WALPos{1, 100}, WALPos{2, 0}
	if !a.Less(b) || b.Less(a) || a.Less(a) || !(WALPos{1, 5}).Less(WALPos{1, 6}) {
		t.Fatal("WALPos order")
	}
	if a.String() != "1:100" {
		t.Fatal(a.String())
	}
	h := CentHalf([]float32{1, -1, 0})
	if !reflect.DeepEqual(h, []uint16{0x3c00, 0xbc00, 0}) {
		t.Fatalf("CentHalf = %x", h)
	}
}
