package models

import (
	"encoding/binary"
	"errors"
	"fmt"

	"github.com/siherrmann/gpuer/core/fp16"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// Content WAL of store/2 (memory V2, W4.3; design 3.4, plan 3A.4, measurement baseline/W4-0-measure.md).
//
// ONE seglog record (Align 1, fsync per commit) is ONE batch: a chat turn or a document chunk of at most WALMaxBatchTokens tokens. The seglog record
// header (magic + payload length + CRC32C of the payload + CRC of the header) is the commit mark: a batch is visible after a crash if and only if its
// whole record is intact, so there is no separate BatchCommit record and no half-visible batch. The payload is
//
//	layout  u8                      WALLayoutV1
//	sub*                            typed sub-records, canonical order: Begin, Vocab*, Block*, UnitFinal*, Edges?, FillerCkpt?, Mark*, Tombstone*, unknown*, Commit
//	sub  := tag u8 | ver u8 | bodyLen uvarint | body
//
// Every sub-record carries its own version `ver`. New fields are only ever APPENDED to a body and bump `ver`; a decoder reads the fields it knows and
// ignores the rest of a body whose ver is newer than its own (a body with the known ver must be consumed exactly). Sub-records with an unknown tag are
// kept verbatim (WALRawSub) and written back. All integers are uvarint, signed ones zigzag varint, halves (centroids, edge channels) little-endian
// IEEE binary16 bits, strings uvarint length + bytes. The encoding is deterministic: equal batches give equal bytes.
//
// The WAL carries only what the filler computed and cannot be recomputed cheaply: the blocks, the final units with centroid and rare terms, the new edges,
// new vocabulary words, the filler checkpoint, marks and tombstones. The lexicon postings and the head aggregates of the tail are NOT stored: replay
// derives them in O(tail) (store.Tail). df deltas are not stored either (derivable from block tokens and unit bounds; W4.0 recommendation).
// Replay NEVER links units: it applies stored derived data only.

// WALLayoutV1 is the first (and only) payload layout.
const WALLayoutV1 uint8 = 1

// Record kinds (the seglog kind byte).
const (
	WALKindBatch uint8 = 1 // content WAL: one batch
)

// WALMaxBatchTokens is the largest number of tokens the writer puts in one batch; larger inputs are split into sub-batches (a batch is ~7-11 KB for 1024 tokens).
const WALMaxBatchTokens = 1024

// WALMaxRecordBytes bounds the size of one encoded record (decoder allocation limit; a larger record is rejected, never truncated).
const WALMaxRecordBytes = 64 << 20

// Sub-record tags. Tags 1..15 occur in batch records (16..31 were the request-log tags, removed in W8). A tag is never reused.
const (
	TagBatchBegin  uint8 = 1 // epoch, source, member, timeMs
	TagBlock       uint8 = 2 // UnitAppend of plan 3A.4: logical block id, tokens, srcVersion, pos0, level, ctx
	TagUnitFinal   uint8 = 3 // final unit: id, start/end (stream offsets), centroid f16, rare terms
	TagEdges       uint8 = 4 // Derived.edges: (u, v, ch[4] f16) absolute channel values after the update
	TagVocab       uint8 = 5 // new words in id order
	TagFillerCkpt  uint8 = 6 // opaque segmenter state
	TagMark        uint8 = 7 // turn boundary (stream position)
	TagTombstone   uint8 = 8 // revert spec + refs, effective at the batch epoch
	TagBatchCommit uint8 = 9 // epoch + number of preceding sub-records (cross check; the record CRC is the commit mark)
)

// SubVer1 is the version of every sub-record of layout 1.
const SubVer1 uint8 = 1

// Errors of the WAL codec.
var (
	// ErrWALCorrupt: the record is not a well-formed batch (the record CRC was fine, so this is a bug or a newer incompatible layout, not a torn write).
	ErrWALCorrupt = errors.New("models: malformed WAL record")
	// ErrWALField: a field cannot be encoded (e.g. a unit with End < Start).
	ErrWALField = errors.New("models: WAL field out of range")
)

// Source names where a batch came from (a folder file, a chat, the worker).
type Source struct {
	ID    uint64
	Kind  uint8 // SourceChat | SourceFile | SourceWorker
	Title string
	Path  string
}

// Source kinds.
const (
	SourceChat   uint8 = 1
	SourceFile   uint8 = 2
	SourceWorker uint8 = 3
)

// WALBegin opens a batch. Epoch is assigned by the WAL when the batch is appended.
type WALBegin struct {
	Epoch  Epoch
	Source Source
	Member uint32 // contributor (member id)
	TimeMs int64
}

// WALBlock is the UnitAppend record: one content block (<= 128 tokens in practice).
type WALBlock struct {
	ID         BlockID
	Tokens     []int32
	SrcVersion uint64 // version of the source the tokens were read from
	Pos0       uint64 // position of the first token inside the source
	Level      uint8
	Ctx        uint32 // number of leading tokens that are overlap context
}

// WALUnit is the final form of one structure unit.
type WALUnit struct {
	ID         UnitID
	Start, End uint64   // stream offsets, End >= Start
	Cent       []uint16 // centroid as half-float bits (dim = len)
	Rare       []uint32 // rare term ids
}

// WALEdge is one edge with its absolute channel values after the update (half-float bits).
type WALEdge struct {
	U, V UnitID
	Ch   [4]uint16
}

// WALVocab adds the words First, First+1, ... to the vocabulary.
type WALVocab struct {
	First uint32
	Words []string
}

// WALMark is a turn boundary at stream position Pos.
type WALMark struct{ Pos uint64 }

// Revert spec kinds.
const (
	RevertToEpoch   uint8 = 1
	RevertToTime    uint8 = 2
	RevertContrib   uint8 = 3
	RevertSource    uint8 = 4
	RevertRefs      uint8 = 5
	revertKindFirst       = RevertToEpoch
	revertKindLast        = RevertRefs
)

// RevertSpec selects what a tombstone or revert request removes.
type RevertSpec struct {
	Kind   uint8
	Epoch  Epoch  // RevertToEpoch: everything committed after this epoch
	TimeMs int64  // RevertToTime
	Member uint32 // RevertContrib
	Source uint64 // RevertSource
}

// WALTombstone withdraws visibility from Refs (and whatever Spec selects) for all snapshots of epoch >= the batch epoch.
type WALTombstone struct {
	Spec RevertSpec
	Refs []BlockID
}

// WALRawSub is a sub-record with an unknown tag, kept verbatim.
type WALRawSub struct {
	Tag, Ver uint8
	Body     []byte
}

// WALBatch is one decoded/encodable batch record.
type WALBatch struct {
	Begin      WALBegin
	Vocab      []WALVocab
	Blocks     []WALBlock
	Units      []WALUnit
	Edges      []WALEdge
	Ckpt       []byte
	HasCkpt    bool
	Marks      []WALMark
	Tombstones []WALTombstone
	Unknown    []WALRawSub
}

// Tokens is the number of content tokens in the batch.
func (b *WALBatch) Tokens() int {
	n := 0
	for i := range b.Blocks {
		n += len(b.Blocks[i].Tokens)
	}
	return n
}

// CentHalf converts a float32 vector to the half-float bits of WALUnit.Cent.
func CentHalf(v []float32) []uint16 {
	h := make([]uint16, len(v))
	fp16.FromFloat32s(h, v)
	return h
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// encoding

func appendUv(dst []byte, v uint64) []byte { return binary.AppendUvarint(dst, v) }
func appendSv(dst []byte, v int64) []byte  { return binary.AppendVarint(dst, v) }
func appendStr(dst []byte, s string) []byte {
	dst = binary.AppendUvarint(dst, uint64(len(s)))
	return append(dst, s...)
}
func appendSub(dst []byte, tag, ver uint8, body []byte) []byte {
	dst = append(dst, tag, ver)
	dst = binary.AppendUvarint(dst, uint64(len(body)))
	return append(dst, body...)
}
func appendHalf(dst []byte, h uint16) []byte { return append(dst, intconv.Wrap[byte](h), byte(h>>8)) }

func appendSource(dst []byte, s Source) []byte {
	dst = appendUv(dst, s.ID)
	dst = append(dst, s.Kind)
	dst = appendStr(dst, s.Title)
	return appendStr(dst, s.Path)
}

func bodyBegin(b WALBegin) []byte {
	var o []byte
	o = appendUv(o, uint64(b.Epoch))
	o = appendSource(o, b.Source)
	o = appendUv(o, uint64(b.Member))
	return appendSv(o, b.TimeMs)
}

func bodyBlock(b *WALBlock) []byte {
	o := make([]byte, 0, 16+2*len(b.Tokens))
	o = appendUv(o, uint64(b.ID))
	o = appendUv(o, b.SrcVersion)
	o = appendUv(o, b.Pos0)
	o = append(o, b.Level)
	o = appendUv(o, uint64(b.Ctx))
	o = appendUv(o, uint64(len(b.Tokens)))
	for _, t := range b.Tokens {
		o = appendUv(o, uint64(intconv.Wrap[uint32](t)))
	}
	return o
}

func bodyUnit(u *WALUnit) ([]byte, error) {
	if u.End < u.Start {
		return nil, fmt.Errorf("%w: unit %d ends (%d) before it starts (%d)", ErrWALField, u.ID, u.End, u.Start)
	}
	o := make([]byte, 0, 24+2*len(u.Cent)+2*len(u.Rare))
	o = appendUv(o, uint64(u.ID))
	o = appendUv(o, u.Start)
	o = appendUv(o, u.End-u.Start)
	o = appendUv(o, uint64(len(u.Cent)))
	for _, h := range u.Cent {
		o = appendHalf(o, h)
	}
	o = appendUv(o, uint64(len(u.Rare)))
	for _, r := range u.Rare {
		o = appendUv(o, uint64(r))
	}
	return o, nil
}

func bodyEdges(es []WALEdge) []byte {
	o := make([]byte, 0, 4+12*len(es))
	o = appendUv(o, uint64(len(es)))
	for _, e := range es {
		o = appendUv(o, uint64(e.U))
		o = appendSv(o, intconv.Wrap[int64](uint64(e.V)-uint64(e.U))) // wrapping difference: deterministic for every pair
		for _, h := range e.Ch {
			o = appendHalf(o, h)
		}
	}
	return o
}

func bodyVocab(v WALVocab) []byte {
	var o []byte
	o = appendUv(o, uint64(v.First))
	o = appendUv(o, uint64(len(v.Words)))
	for _, w := range v.Words {
		o = appendStr(o, w)
	}
	return o
}

func bodyBytes(p []byte) []byte { return append(appendUv(nil, uint64(len(p))), p...) }
func bodyMark(m WALMark) []byte { return appendUv(nil, m.Pos) }

func appendSpec(o []byte, s RevertSpec) []byte {
	o = append(o, s.Kind)
	o = appendUv(o, uint64(s.Epoch))
	o = appendSv(o, s.TimeMs)
	o = appendUv(o, uint64(s.Member))
	return appendUv(o, s.Source)
}

func bodyTombstone(t *WALTombstone) ([]byte, error) {
	if t.Spec.Kind < revertKindFirst || t.Spec.Kind > revertKindLast {
		return nil, fmt.Errorf("%w: revert kind %d", ErrWALField, t.Spec.Kind)
	}
	o := appendSpec(nil, t.Spec)
	o = appendUv(o, uint64(len(t.Refs)))
	for _, r := range t.Refs {
		o = appendUv(o, uint64(r))
	}
	return o, nil
}

func bodyCommit(epoch Epoch, subs int) []byte {
	return appendUv(appendUv(nil, uint64(epoch)), intconv.To[uint64](subs))
}

// EncodeWALBatch encodes b deterministically (canonical sub-record order). It does not assign the epoch.
func EncodeWALBatch(b *WALBatch) ([]byte, error) {
	out := make([]byte, 0, 64+8*b.Tokens())
	out = append(out, WALLayoutV1)
	subs := 0
	add := func(tag uint8, body []byte) { out = appendSub(out, tag, SubVer1, body); subs++ }
	add(TagBatchBegin, bodyBegin(b.Begin))
	for _, v := range b.Vocab {
		add(TagVocab, bodyVocab(v))
	}
	for i := range b.Blocks {
		add(TagBlock, bodyBlock(&b.Blocks[i]))
	}
	for i := range b.Units {
		body, err := bodyUnit(&b.Units[i])
		if err != nil {
			return nil, err
		}
		add(TagUnitFinal, body)
	}
	if len(b.Edges) > 0 {
		add(TagEdges, bodyEdges(b.Edges))
	}
	if b.HasCkpt {
		add(TagFillerCkpt, bodyBytes(b.Ckpt))
	}
	for _, m := range b.Marks {
		add(TagMark, bodyMark(m))
	}
	for i := range b.Tombstones {
		body, err := bodyTombstone(&b.Tombstones[i])
		if err != nil {
			return nil, err
		}
		add(TagTombstone, body)
	}
	for _, u := range b.Unknown {
		if u.Tag == 0 || u.Tag == TagBatchBegin || u.Tag == TagBatchCommit {
			return nil, fmt.Errorf("%w: raw sub-record with tag %d", ErrWALField, u.Tag)
		}
		out = appendSub(out, u.Tag, u.Ver, u.Body)
		subs++
	}
	out = appendSub(out, TagBatchCommit, SubVer1, bodyCommit(b.Begin.Epoch, subs))
	if len(out) > WALMaxRecordBytes {
		return nil, fmt.Errorf("%w: batch of %d bytes exceeds %d", ErrWALField, len(out), WALMaxRecordBytes)
	}
	return out, nil
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// decoding

type walReader struct {
	b   []byte
	p   int
	err error
}

func (r *walReader) fail(format string, a ...any) {
	if r.err == nil {
		r.err = fmt.Errorf("%w: %s (at byte %d)", ErrWALCorrupt, fmt.Sprintf(format, a...), r.p)
	}
}
func (r *walReader) left() int { return len(r.b) - r.p }
func (r *walReader) byte() byte {
	if r.err != nil || r.left() < 1 {
		r.fail("truncated")
		return 0
	}
	c := r.b[r.p]
	r.p++
	return c
}
func (r *walReader) uvarint() uint64 {
	if r.err != nil {
		return 0
	}
	v, n := binary.Uvarint(r.b[r.p:])
	if n <= 0 {
		r.fail("bad uvarint")
		return 0
	}
	r.p += n
	return v
}
func (r *walReader) svarint() int64 {
	if r.err != nil {
		return 0
	}
	v, n := binary.Varint(r.b[r.p:])
	if n <= 0 {
		r.fail("bad varint")
		return 0
	}
	r.p += n
	return v
}
func (r *walReader) u32(what string) uint32 {
	v := r.uvarint()
	if v > 1<<32-1 {
		r.fail("%s does not fit 32 bits", what)
		return 0
	}
	return uint32(v)
}
func (r *walReader) take(n uint64) []byte {
	if r.err != nil {
		return nil
	}
	if n > intconv.To[uint64](r.left()) {
		r.fail("length %d exceeds the %d bytes left", n, r.left())
		return nil
	}
	s := r.b[r.p : r.p+intconv.To[int](n)]
	r.p += intconv.To[int](n)
	return s
}
func (r *walReader) str() string { return string(r.take(r.uvarint())) }
func (r *walReader) half() uint16 {
	s := r.take(2)
	if s == nil {
		return 0
	}
	return uint16(s[0]) | uint16(s[1])<<8
}

// count reads an element count and rejects counts that cannot fit in the remaining bytes (min bytes per element), so a damaged length never allocates.
func (r *walReader) count(minElem int) int {
	n := r.uvarint()
	if r.err != nil {
		return 0
	}
	if n > intconv.To[uint64](r.left()/minElem) {
		r.fail("count %d exceeds the %d bytes left", n, r.left())
		return 0
	}
	return intconv.To[int](n)
}

// end finishes a body: with the known version every byte must be consumed; a newer version may carry appended fields.
func (r *walReader) end(ver uint8) {
	if r.err == nil && ver <= SubVer1 && r.left() != 0 {
		r.fail("%d trailing bytes in a version %d body", r.left(), ver)
	}
}

func readSource(r *walReader) Source {
	var s Source
	s.ID = r.uvarint()
	s.Kind = r.byte()
	s.Title = r.str()
	s.Path = r.str()
	return s
}

func readSpec(r *walReader) RevertSpec {
	var s RevertSpec
	s.Kind = r.byte()
	s.Epoch = Epoch(r.uvarint())
	s.TimeMs = r.svarint()
	s.Member = r.u32("member")
	s.Source = r.uvarint()
	if r.err == nil && (s.Kind < revertKindFirst || s.Kind > revertKindLast) {
		r.fail("revert kind %d", s.Kind)
	}
	return s
}

// DecodeWALBatch decodes one batch record. The sub-records must start with BatchBegin, end with a BatchCommit whose epoch and count match, and nothing may follow.
func DecodeWALBatch(p []byte) (*WALBatch, error) {
	if len(p) > WALMaxRecordBytes {
		return nil, fmt.Errorf("%w: record of %d bytes", ErrWALCorrupt, len(p))
	}
	r := &walReader{b: p}
	if lay := r.byte(); r.err == nil && lay != WALLayoutV1 {
		return nil, fmt.Errorf("%w: layout %d (this build reads %d)", ErrWALCorrupt, lay, WALLayoutV1)
	}
	b := &WALBatch{}
	subs := 0
	committed := false
	for r.err == nil && r.left() > 0 && !committed {
		tag := r.byte()
		ver := r.byte()
		body := r.take(r.uvarint())
		if r.err != nil {
			break
		}
		if ver == 0 || tag == 0 {
			r.fail("sub-record tag %d ver %d", tag, ver)
			break
		}
		if subs == 0 && tag != TagBatchBegin {
			r.fail("first sub-record is tag %d, not BatchBegin", tag)
			break
		}
		br := &walReader{b: body}
		switch tag {
		case TagBatchBegin:
			if subs != 0 {
				br.fail("second BatchBegin")
				break
			}
			b.Begin.Epoch = Epoch(br.uvarint())
			b.Begin.Source = readSource(br)
			b.Begin.Member = br.u32("member")
			b.Begin.TimeMs = br.svarint()
		case TagBlock:
			var x WALBlock
			x.ID = BlockID(br.uvarint())
			x.SrcVersion = br.uvarint()
			x.Pos0 = br.uvarint()
			x.Level = br.byte()
			x.Ctx = br.u32("ctx")
			if n := br.count(1); n > 0 {
				x.Tokens = make([]int32, n)
				for i := range x.Tokens {
					x.Tokens[i] = intconv.Wrap[int32](br.u32("token"))
				}
			}
			b.Blocks = append(b.Blocks, x)
		case TagUnitFinal:
			var x WALUnit
			x.ID = UnitID(br.uvarint())
			x.Start = br.uvarint()
			ln := br.uvarint()
			if br.err == nil && x.Start+ln < x.Start {
				br.fail("unit bounds overflow")
			}
			x.End = x.Start + ln
			if n := br.count(2); n > 0 {
				x.Cent = make([]uint16, n)
				for i := range x.Cent {
					x.Cent[i] = br.half()
				}
			}
			if n := br.count(1); n > 0 {
				x.Rare = make([]uint32, n)
				for i := range x.Rare {
					x.Rare[i] = br.u32("rare term")
				}
			}
			b.Units = append(b.Units, x)
		case TagEdges:
			n := br.count(10)
			for i := 0; i < n && br.err == nil; i++ {
				var e WALEdge
				e.U = UnitID(br.uvarint())
				e.V = UnitID(uint64(e.U) + intconv.Wrap[uint64](br.svarint()))
				for c := range e.Ch {
					e.Ch[c] = br.half()
				}
				b.Edges = append(b.Edges, e)
			}
		case TagVocab:
			var x WALVocab
			x.First = br.u32("first word id")
			if n := br.count(1); n > 0 {
				x.Words = make([]string, n)
				for i := range x.Words {
					x.Words[i] = br.str()
				}
			}
			b.Vocab = append(b.Vocab, x)
		case TagFillerCkpt:
			if b.HasCkpt {
				br.fail("second FillerCkpt")
				break
			}
			b.HasCkpt = true
			if s := br.take(br.uvarint()); len(s) > 0 {
				b.Ckpt = append([]byte(nil), s...)
			}
		case TagMark:
			b.Marks = append(b.Marks, WALMark{Pos: br.uvarint()})
		case TagTombstone:
			var x WALTombstone
			x.Spec = readSpec(br)
			if n := br.count(1); n > 0 {
				x.Refs = make([]BlockID, n)
				for i := range x.Refs {
					x.Refs[i] = BlockID(br.uvarint())
				}
			}
			b.Tombstones = append(b.Tombstones, x)
		case TagBatchCommit:
			ep := Epoch(br.uvarint())
			n := br.uvarint()
			br.end(ver)
			if br.err == nil && (ep != b.Begin.Epoch || n != uint64(subs)) {
				br.fail("commit says epoch %d after %d sub-records, begin said epoch %d after %d", ep, n, b.Begin.Epoch, subs)
			}
			committed = true
		default:
			b.Unknown = append(b.Unknown, WALRawSub{Tag: tag, Ver: ver, Body: append([]byte(nil), body...)})
			br = &walReader{}
		}
		if tag != TagBatchCommit {
			br.end(ver)
		}
		if br.err != nil {
			r.err = br.err
			break
		}
		subs++
	}
	if r.err != nil {
		return nil, r.err
	}
	if !committed {
		return nil, fmt.Errorf("%w: no BatchCommit", ErrWALCorrupt)
	}
	if r.left() != 0 {
		return nil, fmt.Errorf("%w: %d bytes after BatchCommit", ErrWALCorrupt, r.left())
	}
	return b, nil
}
