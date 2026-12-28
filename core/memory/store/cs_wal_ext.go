package store

import (
	"fmt"

	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// cs_wal_ext.go: the PRIVATE sub-records the content engine puts into a WAL batch next to the standard ones of models/wal.go. They travel as
// models.WALRawSub (tags >= 32 are store-private: the models codec keeps unknown tags verbatim and writes them back), so the public WAL contract
// and its golden files stay untouched. Every body starts with its own version byte of the sub-record (the WALRawSub.Ver carries the same value);
// new fields are only ever appended.

// Private tags.
const (
	tagFeed        uint8 = 32 // structure feed: per block the word ids (struct.go)
	tagRefs        uint8 = 33 // dedup re-writes: blocks that gain a reference of the batch's source
	tagStream      uint8 = 34 // stream events of a personal principal (stream.go)
	tagProvRaw     uint8 = 35 // re-attributed provenance records with their ORIGINAL epoch (rollback)
	tagSummary     uint8 = 37 // structure: summary units (struct.go)
	tagStructState uint8 = 38 // structure: state counters (struct.go)
	tagUnitBlocks  uint8 = 39 // structure: the source blocks of the final units (struct.go)
	tagPurge       uint8 = 40 // structure: units and words removed by a revert (struct.go)
)

func rawSub(tag uint8, body []byte) models.WALRawSub {
	return models.WALRawSub{Tag: tag, Ver: models.SubVer1, Body: body}
}

// findSubs returns the bodies of all private sub-records with the tag, in batch order.
func findSubs(b *models.WALBatch, tag uint8) [][]byte {
	var out [][]byte
	for i := range b.Unknown {
		if b.Unknown[i].Tag == tag {
			out = append(out, b.Unknown[i].Body)
		}
	}
	return out
}

// ---- refs: [(block, version)] for the batch's source ----

type blockRef struct {
	id  models.BlockID
	ver uint32
}

func encRefs(refs []blockRef) models.WALRawSub {
	var e enc
	e.uv(uint64(len(refs)))
	for _, r := range refs {
		e.uv(uint64(r.id))
		e.uv(uint64(r.ver))
	}
	return rawSub(tagRefs, e.b)
}

func decRefs(body []byte) ([]blockRef, error) {
	d := newDec(body)
	n := d.int()
	if n < 0 || n > len(body) {
		return nil, errShort
	}
	out := make([]blockRef, 0, n)
	for i := 0; i < n; i++ {
		id, ver := d.uv(), d.u32()
		out = append(out, blockRef{models.BlockID(id), ver})
	}
	return out, d.err
}

// ---- raw provenance: records with explicit epoch ----

func encProvRaw(recs []models.ProvRec) models.WALRawSub {
	var e enc
	e.uv(uint64(len(recs)))
	for _, r := range recs {
		e.u8(byte(r.Kind))
		e.uv(uint64(r.Member))
		e.uv(r.Seq)
		e.uv(uint64(r.Ref))
		e.sv(r.TimeMs)
	}
	return rawSub(tagProvRaw, e.b)
}

func decProvRaw(body []byte) ([]models.ProvRec, error) {
	d := newDec(body)
	n := d.int()
	if n < 0 || n > len(body) {
		return nil, errShort
	}
	out := make([]models.ProvRec, 0, n)
	for i := 0; i < n; i++ {
		var r models.ProvRec
		r.Kind = models.ProvKind(d.u8())
		r.Member = d.u32()
		r.Seq = d.uv()
		r.Ref = models.Ref(d.uv())
		r.TimeMs = d.sv()
		out = append(out, r)
	}
	return out, d.err
}

// ---- provenance value in prov.run ----

func encProvVal(r models.ProvRec) []byte {
	var e enc
	e.u8(byte(r.Kind))
	e.uv(uint64(r.Member))
	e.uv(r.Seq)
	e.uv(uint64(r.Ref))
	e.sv(r.TimeMs)
	return e.b
}

func decProvVal(b []byte) (models.ProvRec, error) {
	d := newDec(b)
	var r models.ProvRec
	r.Kind = models.ProvKind(d.u8())
	r.Member = d.u32()
	r.Seq = d.uv()
	r.Ref = models.Ref(d.uv())
	r.TimeMs = d.sv()
	return r, d.err
}

// ---- stream events ----

// Stream event kinds.
const (
	evTokens   uint8 = 1 // tokens appended to the stream log at offset a
	evTurn     uint8 = 2 // one exchange (JSON in s)
	evState    uint8 = 3 // hot window start a
	evTruncate uint8 = 4 // rollback: log cut to a tokens, a turns kept (b), hot window start c
)

type streamEv struct {
	epoch models.Epoch
	i     uint32
	kind  uint8
	a, b  int64
	c     int64
	toks  []int32
	s     string
}

func (v *streamEv) put(e *enc) {
	e.u8(v.kind)
	e.uv(intconv.Wrap[uint64](v.a))
	e.uv(intconv.Wrap[uint64](v.b))
	e.uv(intconv.Wrap[uint64](v.c))
	e.uv(uint64(len(v.toks)))
	for _, t := range v.toks {
		e.uv(uint64(intconv.Wrap[uint32](t)))
	}
	e.str(v.s)
}

func (v *streamEv) get(d *dec) {
	v.kind = d.u8()
	v.a, v.b, v.c = intconv.Wrap[int64](d.uv()), intconv.Wrap[int64](d.uv()), intconv.Wrap[int64](d.uv())
	n := d.int()
	if n < 0 || n > len(d.b) {
		d.fail()
		return
	}
	if n > 0 {
		v.toks = make([]int32, n)
		for i := range v.toks {
			v.toks[i] = d.tok()
		}
	}
	v.s = d.str()
}

func encStream(evs []streamEv) models.WALRawSub {
	var e enc
	e.uv(uint64(len(evs)))
	for i := range evs {
		evs[i].put(&e)
	}
	return rawSub(tagStream, e.b)
}

func decStream(body []byte) ([]streamEv, error) {
	d := newDec(body)
	n := d.int()
	if n < 0 || n > len(body) {
		return nil, errShort
	}
	out := make([]streamEv, n)
	for i := range out {
		out[i].get(d)
	}
	if d.err != nil {
		return nil, fmt.Errorf("store: stream sub-record: %w", d.err)
	}
	return out, nil
}
