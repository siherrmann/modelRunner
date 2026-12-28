package store

import (
	"encoding/binary"
	"errors"
	"math"

	"github.com/siherrmann/modelrunner/core/intconv"
)

// cs_codec.go: the small byte codec of the store/2 run files and of the private WAL sub-records (uvarint / zigzag varint / length-prefixed strings,
// big-endian fixed keys). Decoders carry a sticky error: one check at the end instead of one per field.

var errShort = errors.New("store: truncated record")

type enc struct{ b []byte }

func (e *enc) uv(v uint64)  { e.b = binary.AppendUvarint(e.b, v) }
func (e *enc) sv(v int64)   { e.b = binary.AppendVarint(e.b, v) }
func (e *enc) u8(v byte)    { e.b = append(e.b, v) }
func (e *enc) str(s string) { e.uv(uint64(len(s))); e.b = append(e.b, s...) }
func (e *enc) raw(p []byte) { e.b = append(e.b, p...) }
func (e *enc) u64le(v uint64) {
	e.b = binary.LittleEndian.AppendUint64(e.b, v)
}
func (e *enc) f32(v float32) { e.b = binary.LittleEndian.AppendUint32(e.b, math.Float32bits(v)) }

type dec struct {
	b   []byte
	i   int
	err error
}

func newDec(b []byte) *dec { return &dec{b: b} }

func (d *dec) fail() { d.err = errShort; d.i = len(d.b) }

func (d *dec) uv() uint64 {
	v, n := binary.Uvarint(d.b[d.i:])
	if n <= 0 {
		d.fail()
		return 0
	}
	d.i += n
	return v
}

// max reads an unsigned value and fails when it is above limit.
func (d *dec) max(limit uint64) uint64 {
	v := d.uv()
	if v > limit {
		d.fail()
		return 0
	}
	return v
}

// int reads a count or a length.
func (d *dec) int() int { return intconv.To[int](d.max(math.MaxInt)) }

func (d *dec) u16() uint16 { return intconv.To[uint16](d.max(math.MaxUint16)) }
func (d *dec) u32() uint32 { return intconv.To[uint32](d.max(math.MaxUint32)) }

// tok reads a signed 32 bit value written as its unsigned form (token ids).
func (d *dec) tok() int32 { return intconv.Wrap[int32](d.u32()) }

// i32 reads a signed 32 bit value written sign extended to 64 bits (unit ids, block offsets).
func (d *dec) i32() int32 {
	v, ok := intconv.Try[int32](intconv.Wrap[int64](d.uv()))
	if !ok {
		d.fail()
		return 0
	}
	return v
}

func (d *dec) sv() int64 {
	v, n := binary.Varint(d.b[d.i:])
	if n <= 0 {
		d.fail()
		return 0
	}
	d.i += n
	return v
}

func (d *dec) u8() byte {
	if d.i >= len(d.b) {
		d.fail()
		return 0
	}
	v := d.b[d.i]
	d.i++
	return v
}

func (d *dec) take(n int) []byte {
	if n < 0 || n > len(d.b)-d.i {
		d.fail()
		return nil
	}
	p := d.b[d.i : d.i+n]
	d.i += n
	return p
}

func (d *dec) str() string { return string(d.take(d.int())) }
func (d *dec) u64le() uint64 {
	p := d.take(8)
	if p == nil {
		return 0
	}
	return binary.LittleEndian.Uint64(p)
}
func (d *dec) f32() float32 {
	p := d.take(4)
	if p == nil {
		return 0
	}
	return math.Float32frombits(binary.LittleEndian.Uint32(p))
}
func (d *dec) done() bool { return d.i >= len(d.b) }

// ---- fixed-width big-endian run keys (sorted order = numeric order) ----

func key64(v uint64) []byte { return binary.BigEndian.AppendUint64(nil, v) }
func key32(v uint32) []byte { return binary.BigEndian.AppendUint32(nil, v) }
func key64x32(a uint64, b uint32) []byte {
	return binary.BigEndian.AppendUint32(binary.BigEndian.AppendUint64(nil, a), b)
}
func key64x64x32(a, b uint64, c uint32) []byte {
	k := binary.BigEndian.AppendUint64(nil, a)
	k = binary.BigEndian.AppendUint64(k, b)
	return binary.BigEndian.AppendUint32(k, c)
}
func unkey64(k []byte) uint64 { return binary.BigEndian.Uint64(k) }
func unkey32(k []byte) uint32 { return binary.BigEndian.Uint32(k) }
