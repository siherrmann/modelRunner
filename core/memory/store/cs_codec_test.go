package store

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
)

// uvDec is a decoder over the given unsigned values.
func uvDec(vs ...uint64) *dec {
	var e enc
	for _, v := range vs {
		e.uv(v)
	}
	return newDec(e.b)
}

func TestDec_max(t *testing.T) {
	t.Run("at the limit", func(t *testing.T) {
		d := uvDec(5)
		assert.Equal(t, uint64(5), d.max(5))
		assert.NoError(t, d.err)
	})
	t.Run("above the limit ends the decoding", func(t *testing.T) {
		d := uvDec(6, 1)
		assert.Zero(t, d.max(5))
		assert.ErrorIs(t, d.err, errShort)
		assert.True(t, d.done())
	})
}

func TestDec_int(t *testing.T) {
	t.Run("value", func(t *testing.T) { assert.Equal(t, 300, uvDec(300).int()) })
	t.Run("value above the signed range", func(t *testing.T) {
		d := uvDec(math.MaxUint64)
		assert.Zero(t, d.int())
		assert.ErrorIs(t, d.err, errShort)
	})
}

func TestDec_u16(t *testing.T) {
	t.Run("value", func(t *testing.T) { assert.Equal(t, uint16(math.MaxUint16), uvDec(math.MaxUint16).u16()) })
	t.Run("too large", func(t *testing.T) {
		d := uvDec(math.MaxUint16 + 1)
		assert.Zero(t, d.u16())
		assert.ErrorIs(t, d.err, errShort)
	})
}

func TestDec_u32(t *testing.T) {
	t.Run("value", func(t *testing.T) { assert.Equal(t, uint32(math.MaxUint32), uvDec(math.MaxUint32).u32()) })
	t.Run("too large", func(t *testing.T) {
		d := uvDec(math.MaxUint32 + 1)
		assert.Zero(t, d.u32())
		assert.ErrorIs(t, d.err, errShort)
	})
}

func TestDec_tok(t *testing.T) {
	t.Run("negative token", func(t *testing.T) { assert.Equal(t, int32(-1), uvDec(math.MaxUint32).tok()) })
}

func TestDec_i32(t *testing.T) {
	t.Run("positive", func(t *testing.T) { assert.Equal(t, int32(7), uvDec(7).i32()) })
	t.Run("negative, sign extended", func(t *testing.T) { assert.Equal(t, int32(-2), uvDec(math.MaxUint64-1).i32()) })
	t.Run("too large", func(t *testing.T) {
		d := uvDec(math.MaxInt32 + 1)
		assert.Zero(t, d.i32())
		assert.ErrorIs(t, d.err, errShort)
	})
}

func TestDec_take(t *testing.T) {
	t.Run("a length near the end of the integer range", func(t *testing.T) {
		d := uvDec(1, 2)
		d.i = 1
		assert.Nil(t, d.take(math.MaxInt))
		assert.ErrorIs(t, d.err, errShort)
	})
}

func TestEnc_uv(t *testing.T) {
	t.Run("bytes", func(t *testing.T) {
		var e enc
		e.uv(300)
		assert.Equal(t, []byte{0xac, 0x02}, e.b)
	})
}

func TestEnc_sv(t *testing.T) {
	t.Run("bytes", func(t *testing.T) {
		var e enc
		e.sv(-2)
		assert.Equal(t, []byte{3}, e.b)
	})
}

func TestEnc_u8(t *testing.T) {
	t.Run("bytes", func(t *testing.T) {
		var e enc
		e.u8(7)
		assert.Equal(t, []byte{7}, e.b)
	})
}

func TestEnc_str(t *testing.T) {
	t.Run("bytes", func(t *testing.T) {
		var e enc
		e.str("ab")
		assert.Equal(t, []byte{2, 'a', 'b'}, e.b)
	})
}

func TestEnc_raw(t *testing.T) {
	t.Run("bytes", func(t *testing.T) {
		var e enc
		e.raw([]byte{1, 2})
		assert.Equal(t, []byte{1, 2}, e.b)
	})
}

func TestEnc_u64le(t *testing.T) {
	t.Run("bytes", func(t *testing.T) {
		var e enc
		e.u64le(258)
		assert.Equal(t, []byte{2, 1, 0, 0, 0, 0, 0, 0}, e.b)
	})
}

func TestEnc_f32(t *testing.T) {
	t.Run("bytes", func(t *testing.T) {
		var e enc
		e.f32(1)
		assert.Equal(t, []byte{0, 0, 0x80, 0x3f}, e.b)
	})
}

func TestDec_uv(t *testing.T) {
	t.Run("value", func(t *testing.T) {
		d := newDec([]byte{0xac, 0x02})
		assert.Equal(t, uint64(300), d.uv())
		assert.NoError(t, d.err)
		assert.True(t, d.done())
	})
	t.Run("truncated record", func(t *testing.T) {
		d := newDec([]byte{0xac, 0x02}[:1])
		assert.Zero(t, d.uv())
		assert.ErrorIs(t, d.err, errShort)
	})
}

func TestDec_sv(t *testing.T) {
	t.Run("value", func(t *testing.T) {
		d := newDec([]byte{0xab, 0x02})
		assert.Equal(t, int64(-150), d.sv())
		assert.NoError(t, d.err)
		assert.True(t, d.done())
	})
	t.Run("truncated record", func(t *testing.T) {
		d := newDec([]byte{0xab, 0x02}[:1])
		assert.Zero(t, d.sv())
		assert.ErrorIs(t, d.err, errShort)
	})
}

func TestDec_u8(t *testing.T) {
	t.Run("value", func(t *testing.T) {
		d := newDec([]byte{7})
		assert.Equal(t, byte(7), d.u8())
		assert.NoError(t, d.err)
		assert.True(t, d.done())
	})
	t.Run("truncated record", func(t *testing.T) {
		d := newDec([]byte{7}[:0])
		assert.Zero(t, d.u8())
		assert.ErrorIs(t, d.err, errShort)
	})
}

func TestDec_str(t *testing.T) {
	t.Run("value", func(t *testing.T) {
		d := newDec([]byte{2, 'a', 'b'})
		assert.Equal(t, "ab", d.str())
		assert.NoError(t, d.err)
		assert.True(t, d.done())
	})
	t.Run("truncated record", func(t *testing.T) {
		d := newDec([]byte{2, 'a', 'b'}[:2])
		assert.Zero(t, d.str())
		assert.ErrorIs(t, d.err, errShort)
	})
}

func TestDec_u64le(t *testing.T) {
	t.Run("value", func(t *testing.T) {
		d := newDec([]byte{2, 1, 0, 0, 0, 0, 0, 0})
		assert.Equal(t, uint64(258), d.u64le())
		assert.NoError(t, d.err)
		assert.True(t, d.done())
	})
	t.Run("truncated record", func(t *testing.T) {
		d := newDec([]byte{2, 1, 0, 0, 0, 0, 0, 0}[:7])
		assert.Zero(t, d.u64le())
		assert.ErrorIs(t, d.err, errShort)
	})
}

func TestDec_f32(t *testing.T) {
	t.Run("value", func(t *testing.T) {
		d := newDec([]byte{0, 0, 0x80, 0x3f})
		assert.Equal(t, float32(1), d.f32())
		assert.NoError(t, d.err)
		assert.True(t, d.done())
	})
	t.Run("truncated record", func(t *testing.T) {
		d := newDec([]byte{0, 0, 0x80, 0x3f}[:3])
		assert.Zero(t, d.f32())
		assert.ErrorIs(t, d.err, errShort)
	})
}

func TestNewDec(t *testing.T) {
	t.Run("state", func(t *testing.T) {
		d := newDec([]byte{1})
		assert.False(t, d.done())
		assert.NoError(t, d.err)
	})
}

func TestDec_fail(t *testing.T) {
	t.Run("state", func(t *testing.T) {
		d := newDec([]byte{1, 2})
		d.fail()
		assert.ErrorIs(t, d.err, errShort)
		assert.True(t, d.done())
	})
}

func TestDec_done(t *testing.T) {
	t.Run("state", func(t *testing.T) {
		assert.True(t, newDec(nil).done())
		assert.False(t, newDec([]byte{1}).done())
	})
}

func TestKey64(t *testing.T) {
	t.Run("big endian", func(t *testing.T) {
		assert.Equal(t, []byte{0, 0, 0, 0, 0, 0, 1, 2}, key64(258))
	})
}

func TestKey32(t *testing.T) {
	t.Run("big endian", func(t *testing.T) {
		assert.Equal(t, []byte{0, 0, 1, 2}, key32(258))
	})
}

func TestKey64x32(t *testing.T) {
	t.Run("big endian", func(t *testing.T) {
		assert.Equal(t, []byte{0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 2}, key64x32(1, 2))
	})
}

func TestKey64x64x32(t *testing.T) {
	t.Run("big endian", func(t *testing.T) {
		assert.Equal(t, append(key64(1), key64x32(2, 3)...), key64x64x32(1, 2, 3))
	})
}

func TestUnkey64(t *testing.T) {
	t.Run("round trip", func(t *testing.T) {
		assert.Equal(t, uint64(math.MaxUint64-1), unkey64(key64(math.MaxUint64-1)))
	})
}

func TestUnkey32(t *testing.T) {
	t.Run("round trip", func(t *testing.T) {
		assert.Equal(t, uint32(math.MaxUint32-1), unkey32(key32(math.MaxUint32-1)))
	})
}
