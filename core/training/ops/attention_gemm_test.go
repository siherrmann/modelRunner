package ops

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestAttention_keyRange(t *testing.T) {
	const T = 12
	for name, a := range map[string]*Attention{
		"full attention":       {},
		"sliding window":       {Window: 4},
		"bidirectional window": {Window: 4, Bidirectional: true},
	} {
		t.Run(name+" covers what the rows of the chunk see and no more", func(t *testing.T) {
			for r0 := 0; r0 < T; r0 += 3 {
				lo, hi := T, 0
				for i := r0; i < r0+3; i++ {
					l, h := a.span(i, T)
					lo, hi = min(lo, l), max(hi, h)
				}
				gotLo, gotHi := a.keyRange(r0, r0+3, T)
				assert.Equal(t, []int{lo, hi}, []int{gotLo, gotHi}, "chunk at %d", r0)
			}
		})
	}
}

func TestAttention_chunkRows(t *testing.T) {
	t.Run("a short sequence uses the full chunk", func(t *testing.T) {
		assert.Equal(t, attChunkRows, (&Attention{NHeads: 8}).chunkRows(100))
	})
	t.Run("a long sequence halves the chunk until the scratch fits", func(t *testing.T) {
		a := &Attention{NHeads: 8}
		cr := a.chunkRows(20000)
		assert.LessOrEqual(t, 8*cr*20000, maxChunkScratch)
		assert.Greater(t, 8*2*cr*20000, maxChunkScratch)
	})
	t.Run("a window bounds the scratch by itself", func(t *testing.T) {
		assert.Equal(t, attChunkRows, (&Attention{NHeads: 8, Window: 512}).chunkRows(1<<20))
	})
	t.Run("never goes below 32 rows", func(t *testing.T) {
		assert.Equal(t, 32, (&Attention{NHeads: 64}).chunkRows(1<<20))
	})
}

func TestAttention_ReleaseDevice(t *testing.T) {
	a := &Attention{NHeads: 2, Sinks: []float32{1, 2}}
	t.Run("the sink tensor is a copy that is built once", func(t *testing.T) {
		s := a.sinkTensor()
		assert.Same(t, s, a.sinkTensor())
		assert.Equal(t, []float32{1, 2}, s.Data)
		s.Data[0] = 9
		assert.Equal(t, float32(1), a.Sinks[0])
	})
	t.Run("frees the device copy, also a second time", func(t *testing.T) {
		d := &fakeFlash{live: 1}
		s := a.sinkTensor()
		s.Home, s.Dev = d, true
		a.ReleaseDevice()
		a.ReleaseDevice()
		assert.Zero(t, d.live)
		assert.NotSame(t, s, a.sinkTensor())
	})
}
