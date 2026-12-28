package llm

import (
	"encoding/binary"
	"math"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
)

// TODO: add comment
func TestChoosePrefillTile(t *testing.T) {
	for _, tc := range []struct {
		name      string
		promptLen int
		maxRows   int
		want      int
	}{
		{"490-token prompt", 490, 512, 512},
		{"330-token prompt", 330, 512, 384},
		{"short prompt", 20, 512, 64},
		{"exactly one tile", 65, 512, 64},
		{"tight row ceiling", 490, 64, 64},
		{"ceiling under one tile row", 490, 40, 40},
		{"single-token prompt", 1, 512, 64},
		{"zero ceiling", 100, 0, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := choosePrefillTile(tc.promptLen, tc.maxRows); got != tc.want {
				require.Failf(t, "unexpected", "choosePrefillTile(%d, %d) = %d, want %d", tc.promptLen, tc.maxRows, got, tc.want)
			}
		})
	}

	// TODO: add comment
	t.Run("is optimal", func(t *testing.T) {
		const maxRows = 512
		for promptLen := 2; promptLen <= 4096; promptLen++ {
			got := choosePrefillTile(promptLen, maxRows)
			require.Falsef(t, got < 1 || got > maxRows, "promptLen=%d: tile %d out of range", promptLen, got)
			require.Equalf(t, 0, got%MMA_TILE_ROWS, "promptLen=%d: tile %d is not a multiple of %d", promptLen, got, MMA_TILE_ROWS)
			positions := promptLen - 1
			cost := func(tile int) int { return ((positions + tile - 1) / tile) * tile }
			for cand := MMA_TILE_ROWS; cand <= maxRows; cand += MMA_TILE_ROWS {
				require.Falsef(t, cost(cand) < cost(got), "promptLen=%d: chose %d (%d padded rows), but %d needs only %d", promptLen, got, cost(got), cand, cost(cand))
			}
		}
	})
}

// TODO: add comment
func TestBatchedStats_DecodeHostShare(t *testing.T) {
	t.Run("zero DecodeDur returns 0", func(t *testing.T) {
		s := BatchedStats{DecodeDur: 0, DecodeHostDur: 5 * time.Second}
		assert.Zero(t, s.DecodeHostShare())
	})
	t.Run("negative DecodeDur returns 0", func(t *testing.T) {
		s := BatchedStats{DecodeDur: -1, DecodeHostDur: 5 * time.Second}
		assert.Zero(t, s.DecodeHostShare())
	})
	t.Run("host time is a fraction of total decode time", func(t *testing.T) {
		s := BatchedStats{DecodeDur: 10 * time.Second, DecodeHostDur: 2500 * time.Millisecond}
		assert.InDelta(t, 0.25, s.DecodeHostShare(), 1e-9)
	})
	t.Run("all decode time spent on host is a share of 1", func(t *testing.T) {
		s := BatchedStats{DecodeDur: 4 * time.Second, DecodeHostDur: 4 * time.Second}
		assert.InDelta(t, 1.0, s.DecodeHostShare(), 1e-9)
	})
	t.Run("zero host time is a share of 0", func(t *testing.T) {
		s := BatchedStats{DecodeDur: 4 * time.Second, DecodeHostDur: 0}
		assert.Zero(t, s.DecodeHostShare())
	})
}

// TODO: add comment
func TestBatchedStats_PrefillTokPerSec(t *testing.T) {
	t.Run("zero PrefillDur returns 0", func(t *testing.T) {
		s := BatchedStats{PrefillTokens: 100, PrefillDur: 0}
		assert.Zero(t, s.PrefillTokPerSec())
	})
	t.Run("negative PrefillDur returns 0", func(t *testing.T) {
		s := BatchedStats{PrefillTokens: 100, PrefillDur: -1}
		assert.Zero(t, s.PrefillTokPerSec())
	})
	t.Run("computes tokens per second", func(t *testing.T) {
		s := BatchedStats{PrefillTokens: 1000, PrefillDur: 2 * time.Second}
		assert.InDelta(t, 500.0, s.PrefillTokPerSec(), 1e-9)
	})
	t.Run("zero tokens over measured time is 0 tok/s", func(t *testing.T) {
		s := BatchedStats{PrefillTokens: 0, PrefillDur: 2 * time.Second}
		assert.Zero(t, s.PrefillTokPerSec())
	})
}

// TODO: add comment
func TestBatchedStats_DecodeTokPerSec(t *testing.T) {
	t.Run("zero DecodeDur returns 0", func(t *testing.T) {
		s := BatchedStats{DecodeTokens: 100, DecodeDur: 0}
		assert.Zero(t, s.DecodeTokPerSec())
	})
	t.Run("negative DecodeDur returns 0", func(t *testing.T) {
		s := BatchedStats{DecodeTokens: 100, DecodeDur: -1}
		assert.Zero(t, s.DecodeTokPerSec())
	})
	t.Run("computes tokens per second", func(t *testing.T) {
		s := BatchedStats{DecodeTokens: 640, DecodeDur: 4 * time.Second}
		assert.InDelta(t, 160.0, s.DecodeTokPerSec(), 1e-9)
	})
	t.Run("zero tokens over measured time is 0 tok/s", func(t *testing.T) {
		s := BatchedStats{DecodeTokens: 0, DecodeDur: 4 * time.Second}
		assert.Zero(t, s.DecodeTokPerSec())
	})
}

func TestBatchedExtras_isMediaToken(t *testing.T) {
	t.Run("the image token matches", func(t *testing.T) {
		e := &BatchedExtras{ImageTokenID: 7}
		assert.True(t, e.isMediaToken(7))
		assert.False(t, e.isMediaToken(8))
	})
	t.Run("a negative image token matches nothing, not even -1 or 0", func(t *testing.T) {
		e := &BatchedExtras{ImageTokenID: -1}
		assert.False(t, e.isMediaToken(-1))
		assert.False(t, e.isMediaToken(0))
	})
	t.Run("extra media tokens match alongside the image token", func(t *testing.T) {
		e := &BatchedExtras{ImageTokenID: 7, MediaTokenIDs: []int32{11, 12}}
		for _, tok := range []int32{7, 11, 12} {
			assert.True(t, e.isMediaToken(tok), "token %d", tok)
		}
		assert.False(t, e.isMediaToken(13))
	})
	t.Run("an audio-only prompt triggers on the media tokens alone", func(t *testing.T) {
		e := &BatchedExtras{ImageTokenID: -1, MediaTokenIDs: []int32{11}}
		assert.True(t, e.isMediaToken(11))
		assert.False(t, e.isMediaToken(7))
	})
	t.Run("negative entries in MediaTokenIDs are ignored", func(t *testing.T) {
		e := &BatchedExtras{ImageTokenID: -1, MediaTokenIDs: []int32{-1}}
		assert.False(t, e.isMediaToken(-1))
	})
}

func TestBatchedExtras_hasMediaTokens(t *testing.T) {
	tests := []struct {
		name string
		e    BatchedExtras
		want bool
	}{
		{"image token", BatchedExtras{ImageTokenID: 3}, true},
		{"image token zero is a real id", BatchedExtras{ImageTokenID: 0}, true},
		{"nothing configured", BatchedExtras{ImageTokenID: -1}, false},
		{"media tokens only", BatchedExtras{ImageTokenID: -1, MediaTokenIDs: []int32{5}}, true},
		{"only negative media tokens", BatchedExtras{ImageTokenID: -1, MediaTokenIDs: []int32{-1}}, false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, tc.e.hasMediaTokens())
		})
	}
}

func TestBatchedExtras_usesMRoPE(t *testing.T) {
	t.Run("plain positions", func(t *testing.T) {
		assert.False(t, (&BatchedExtras{RowVisual: []RowVisual{{}}}).usesMRoPE())
	})
	t.Run("positions for the call", func(t *testing.T) {
		assert.True(t, (&BatchedExtras{MRoPETPos: []int32{0}}).usesMRoPE())
	})
	t.Run("positions for one row", func(t *testing.T) {
		assert.True(t, (&BatchedExtras{RowVisual: []RowVisual{{}, {MRoPETPos: []int32{0}}}}).usesMRoPE())
	})
}

func TestMediaCacheKey(t *testing.T) {
	const img = 100
	e := &BatchedExtras{ImageTokenID: img}
	f32 := func(v ...float32) []byte {
		out := make([]byte, 4*len(v))
		for i, x := range v {
			binary.LittleEndian.PutUint32(out[4*i:], math.Float32bits(x))
		}
		return out
	}
	prompt := []int32{1, img, img, 2}
	at := e.mediaRowIndex(prompt, true)

	t.Run("tokens stay and placeholders become negative ids", func(t *testing.T) {
		key := mediaCacheKey(prompt, at, f32(1, 2, 3, 4), 2, RowVisual{})
		assert.Equal(t, int32(1), key[0])
		assert.Equal(t, int32(2), key[3])
		assert.Negative(t, key[1])
		assert.Negative(t, key[2])
		assert.NotEqual(t, key[1], key[2], "two different patches")
		assert.Equal(t, []int32{1, img, img, 2}, prompt, "the prompt itself is untouched")
	})
	t.Run("the same image gives the same key", func(t *testing.T) {
		assert.Equal(t, mediaCacheKey(prompt, at, f32(1, 2, 3, 4), 2, RowVisual{}), mediaCacheKey(prompt, at, f32(1, 2, 3, 4), 2, RowVisual{}))
	})
	t.Run("another image gives another key", func(t *testing.T) {
		a := mediaCacheKey(prompt, at, f32(1, 2, 3, 4), 2, RowVisual{})
		b := mediaCacheKey(prompt, at, f32(1, 2, 3, 5), 2, RowVisual{})
		assert.Equal(t, a[1], b[1], "the unchanged first patch")
		assert.NotEqual(t, a[2], b[2])
	})
	t.Run("other M-RoPE positions give another key", func(t *testing.T) {
		rv := func(h int32) RowVisual {
			return RowVisual{MRoPETPos: []int32{0, 1, 1, 3}, MRoPEHPos: []int32{0, 1, h, 3}, MRoPEWPos: []int32{0, 1, 2, 3}}
		}
		a := mediaCacheKey(prompt, at, f32(1, 2, 3, 4), 2, rv(1))
		b := mediaCacheKey(prompt, at, f32(1, 2, 3, 4), 2, rv(2))
		assert.Equal(t, a[1], b[1])
		assert.NotEqual(t, a[2], b[2])
	})
	t.Run("no embeddings leave the prompt as it is", func(t *testing.T) {
		assert.Equal(t, prompt, mediaCacheKey(prompt, at, nil, 2, RowVisual{}))
	})
}

func TestBatchedExtras_mediaRowIndex(t *testing.T) {
	const img, aud = 100, 200
	e := &BatchedExtras{ImageTokenID: -1, MediaTokenIDs: []int32{img, aud}}

	t.Run("rows follow prompt order across image and audio blocks", func(t *testing.T) {
		prompt := []int32{1, img, img, 2, aud, aud, aud, 3}
		assert.Equal(t, []int{-1, 0, 1, -1, 2, 3, 4, -1}, e.mediaRowIndex(prompt, true))
	})

	t.Run("audio before image consumes the stream in that order", func(t *testing.T) {
		prompt := []int32{aud, aud, img, 5}
		assert.Equal(t, []int{0, 1, 2, -1}, e.mediaRowIndex(prompt, true))
	})

	t.Run("interleaved blocks keep counting across blocks", func(t *testing.T) {
		prompt := []int32{img, aud, img, aud}
		assert.Equal(t, []int{0, 1, 2, 3}, e.mediaRowIndex(prompt, true))
	})

	t.Run("a row without media embeddings splices nothing", func(t *testing.T) {
		assert.Equal(t, []int{-1, -1}, e.mediaRowIndex([]int32{img, aud}, false))
	})

	t.Run("a prompt without placeholders", func(t *testing.T) {
		assert.Equal(t, []int{-1, -1, -1}, e.mediaRowIndex([]int32{1, 2, 3}, true))
		assert.Empty(t, e.mediaRowIndex(nil, true))
	})

	t.Run("the legacy image token shares the same counter", func(t *testing.T) {
		legacy := &BatchedExtras{ImageTokenID: img, MediaTokenIDs: []int32{aud}}
		assert.Equal(t, []int{0, 1, 2}, legacy.mediaRowIndex([]int32{img, aud, img}, true))
	})
}

// TestChoosePrefillTileFixedPrefersBigTilesForDense: with the dense per-tile price the longest prompts take the largest tile, not the least padded small one
// (the old rule chose 64 rows for 3355 positions: baseline/AttnEngine-report.md D).
func TestChoosePrefillTileFixedPrefersBigTilesForDense(t *testing.T) {
	for _, promptLen := range []int{3355, 3392, 3410, 4000, 9000} {
		require.Equal(t, 512, choosePrefillTileFixed(promptLen, denseTileMaxRows, denseTileFixedRows), "promptLen %d", promptLen)
	}
	require.Equal(t, 64, choosePrefillTile(3355, 512), "price 0 keeps the least-padding rule (flint overrides)")
	require.Equal(t, 128, choosePrefillTileFixed(100, denseTileMaxRows, denseTileFixedRows))
	require.Equal(t, 64, choosePrefillTileFixed(40, denseTileMaxRows, denseTileFixedRows))
}

func TestRowVisual_ropePosition(t *testing.T) {
	v := &RowVisual{MRoPETPos: []int32{0, 1}, MRoPEHPos: []int32{0, 2}, MRoPEWPos: []int32{0, 3}, MRoPEPositionDelta: 5}
	t.Run("a token of the prompt", func(t *testing.T) { assert.Equal(t, [3]int32{1, 2, 3}, v.ropePosition(1)) })
	t.Run("a decoded token", func(t *testing.T) { assert.Equal(t, [3]int32{7, 7, 7}, v.ropePosition(2)) })
	t.Run("a row of text", func(t *testing.T) { assert.Equal(t, [3]int32{4, 4, 4}, (&RowVisual{}).ropePosition(4)) })
}

func TestShiftPtr(t *testing.T) {
	g, err := gpuer.New(gpuer.PLATFORM_CPU)
	require.NoError(t, err)
	p, err := g.Driver.Alloc(64)
	require.NoError(t, err)
	t.Cleanup(func() { _ = g.Driver.Free(p) })
	t.Run("the rest behind the offset", func(t *testing.T) {
		got := shiftPtr(p, 16)
		assert.EqualValues(t, 48, got.Size())
		assert.EqualValues(t, 16, backend.PtrOffsetBytes(got)-backend.PtrOffsetBytes(p)+int64(got.Uintptr()-p.Uintptr()))
	})
	t.Run("nothing to shift", func(t *testing.T) {
		assert.Equal(t, p, shiftPtr(p, 0))
		assert.Nil(t, shiftPtr(nil, 16))
	})
}
