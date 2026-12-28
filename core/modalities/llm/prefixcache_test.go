package llm

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func seq(from, n int) []int32 {
	out := make([]int32, n)
	for i := range out {
		out[i] = int32(from + i)
	}
	return out
}

func newTestCache(regions int, hybrid bool) *prefixCache {
	c := &prefixCache{}
	c.reset(kvCacheGeometry{regions: regions, slots: 1024, hybrid: hybrid})
	return c
}

func Test_kvCacheGeometry_sameShape(t *testing.T) {
	base := kvCacheGeometry{regions: 4, slots: 1024, quant: "q8_0", hybrid: true, ringSlack: 1024}
	t.Run("identical shapes match", func(t *testing.T) {
		assert.True(t, base.sameShape(base))
	})
	for name, mutate := range map[string]func(*kvCacheGeometry){
		"regions":   func(g *kvCacheGeometry) { g.regions = 5 },
		"slots":     func(g *kvCacheGeometry) { g.slots = 2048 },
		"quant":     func(g *kvCacheGeometry) { g.quant = "q4_1" },
		"hybrid":    func(g *kvCacheGeometry) { g.hybrid = false },
		"ringSlack": func(g *kvCacheGeometry) { g.ringSlack = 0 },
	} {
		t.Run("a different "+name+" does not match", func(t *testing.T) {
			other := base
			mutate(&other)
			assert.False(t, base.sameShape(other))
			assert.False(t, other.sameShape(base))
		})
	}
}

func Test_commonPrefixLen(t *testing.T) {
	for _, tc := range []struct {
		name string
		a, b []int32
		want int
	}{
		{"identical", []int32{1, 2, 3}, []int32{1, 2, 3}, 3},
		{"diverging", []int32{1, 2, 3}, []int32{1, 2, 9}, 2},
		{"one is a prefix of the other", []int32{1, 2}, []int32{1, 2, 3}, 2},
		{"the other way round", []int32{1, 2, 3}, []int32{1, 2}, 2},
		{"nothing shared", []int32{1}, []int32{2}, 0},
		{"empty", nil, []int32{1}, 0},
		{"both empty", nil, nil, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, commonPrefixLen(tc.a, tc.b))
		})
	}
}

func Test_dedupeCheckpoints(t *testing.T) {
	t.Run("sorts by position", func(t *testing.T) {
		out := dedupeCheckpoints([]kvCkpt{{pos: 300}, {pos: 100}, {pos: 200}})
		assert.Equal(t, []int{100, 200, 300}, ckptPositions(out))
	})
	t.Run("keeps the latest listed of equal positions", func(t *testing.T) {
		out := dedupeCheckpoints([]kvCkpt{{pos: 100, blob: []byte{1}}, {pos: 100, blob: []byte{2}}})
		require.Len(t, out, 1)
		assert.Equal(t, []byte{2}, out[0].blob)
	})
	t.Run("bounds the count dropping the shortest", func(t *testing.T) {
		var in []kvCkpt
		for i := 1; i <= MAX_CHECKPOINTS_PER_REGION+2; i++ {
			in = append(in, kvCkpt{pos: i * 10})
		}
		out := dedupeCheckpoints(in)
		require.Len(t, out, MAX_CHECKPOINTS_PER_REGION)
		assert.Equal(t, 30, out[0].pos)
		assert.Equal(t, (MAX_CHECKPOINTS_PER_REGION+2)*10, out[len(out)-1].pos)
	})
	t.Run("nothing in, nothing out", func(t *testing.T) {
		assert.Empty(t, dedupeCheckpoints(nil))
	})
}

func ckptPositions(in []kvCkpt) []int {
	var out []int
	for _, k := range in {
		out = append(out, k.pos)
	}
	return out
}

func Test_prefixCache_reset(t *testing.T) {
	c := newTestCache(2, false)
	c.commit(0, [][]int32{seq(0, 50)}, [][]int32{nil}, nil, nil)
	c.poolID = 77
	geom := kvCacheGeometry{regions: 3, slots: 512, quant: "q8_0"}
	c.reset(geom)
	assert.Equal(t, geom, c.geom)
	assert.Len(t, c.entries, 3)
	for _, e := range c.entries {
		assert.Empty(t, e.toks)
	}
	assert.Zero(t, c.tick)
	assert.Zero(t, c.poolID)
}

func Test_prefixCache_clear(t *testing.T) {
	c := newTestCache(2, true)
	c.poolID = 5
	c.clear()
	assert.Equal(t, kvCacheGeometry{}, c.geom)
	assert.Nil(t, c.entries)
	assert.Zero(t, c.poolID)
	_, reuse, swaps := c.plan([][]int32{seq(0, 40)}, false)
	assert.Equal(t, []int{0}, reuse, "a cleared cache plans nothing")
	assert.Nil(t, swaps)
}

func Test_prefixCache_adopt(t *testing.T) {
	geom := kvCacheGeometry{regions: 2, slots: 1024}
	t.Run("the shape it already describes keeps its entries", func(t *testing.T) {
		c := newTestCache(2, false)
		c.commit(0, [][]int32{seq(0, 40)}, [][]int32{nil}, nil, nil)
		c.adopt(geom)
		assert.Len(t, c.entries[0].toks, 40)
	})
	t.Run("another shape forgets everything", func(t *testing.T) {
		c := newTestCache(2, false)
		c.commit(0, [][]int32{seq(0, 40)}, [][]int32{nil}, nil, nil)
		c.poolID = 9
		other := geom
		other.quant = "q8_0"
		c.adopt(other)
		assert.Equal(t, other, c.geom)
		assert.Empty(t, c.entries[0].toks)
		assert.Zero(t, c.poolID)
	})
	t.Run("more regions grow the entry list", func(t *testing.T) {
		c := newTestCache(2, false)
		g := geom
		g.regions = 4
		c.adopt(g)
		assert.Len(t, c.entries, 4)
	})
	t.Run("the same shape with a missing entry list is rebuilt", func(t *testing.T) {
		c := newTestCache(2, false)
		c.entries = nil
		c.adopt(geom)
		assert.Len(t, c.entries, 2)
	})
}

func Test_prefixCache_bindPool(t *testing.T) {
	t.Run("the first bind always succeeds", func(t *testing.T) {
		c := newTestCache(2, false)
		assert.True(t, c.bindPool(100))
		assert.Equal(t, uintptr(100), c.poolID)
	})
	t.Run("binding the same pool again keeps the entries", func(t *testing.T) {
		c := newTestCache(2, false)
		c.bindPool(100)
		c.commit(0, [][]int32{seq(0, 40)}, [][]int32{nil}, nil, nil)
		assert.True(t, c.bindPool(100))
		assert.Len(t, c.entries[0].toks, 40)
	})
	t.Run("another pool means the contents are gone", func(t *testing.T) {
		c := newTestCache(3, false)
		c.bindPool(100)
		c.commit(0, [][]int32{seq(0, 40)}, [][]int32{nil}, nil, nil)
		assert.False(t, c.bindPool(200))
		assert.Len(t, c.entries, 3, "the region count is unchanged")
		assert.Empty(t, c.entries[0].toks)
		assert.Equal(t, uintptr(200), c.poolID)
		assert.Zero(t, c.tick)
		assert.True(t, c.bindPool(200), "the new pool is now the bound one")
	})
}

func Test_prefixCache_invalidate(t *testing.T) {
	fill := func() *prefixCache {
		c := newTestCache(4, false)
		for r := 0; r < 4; r++ {
			c.commit(r, [][]int32{seq(r*100, 40)}, [][]int32{nil}, nil, nil)
		}
		return c
	}
	t.Run("empties just the given regions", func(t *testing.T) {
		c := fill()
		c.invalidate(1, 2)
		assert.NotEmpty(t, c.entries[0].toks)
		assert.Empty(t, c.entries[1].toks)
		assert.Empty(t, c.entries[2].toks)
		assert.NotEmpty(t, c.entries[3].toks)
	})
	t.Run("a range past the end is clipped", func(t *testing.T) {
		c := fill()
		assert.NotPanics(t, func() { c.invalidate(3, 10) })
		assert.Empty(t, c.entries[3].toks)
		assert.NotEmpty(t, c.entries[2].toks)
	})
	t.Run("zero regions invalidate nothing", func(t *testing.T) {
		c := fill()
		c.invalidate(0, 0)
		assert.NotEmpty(t, c.entries[0].toks)
	})
}

func Test_prefixCache_checkpointAt(t *testing.T) {
	c := newTestCache(2, true)
	c.commit(0, [][]int32{seq(0, 400)}, [][]int32{nil}, []int{0}, [][]kvCkpt{{{pos: 100, blob: []byte{1}}, {pos: 300, blob: []byte{3}}}})
	assert.Equal(t, []byte{3}, c.checkpointAt(0, 300))
	assert.Equal(t, []byte{1}, c.checkpointAt(0, 100))
	assert.Nil(t, c.checkpointAt(0, 200), "only exact positions")
	assert.Nil(t, c.checkpointAt(1, 100), "an empty region has none")
	assert.Nil(t, c.checkpointAt(-1, 100))
	assert.Nil(t, c.checkpointAt(2, 100))
}

func Test_kvCacheEntry_reusable(t *testing.T) {
	t.Run("attention only entries", func(t *testing.T) {
		e := &kvCacheEntry{toks: seq(0, 100)}

		assert.Equal(t, 100-1, e.reusable(seq(0, 100), false, 0), "an identical prompt reuses all but its last token, which decode writes")
		assert.Equal(t, 100, e.reusable(seq(0, 150), false, 0), "a longer prompt that extends the entry reuses the whole entry")
		assert.Equal(t, 40, e.reusable(append(seq(0, 40), seq(900, 60)...), false, 0), "reuse stops at the first differing token")
		assert.Zero(t, e.reusable(append(seq(0, 10), seq(900, 60)...), false, 0), "a prefix shorter than MIN_PREFIX_REUSE_TOKENS is not worth it")
		assert.Zero(t, e.reusable(seq(500, 80), false, 0), "a different conversation reuses nothing")
		assert.Zero(t, (&kvCacheEntry{}).reusable(seq(0, 80), false, 0), "an empty region reuses nothing")

		t.Run("reusable hybrid uses the largest checkpoint at or before the shared prefix", func(t *testing.T) {
			e := &kvCacheEntry{toks: seq(0, 400), ckpts: []kvCkpt{{pos: 100, blob: []byte{1}}, {pos: 250, blob: []byte{2}}, {pos: 399, blob: []byte{3}}}}

			assert.Equal(t, 399, e.reusable(seq(0, 600), true, 0), "a pure extension resumes at the last checkpoint")
			assert.Equal(t, 250, e.reusable(append(seq(0, 300), seq(900, 50)...), true, 0), "diverging at 300: the checkpoint at 250 is the best that is still valid")
			assert.Equal(t, 100, e.reusable(append(seq(0, 180), seq(900, 50)...), true, 0))
			assert.Zero(t, e.reusable(append(seq(0, 60), seq(900, 50)...), true, 0), "a shared prefix shorter than every checkpoint is useless: recurrent state cannot be cut back")
			assert.Zero(t, (&kvCacheEntry{toks: seq(0, 200)}).reusable(seq(0, 300), true, 0), "no checkpoint, no reuse")
		})

		// A windowed layer keeps only a ring of its K/V, so an entry can be cut back by
		// no more than the ring slack and still hold the window of the position it resumes from.
		t.Run("reusable with rings limits the cut back", func(t *testing.T) {
			e := &kvCacheEntry{toks: seq(0, 3000)}
			slack := 1024
			assert.Equal(t, 2999, e.reusable(seq(0, 3000), false, slack), "an identical prompt cuts back by one token")
			assert.Equal(t, 3000, e.reusable(seq(0, 3500), false, slack), "an extension cuts back nothing")
			assert.Equal(t, 2500, e.reusable(append(seq(0, 2500), seq(9000, 100)...), false, slack), "a cut-back within the slack keeps the window")
			assert.Zero(t, e.reusable(append(seq(0, 1000), seq(9000, 100)...), false, slack), "a cut-back past the slack lost the window, prefill from the start")
			assert.Equal(t, 1000, e.reusable(append(seq(0, 1000), seq(9000, 100)...), false, 0), "without rings every position is still there")
		})
	})
}

func Test_prefixCache_checkpointStops(t *testing.T) {
	t.Run("learns where a prompt departed and how long its tail is", func(t *testing.T) {
		c := newTestCache(2, true)
		// A previous call: a 500-token prompt (then 6 generated tokens), checkpointed at its end.
		c.commit(0, [][]int32{seq(0, 500)}, [][]int32{seq(900, 7)}, []int{0}, [][]kvCkpt{{{pos: 499, blob: []byte{9}}}})

		// The next prompt keeps the first 480 tokens, then continues differently: the
		// previous prompt's last 20 tokens (a chat header, say) are not shared.
		next := append(seq(0, 480), seq(700, 300)...)
		stops, endToo := c.checkpointStops(0, next, 0)
		assert.Equal(t, []int{480, len(next) - 20}, stops, "checkpoint where it departed, and where its messages end (length minus the 20-token tail)")
		assert.False(t, endToo, "once the messages end is known the prompt end is not worth a checkpoint")

		// A cold region knows nothing: the prompt end, and a place before any tail it may have.
		stops, endToo = newTestCache(2, true).checkpointStops(0, next, 0)
		assert.Equal(t, []int{len(next) - MAX_TAIL_TOKENS}, stops)
		assert.True(t, endToo)

		// Positions too close to where the call resumes are not worth one.
		stops, _ = c.checkpointStops(0, next, 470)
		assert.Equal(t, []int{len(next) - 20}, stops)

		// Attention-only models cut K/V at any position and need no checkpoints.
		stops, endToo = newTestCache(2, false).checkpointStops(0, next, 0)
		assert.Empty(t, stops)
		assert.True(t, endToo)
	})
}

func Test_prefixCache_commit(t *testing.T) {
	t.Run("hybrid carries forward only checkpoints the new tokens still share", func(t *testing.T) {
		c := newTestCache(2, true)
		c.commit(0, [][]int32{seq(0, 400)}, [][]int32{nil}, []int{0}, [][]kvCkpt{{{pos: 150, blob: []byte{1}}, {pos: 399, blob: []byte{2}}}})

		// The next call resumed at 150 and took its own checkpoints at 300 and 449.
		c.commit(0, [][]int32{append(seq(0, 150), seq(900, 300)...)}, [][]int32{nil}, []int{150},
			[][]kvCkpt{{{pos: 300, blob: []byte{3}}, {pos: 449, blob: []byte{4}}}})

		var got []int
		for _, k := range c.entries[0].ckpts {
			got = append(got, k.pos)
		}
		assert.Equal(t, []int{150, 300, 449}, got, "the 399 checkpoint described tokens this call replaced; 150 is still shared")
		assert.Equal(t, []byte{3}, c.checkpointAt(0, 300))
		assert.Nil(t, c.checkpointAt(0, 399))
	})

	t.Run("hybrid checkpoint count is bounded", func(t *testing.T) {
		c := newTestCache(1, true)
		var fresh []kvCkpt
		for i := 1; i <= MAX_CHECKPOINTS_PER_REGION+3; i++ {
			fresh = append(fresh, kvCkpt{pos: i * 100, blob: []byte{byte(i)}})
		}
		c.commit(0, [][]int32{seq(0, 2000)}, [][]int32{nil}, []int{0}, [][]kvCkpt{fresh})

		require.Len(t, c.entries[0].ckpts, MAX_CHECKPOINTS_PER_REGION)
		assert.Equal(t, (MAX_CHECKPOINTS_PER_REGION+3)*100, c.entries[0].ckpts[MAX_CHECKPOINTS_PER_REGION-1].pos, "the longest are kept: they save the most")
	})

	t.Run("records prompt and fed generated tokens", func(t *testing.T) {
		c := newTestCache(2, false)
		c.commit(0, [][]int32{seq(0, 50)}, [][]int32{{900, 901, 902}}, []int{0}, nil)
		e := c.entries[0]
		assert.Equal(t, append(seq(0, 50), 900, 901), e.toks, "the last generated token is sampled but never fed back")
		assert.Equal(t, 50, e.promptLen)
		assert.Equal(t, uint64(1), e.lastUse)
		assert.Empty(t, e.ckpts, "an attention-only entry keeps no checkpoints")
	})

	t.Run("every row gets a newer use tick", func(t *testing.T) {
		c := newTestCache(2, false)
		c.commit(0, [][]int32{seq(0, 50), seq(100, 50)}, [][]int32{nil, nil}, nil, nil)
		assert.Equal(t, uint64(2), c.tick)
		assert.Equal(t, uint64(1), c.entries[0].lastUse)
		assert.Equal(t, uint64(2), c.entries[1].lastUse)
	})

	t.Run("rows past the last region are dropped", func(t *testing.T) {
		c := newTestCache(2, false)
		assert.NotPanics(t, func() {
			c.commit(1, [][]int32{seq(0, 50), seq(100, 50)}, [][]int32{nil, nil}, nil, nil)
		})
		assert.Len(t, c.entries[1].toks, 50)
	})
}

func Test_prefixCache_plan(t *testing.T) {
	t.Run("single request finds its conversation whichever region", func(t *testing.T) {
		c := newTestCache(4, false)
		c.commit(2, [][]int32{seq(0, 200)}, [][]int32{seq(1000, 11)}, nil, nil)
		c.commit(0, [][]int32{seq(5000, 200)}, [][]int32{seq(1000, 3)}, nil, nil)

		r0, reuse, _ := c.plan([][]int32{append(seq(0, 200), seq(2000, 30)...)}, false)
		assert.Equal(t, 2, r0, "the request runs on the region that holds its conversation")
		assert.Equal(t, []int{200}, reuse)
	})

	t.Run("cold request overwrites the least recently used", func(t *testing.T) {
		c := newTestCache(3, false)
		for r := 0; r < 3; r++ {
			c.commit(r, [][]int32{seq(r*1000, 100)}, [][]int32{nil}, nil, nil)
		}
		// Touch region 0 so region 1 is the oldest.
		c.commit(0, [][]int32{seq(0, 100)}, [][]int32{nil}, nil, nil)

		r0, reuse, _ := c.plan([][]int32{seq(9000, 100)}, false)
		assert.Equal(t, 1, r0, "a request with no cached prefix evicts the oldest entry")
		assert.Equal(t, []int{0}, reuse)
	})

	t.Run("window for a batch", func(t *testing.T) {
		c := newTestCache(4, false)
		c.commit(1, [][]int32{seq(0, 100)}, [][]int32{nil}, nil, nil)
		c.commit(2, [][]int32{seq(1000, 100)}, [][]int32{nil}, nil, nil)

		// Rows A (extends region 1's conversation) and B (extends region 2's) are
		// adjacent in the cache, so the window starts at 1.
		r0, reuse, _ := c.plan([][]int32{append(seq(0, 100), 7777), append(seq(1000, 100), 8888)}, false)
		assert.Equal(t, 1, r0)
		assert.Equal(t, []int{100, 100}, reuse)

		// In the opposite order the rows still both hit: the entries are moved so that
		// each row sits on its own conversation.
		r0, reuse, swaps := c.plan([][]int32{append(seq(1000, 100), 7777), append(seq(0, 100), 8888)}, false)
		assert.Equal(t, []int{100, 100}, reuse)
		assert.Equal(t, seq(1000, 100), c.entries[r0].toks[:100], "row 0 now sits on the region holding its conversation")
		assert.Equal(t, seq(0, 100), c.entries[r0+1].toks[:100])
		assert.NotEmpty(t, swaps, "the pool has to be rearranged to match")
	})

	// Rows find their conversations wherever they are, even far apart, and a
	// conversation that is not in the call keeps its entry.
	t.Run("rows find conversations far apart and bystanders survive", func(t *testing.T) {
		c := newTestCache(6, false)
		c.commit(0, [][]int32{seq(0, 100)}, [][]int32{nil}, nil, nil)
		c.commit(5, [][]int32{seq(1000, 100)}, [][]int32{nil}, nil, nil)
		c.commit(2, [][]int32{seq(5000, 100)}, [][]int32{nil}, nil, nil) // a bystander
		c.commit(3, [][]int32{seq(6000, 100)}, [][]int32{nil}, nil, nil) // another

		r0, reuse, swaps := c.plan([][]int32{append(seq(1000, 100), 1), append(seq(0, 100), 2)}, false)
		assert.Equal(t, []int{100, 100}, reuse, "both rows reuse their own conversation")
		assert.Equal(t, seq(1000, 100), c.entries[r0].toks[:100])
		assert.Equal(t, seq(0, 100), c.entries[r0+1].toks[:100])
		var kept int
		for _, e := range c.entries {
			if len(e.toks) >= 100 && (e.toks[0] == 5000 || e.toks[0] == 6000) {
				kept++
			}
		}
		assert.Equal(t, 2, kept, "the conversations outside the call are still cached, wherever they ended up")
		assert.LessOrEqual(t, len(swaps), 2, "no more moves than rows")
	})

	// A row with no conversation anywhere takes the least recently used entry and never
	// the entry of a row that matched.
	t.Run("a cold row never takes a matched entry", func(t *testing.T) {
		c := newTestCache(3, false)
		c.commit(0, [][]int32{seq(0, 100)}, [][]int32{nil}, nil, nil)
		c.commit(1, [][]int32{seq(1000, 100)}, [][]int32{nil}, nil, nil)
		c.commit(2, [][]int32{seq(2000, 100)}, [][]int32{nil}, nil, nil)

		r0, reuse, _ := c.plan([][]int32{seq(9000, 100), append(seq(0, 100), 5)}, false)
		assert.Equal(t, 0, reuse[0])
		assert.Equal(t, 100, reuse[1])
		assert.Equal(t, seq(0, 100), c.entries[r0+1].toks[:100])
	})

	t.Run("an empty batch or one wider than the cache plans nothing", func(t *testing.T) {
		c := newTestCache(2, false)
		r0, reuse, swaps := c.plan(nil, false)
		assert.Zero(t, r0)
		assert.Empty(t, reuse)
		assert.Nil(t, swaps)
		r0, reuse, swaps = c.plan([][]int32{seq(0, 40), seq(100, 40), seq(200, 40)}, false)
		assert.Zero(t, r0)
		assert.Equal(t, []int{0, 0, 0}, reuse, "more rows than regions run without the cache")
		assert.Nil(t, swaps)
	})

	t.Run("hybrid rows reuse checkpoints only when the driver allows it", func(t *testing.T) {
		c := newTestCache(3, true)
		c.commit(0, [][]int32{seq(0, 200)}, [][]int32{nil}, []int{0}, [][]kvCkpt{{{pos: 199, blob: []byte{1}}}})
		c.commit(1, [][]int32{seq(1000, 200)}, [][]int32{nil}, []int{0}, [][]kvCkpt{{{pos: 199, blob: []byte{2}}}})
		prompts := [][]int32{extend(seq(0, 200), 7), extend(seq(1000, 200), 8)}

		_, reuse, _ := c.plan(prompts, false)
		assert.Equal(t, []int{0, 0}, reuse, "a hybrid model cannot take two rows from checkpoints unless the driver leaves padded rows alone")

		_, reuse, _ = c.plan(prompts, true)
		assert.Equal(t, []int{199, 199}, reuse)

		_, reuse, _ = c.plan(prompts[:1], false)
		assert.Equal(t, []int{199}, reuse, "a single row is always allowed")
	})

	t.Run("an identical prompt stays where it is", func(t *testing.T) {
		c := newTestCache(3, false)
		c.commit(0, [][]int32{seq(0, 100)}, [][]int32{nil}, nil, nil)
		r0, reuse, swaps := c.plan([][]int32{seq(0, 100)}, false)
		assert.Equal(t, 0, r0)
		assert.Equal(t, []int{99}, reuse, "an identical prompt reuses all but its last token")
		assert.Empty(t, swaps, "the conversation already sits where the window starts")
	})

	t.Run("a ring cut back past its slack is not reused", func(t *testing.T) {
		c := newTestCache(3, false)
		c.geom.ringSlack = 100
		c.commit(2, [][]int32{seq(0, 3000)}, [][]int32{nil}, nil, nil)
		_, reuse, _ := c.plan([][]int32{append(seq(0, 500), seq(9000, 60)...)}, false)
		assert.Equal(t, []int{0}, reuse, "cutting the ring back past its slack loses the window")
	})
}

func Test_prefixCache_planOpts(t *testing.T) {
	t.Run("a fresh row takes nothing and lands on the oldest entry, not on its own conversation", func(t *testing.T) {
		c := newTestCache(3, false)
		c.commit(0, [][]int32{seq(0, 100)}, [][]int32{nil}, nil, nil)
		c.commit(1, [][]int32{seq(1000, 100)}, [][]int32{nil}, nil, nil)
		c.commit(2, [][]int32{seq(2000, 100)}, [][]int32{nil}, nil, nil)
		c.commit(0, [][]int32{seq(0, 100)}, [][]int32{nil}, nil, nil) // region 1 is now the oldest

		r0, reuse, swaps := c.planOpts([][]int32{append(seq(2000, 100), seq(7000, 5)...)}, false, true)
		assert.Equal(t, 1, r0)
		assert.Equal(t, []int{0}, reuse, "the measurement needs every row prefilled")
		assert.Empty(t, swaps, "no conversation is moved")
		assert.Len(t, c.entries[2].toks, 100, "the conversation the prompt resembles keeps its cache")
		assert.Len(t, c.entries[0].toks, 100)
	})
	t.Run("an empty region is taken before any conversation", func(t *testing.T) {
		c := newTestCache(3, false)
		c.commit(0, [][]int32{seq(0, 100)}, [][]int32{nil}, nil, nil)
		c.commit(2, [][]int32{seq(2000, 100)}, [][]int32{nil}, nil, nil)
		r0, _, _ := c.planOpts([][]int32{seq(9000, 50)}, false, true)
		assert.Equal(t, 1, r0)
	})
	t.Run("without fresh it is plan", func(t *testing.T) {
		c := newTestCache(2, false)
		c.commit(1, [][]int32{seq(0, 200)}, [][]int32{nil}, nil, nil)
		r0, reuse, _ := c.planOpts([][]int32{append(seq(0, 200), 1)}, false, false)
		assert.Equal(t, 1, r0)
		assert.Equal(t, []int{200}, reuse)
	})
}

func Test_prefixCache_planShortHeader(t *testing.T) {
	t.Run("a request that only starts like a conversation does not overwrite it", func(t *testing.T) {
		c := newTestCache(3, false)
		c.commit(0, [][]int32{seq(0, 300)}, [][]int32{nil}, nil, nil)
		other := append(seq(0, 4), seq(9000, 100)...) // shares four tokens (BOS and the turn header) with region 0 and nothing more
		r0, reuse, _ := c.plan([][]int32{other}, false)
		assert.NotEqual(t, 0, r0, "an empty region is taken, the conversation keeps its cache")
		assert.Equal(t, []int{0}, reuse)
	})
	t.Run("a recurrent model lands on the entry of its conversation, not on one it shares a header with", func(t *testing.T) {
		c := newTestCache(3, true)
		c.commit(0, [][]int32{seq(0, 300)}, [][]int32{nil}, nil, nil)
		r0, _, _ := c.plan([][]int32{append(seq(0, 4), seq(9000, 100)...)}, false)
		assert.NotEqual(t, 0, r0, "a header is no conversation")
		r0, reuse, _ := c.plan([][]int32{append(seq(0, 100), seq(9000, 100)...)}, false)
		assert.Equal(t, 0, r0, "100 shared tokens are: the call learns where it departs")
		assert.Equal(t, []int{0}, reuse, "no checkpoint there yet, nothing is reused")
	})
}
