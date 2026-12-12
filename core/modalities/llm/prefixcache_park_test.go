package llm

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core/media/text"
)

func countNonEmpty(p *ParkedKV) int {
	n := 0
	for _, r := range p.regions {
		if len(r.entry.toks) > 0 {
			n++
		}
	}
	return n
}

func TestParkedKV_Bytes(t *testing.T) {
	t.Run("nil copy is empty", func(t *testing.T) {
		var p *ParkedKV
		assert.Zero(t, p.Bytes())
	})
	t.Run("counts region data and hybrid checkpoints", func(t *testing.T) {
		p := &ParkedKV{regions: []parkedRegion{
			{data: make([]byte, 100), entry: kvCacheEntry{ckpts: []kvCkpt{{blob: make([]byte, 7)}, {blob: make([]byte, 3)}}}},
			{},
			{data: make([]byte, 50)},
		}}
		assert.Equal(t, int64(100+7+3+50), p.Bytes())
	})
	t.Run("no regions", func(t *testing.T) {
		assert.Zero(t, (&ParkedKV{}).Bytes())
	})
}

func TestParkedKV_Tokens(t *testing.T) {
	t.Run("nil copy is empty", func(t *testing.T) {
		var p *ParkedKV
		assert.Zero(t, p.Tokens())
	})
	t.Run("sums the cached positions over the regions", func(t *testing.T) {
		p := &ParkedKV{regions: []parkedRegion{
			{entry: kvCacheEntry{toks: seq(0, 30)}},
			{},
			{entry: kvCacheEntry{toks: seq(0, 12)}},
		}}
		assert.Equal(t, 42, p.Tokens())
	})
}

func Test_prefixCache_queued(t *testing.T) {
	c := newTestCache(2, false)
	parked, pending := &ParkedKV{regionBytes: 1}, &ParkedKV{regionBytes: 2}
	assert.Nil(t, c.queued())
	c.parked = parked
	assert.Same(t, parked, c.queued())
	c.pending = pending
	assert.Same(t, pending, c.queued(), "an installed copy that is not written back yet wins")
	c.parked = nil
	assert.Same(t, pending, c.queued())
}

func Test_prefixCache_uploadParked(t *testing.T) {
	g, _ := newCPUCtx(t)
	const regionBytes = 16
	pool, err := g.Driver.Alloc(3 * regionBytes)
	require.NoError(t, err)
	defer g.Driver.Free(pool)
	mk := func(fill byte) []byte {
		b := make([]byte, regionBytes)
		for i := range b {
			b[i] = fill
		}
		return b
	}
	install := func(c *prefixCache, p *ParkedKV) {
		c.entries[0].toks = []int32{1}
		c.entries[1].toks = []int32{2}
		c.pending = p
	}
	t.Run("nothing pending is a no-op", func(t *testing.T) {
		c := newTestCache(3, false)
		assert.NoError(t, c.uploadParked(g.Driver, pool, regionBytes))
	})
	t.Run("writes each non-empty region at its offset", func(t *testing.T) {
		c := newTestCache(3, false)
		install(c, &ParkedKV{regionBytes: regionBytes, regions: []parkedRegion{{data: mk(7)}, {}, {data: mk(9)}}})
		require.NoError(t, c.uploadParked(g.Driver, pool, regionBytes))
		assert.Nil(t, c.pending)
		got := make([]byte, 3*regionBytes)
		require.NoError(t, g.Driver.SynchronizeDevice())
		require.NoError(t, g.Driver.MemcpyD2H(got, pool))
		assert.Equal(t, mk(7), got[:regionBytes])
		assert.Equal(t, mk(9), got[2*regionBytes:])
		assert.NotEmpty(t, c.entries[0].toks, "a successful restore keeps the entries")
	})
	t.Run("a region size mismatch drops every entry", func(t *testing.T) {
		c := newTestCache(3, false)
		install(c, &ParkedKV{regionBytes: regionBytes * 2, regions: make([]parkedRegion, 3)})
		err := c.uploadParked(g.Driver, pool, regionBytes)
		require.Error(t, err)
		assert.ErrorContains(t, err, "this pool needs")
		assert.Len(t, c.entries, 3)
		assert.Empty(t, c.entries[0].toks)
		assert.Empty(t, c.entries[1].toks)
	})
	t.Run("a failing copy drops every entry", func(t *testing.T) {
		c := newTestCache(3, false)
		install(c, &ParkedKV{regionBytes: regionBytes, regions: []parkedRegion{{data: mk(1)}, {}, {}}})
		err := c.uploadParked(failingUploadDriver{g.Driver}, pool, regionBytes)
		require.Error(t, err)
		assert.ErrorContains(t, err, "restore parked KV region 0")
		assert.Empty(t, c.entries[0].toks)
		assert.Empty(t, c.entries[1].toks)
	})
}

// A runner that is closed and reloaded keeps its cached conversations when the
// old one's cache was parked and handed to the new one.
func TestModelRunner_ParkKV(t *testing.T) {
	for _, quant := range []string{"fp32", "q8_0"} {
		t.Run(quant, func(t *testing.T) {
			path := writeMultiLayerLlamaGGUFSeeded(t, 2, 7)
			opts := RunnerOptions{Platform: gpuer.PLATFORM_CPU, KVQuant: quant, KVBudgetBytes: 256 << 20, KVCacheSeqs: 3}
			cfg := text.SamplingConfig{Temperature: 0.0, TopP: 1.0}
			a, b := tokens(21, 70), tokens(22, 90)

			old := loadMultiLayer(t, path, opts)
			for _, p := range [][]int32{a, b} {
				_, err := old.GenerateBatched(context.Background(), [][]int32{p}, cfg, 12, nil, nil, nil)
				require.NoError(t, err)
			}
			parked, err := old.ParkKV()
			require.NoError(t, err)
			require.NotNil(t, parked)
			assert.Equal(t, 2, countNonEmpty(parked))
			assert.Greater(t, parked.Bytes(), int64(0))

			opts.ParkedKV = parked
			fresh := loadMultiLayer(t, path, opts)
			plain := loadMultiLayer(t, path, RunnerOptions{Platform: gpuer.PLATFORM_CPU, KVQuant: quant, KVBudgetBytes: 256 << 20})
			for _, p := range [][]int32{extend(a, tokens(23, 15)...), extend(b, tokens(24, 15)...)} {
				var st, sp BatchedStats
				got, err := fresh.GenerateBatched(context.Background(), [][]int32{p}, cfg, 12, nil, &st, nil)
				require.NoError(t, err)
				want, err := plain.GenerateBatched(context.Background(), [][]int32{p}, cfg, 12, nil, &sp, nil)
				require.NoError(t, err)
				assert.Equal(t, want, got, "restored K/V must give the same output")
				assert.GreaterOrEqual(t, st.CachedTokens, 70, "the parked conversation is reused")
			}
		})
	}

	t.Run("park kv with nothing cached returns nil", func(t *testing.T) {
		path := writeMultiLayerLlamaGGUFSeeded(t, 2, 7)
		mr := loadMultiLayer(t, path, RunnerOptions{Platform: gpuer.PLATFORM_CPU, KVBudgetBytes: 256 << 20, KVCacheSeqs: 2})
		p, err := mr.ParkKV()
		require.NoError(t, err)
		assert.Nil(t, p)
	})

	t.Run("a pool smaller than its regions is an error", func(t *testing.T) {
		mr := loadMultiLayer(t, writeMultiLayerLlamaGGUFSeeded(t, 2, 7), RunnerOptions{Platform: gpuer.PLATFORM_CPU, KVBudgetBytes: 256 << 20, KVCacheSeqs: 2})
		cfg := text.SamplingConfig{Temperature: 0.0, TopP: 1.0}
		_, err := mr.GenerateBatched(context.Background(), [][]int32{tokens(51, 70)}, cfg, 4, nil, nil, nil)
		require.NoError(t, err)
		mr.kvPool.bytes = 1
		p, err := mr.ParkKV()
		require.Error(t, err)
		assert.ErrorContains(t, err, "ParkKV: pool is")
		assert.Nil(t, p)
	})

	t.Run("only regions holding a conversation are copied", func(t *testing.T) {
		mr := loadMultiLayer(t, writeMultiLayerLlamaGGUFSeeded(t, 2, 7), RunnerOptions{Platform: gpuer.PLATFORM_CPU, KVBudgetBytes: 256 << 20, KVCacheSeqs: 2})
		cfg := text.SamplingConfig{Temperature: 0.0, TopP: 1.0}
		conv := tokens(52, 70)
		_, err := mr.GenerateBatched(context.Background(), [][]int32{conv}, cfg, 4, nil, nil, nil)
		require.NoError(t, err)
		p, err := mr.ParkKV()
		require.NoError(t, err)
		require.NotNil(t, p)
		assert.Equal(t, 1, countNonEmpty(p), "only the region that holds a conversation is copied")
		assert.Greater(t, p.Tokens(), 70-1)
		assert.Equal(t, int64(p.regionBytes), int64(len(p.regions[0].data)+len(p.regions[1].data)), "one region of bytes in total")
		p.regions[0].entry.toks[0]++
		assert.NotEqual(t, p.regions[0].entry.toks[0], mr.prefixKV.entries[0].toks[0], "the copy owns its token list")
	})

	t.Run("a runner without a pool has nothing to park", func(t *testing.T) {
		mr := &ModelRunner{}
		p, err := mr.ParkKV()
		assert.NoError(t, err)
		assert.Nil(t, p, "a runner without a pool has nothing to park")
	})
}

func TestModelRunner_UnparkKV(t *testing.T) {
	// A model that is reloaded and switched away again before any call must not
	// lose the copy it was handed.
	t.Run("unused parked cache is parked again", func(t *testing.T) {
		path := writeMultiLayerLlamaGGUFSeeded(t, 2, 7)
		opts := RunnerOptions{Platform: gpuer.PLATFORM_CPU, KVBudgetBytes: 256 << 20, KVCacheSeqs: 2}
		cfg := text.SamplingConfig{Temperature: 0.0, TopP: 1.0}
		conv := tokens(41, 70)

		first := loadMultiLayer(t, path, opts)
		_, err := first.GenerateBatched(context.Background(), [][]int32{conv}, cfg, 12, nil, nil, nil)
		require.NoError(t, err)
		pk, err := first.ParkKV()
		require.NoError(t, err)

		opts.ParkedKV = pk
		second := loadMultiLayer(t, path, opts)
		again, err := second.ParkKV()
		require.NoError(t, err)
		require.NotNil(t, again)

		opts.ParkedKV = again
		third := loadMultiLayer(t, path, opts)
		var st BatchedStats
		_, err = third.GenerateBatched(context.Background(), [][]int32{extend(conv, 1, 2, 3)}, cfg, 12, nil, &st, nil)
		require.NoError(t, err)
		assert.GreaterOrEqual(t, st.CachedTokens, 70)
	})

	t.Run("a nil copy queues nothing", func(t *testing.T) {
		mr := loadMultiLayer(t, writeMultiLayerLlamaGGUFSeeded(t, 2, 7), RunnerOptions{Platform: gpuer.PLATFORM_CPU, KVBudgetBytes: 256 << 20, KVCacheSeqs: 2})
		mr.UnparkKV(nil)
		assert.Nil(t, mr.prefixKV.queued(), "a nil copy queues nothing")
	})

	t.Run("a queued copy is handed back by ParkKV", func(t *testing.T) {
		mr := loadMultiLayer(t, writeMultiLayerLlamaGGUFSeeded(t, 2, 7), RunnerOptions{Platform: gpuer.PLATFORM_CPU, KVBudgetBytes: 256 << 20, KVCacheSeqs: 2})
		p := &ParkedKV{regionBytes: 8}
		mr.UnparkKV(p)
		assert.Same(t, p, mr.prefixKV.queued())
		back, err := mr.ParkKV()
		require.NoError(t, err)
		assert.Same(t, p, back, "a copy no call has restored yet is the best record of what the runner holds")
	})
}

func Test_prefixCache_installParked(t *testing.T) {
	// A copy for a different pool shape is ignored, not applied.
	t.Run("parked cache of another shape is ignored", func(t *testing.T) {
		path := writeMultiLayerLlamaGGUFSeeded(t, 2, 7)
		opts := RunnerOptions{Platform: gpuer.PLATFORM_CPU, KVBudgetBytes: 256 << 20, KVCacheSeqs: 3}
		cfg := text.SamplingConfig{Temperature: 0.0, TopP: 1.0}
		conv := tokens(31, 70)

		old := loadMultiLayer(t, path, opts)
		_, err := old.GenerateBatched(context.Background(), [][]int32{conv}, cfg, 12, nil, nil, nil)
		require.NoError(t, err)
		parked, err := old.ParkKV()
		require.NoError(t, err)
		require.NotNil(t, parked)

		opts.KVCacheSeqs = 2
		opts.ParkedKV = parked
		fresh := loadMultiLayer(t, path, opts)
		var st BatchedStats
		_, err = fresh.GenerateBatched(context.Background(), [][]int32{extend(conv, 1, 2, 3)}, cfg, 12, nil, &st, nil)
		require.NoError(t, err)
		assert.Zero(t, st.CachedTokens)
	})

	t.Run("nothing queued is a no-op", func(t *testing.T) {
		c := newTestCache(2, false)
		assert.NotPanics(t, func() { c.installParked(c.geom) })
		assert.Nil(t, c.pending)
	})

	t.Run("a matching copy is installed into the entries", func(t *testing.T) {
		geom := kvCacheGeometry{regions: 2, slots: 1024}
		c := newTestCache(2, false)
		c.parked = &ParkedKV{geom: geom, regionBytes: 8, regions: []parkedRegion{
			{entry: kvCacheEntry{toks: seq(0, 50), promptLen: 40}, data: make([]byte, 8)},
			{},
		}}
		c.installParked(geom)
		assert.Nil(t, c.parked)
		require.NotNil(t, c.pending)
		assert.Equal(t, seq(0, 50), c.entries[0].toks)
		assert.Equal(t, 40, c.entries[0].promptLen)
		assert.Empty(t, c.entries[1].toks)
	})

	t.Run("live entries win", func(t *testing.T) {
		geom := kvCacheGeometry{regions: 2, slots: 1024}
		c := newTestCache(2, false)
		c.commit(0, [][]int32{seq(900, 50)}, [][]int32{nil}, nil, nil)
		parked := &ParkedKV{geom: geom, regions: []parkedRegion{{entry: kvCacheEntry{toks: seq(0, 50)}}, {}}}
		c.parked = parked
		c.installParked(geom)
		assert.Same(t, parked, c.parked, "live entries win and the copy stays queued")
		assert.Nil(t, c.pending)
		assert.Equal(t, seq(900, 50), c.entries[0].toks)
	})

	t.Run("a copy of another shape is dropped", func(t *testing.T) {
		c := newTestCache(2, false)
		for name, p := range map[string]*ParkedKV{
			"another shape":         {geom: kvCacheGeometry{regions: 2, slots: 2048}, regions: make([]parkedRegion, 2)},
			"another region count":  {geom: c.geom, regions: make([]parkedRegion, 3)},
			"a different KV format": {geom: kvCacheGeometry{regions: 2, slots: 1024, quant: "q8_0"}, regions: make([]parkedRegion, 2)},
		} {
			c.parked, c.pending = p, nil
			c.installParked(c.geom)
			assert.Nil(t, c.parked, name+": the copy is dropped")
			assert.Nil(t, c.pending, name+": and nothing is installed")
		}
	})
}
