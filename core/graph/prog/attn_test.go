package prog

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestPlan_AttentionWithScores(t *testing.T) {
	t.Run("matches a naive attention per head", func(t *testing.T) {
		const batch, nHeads, seqQ, seqKV, headDim = 1, 2, 3, 4, 2
		const scale = float32(0.7)
		heads := batch * nHeads
		fill := func(n int, seed float64) []float32 {
			v := make([]float32, n)
			for i := range v {
				v[i] = float32(math.Sin(float64(i)*1.3 + seed))
			}
			return v
		}
		q := fill(heads*seqQ*headDim, 1)
		k := fill(heads*headDim*seqKV, 2)
		v := fill(heads*seqKV*headDim, 3)

		d, eng := cpuEngine(t)
		p := NewPlan(eng, backend.DriverContext{Driver: d})
		dQ, dK, dV := p.Input(int64(len(q)*4)), p.Input(int64(len(k)*4)), p.Input(int64(len(v)*4))
		dOut := p.Input(int64(heads * seqQ * headDim * 4))
		p.AttentionWithScores(dQ, dK, dV, dOut, batch, seqQ, seqKV, nHeads, headDim, scale)
		assert.Equal(t, heads*3, p.Len())
		c, err := p.Build()
		require.NoError(t, err)
		defer c.Release()
		require.NoError(t, d.MemcpyH2D(c.Ptr(dQ), f32b(q)))
		require.NoError(t, d.MemcpyH2D(c.Ptr(dK), f32b(k)))
		require.NoError(t, d.MemcpyH2D(c.Ptr(dV), f32b(v)))
		require.NoError(t, c.Run())
		got := download(t, d, c.Ptr(dOut), heads*seqQ*headDim)

		for h := 0; h < heads; h++ {
			for i := 0; i < seqQ; i++ {
				scores := make([]float64, seqKV)
				maxS := math.Inf(-1)
				for j := 0; j < seqKV; j++ {
					var s float64
					for e := 0; e < headDim; e++ {
						s += float64(q[h*seqQ*headDim+i*headDim+e]) * float64(k[h*headDim*seqKV+e*seqKV+j])
					}
					scores[j] = s * float64(scale)
					maxS = math.Max(maxS, scores[j])
				}
				var sum float64
				for j := range scores {
					scores[j] = math.Exp(scores[j] - maxS)
					sum += scores[j]
				}
				for e := 0; e < headDim; e++ {
					var want float64
					for j := 0; j < seqKV; j++ {
						want += scores[j] / sum * float64(v[h*seqKV*headDim+j*headDim+e])
					}
					assert.InDelta(t, want, got[h*seqQ*headDim+i*headDim+e], 1e-4, "head %d row %d col %d", h, i, e)
				}
			}
		}
	})
	t.Run("long query runs in chunks with a short last chunk", func(t *testing.T) {
		const seqQ = 1030
		d, eng := cpuEngine(t)
		p := NewPlan(eng, backend.DriverContext{Driver: d})
		dQ, dK, dV, dOut := p.Input(seqQ*4), p.Input(4), p.Input(4), p.Input(seqQ*4)
		p.AttentionWithScores(dQ, dK, dV, dOut, 1, seqQ, 1, 1, 1, 1)
		assert.Equal(t, 6, p.Len())
		c, err := p.Build()
		require.NoError(t, err)
		defer c.Release()
		q := make([]float32, seqQ)
		for i := range q {
			q[i] = float32(i)
		}
		require.NoError(t, d.MemcpyH2D(c.Ptr(dQ), f32b(q)))
		require.NoError(t, d.MemcpyH2D(c.Ptr(dK), f32b([]float32{1})))
		require.NoError(t, d.MemcpyH2D(c.Ptr(dV), f32b([]float32{5})))
		require.NoError(t, c.Run())
		got := download(t, d, c.Ptr(dOut), seqQ)
		for i, g := range got {
			require.InDelta(t, 5, g, 1e-5, "row %d", i)
		}
	})
}

func TestBuilder_RMSNorm(t *testing.T) {
	t.Run("normalises by the root mean square", func(t *testing.T) {
		b, d := cpuBuilder(t)
		in := upload(t, d, []float32{3, 4})
		gamma := upload(t, d, []float32{1, 2})
		out := upload(t, d, make([]float32, 2))
		b.RMSNorm(in, gamma, out, 1, 2, 0)
		require.NoError(t, b.RunOnce())
		rms := math.Sqrt((9 + 16) / 2.0)
		got := download(t, d, out, 2)
		assert.InDelta(t, 3/rms, got[0], 1e-4)
		assert.InDelta(t, 2*4/rms, got[1], 1e-4)
	})
	t.Run("nil gamma records nothing", func(t *testing.T) {
		assertRecords(t, 0, func(b *Builder, x []backend.DevicePtr) { b.RMSNorm(x[0], nil, x[1], 2, 4, 1e-5) })
	})
}

func TestBuilder_Stream(t *testing.T) {
	t.Run("plan on the null stream gets its own", func(t *testing.T) {
		d, eng := cpuEngine(t)
		p := NewPlan(eng, backend.DriverContext{Driver: d})
		assert.NotNil(t, p.Stream())
		assert.Equal(t, p.stream, p.Stream())
	})
	t.Run("plan keeps the context's stream", func(t *testing.T) {
		d, eng := cpuEngine(t)
		st, err := d.CreateStream()
		require.NoError(t, err)
		p := NewPlan(eng, backend.DriverContext{Driver: d, Stream: st})
		assert.Equal(t, st, p.Stream())
		assert.Nil(t, p.stream)
	})
}
