package llm

import (
	"math/rand"
	"sort"
	"testing"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/media/text/tokenmask"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// wideAutomaton: state 0 allows a long sorted token list (wider than any gather width), every token leads to the terminal state 1.
type wideAutomaton struct{ allowed []int32 }

func (a *wideAutomaton) Allowed(s tokenmask.State) []int32 {
	if s == 0 {
		return a.allowed
	}
	return nil
}
func (a *wideAutomaton) Step(s tokenmask.State, tok int32) (tokenmask.State, bool) {
	if s != 0 {
		return s, false
	}
	i := sort.Search(len(a.allowed), func(i int) bool { return a.allowed[i] >= tok })
	if i < len(a.allowed) && a.allowed[i] == tok {
		return 1, true
	}
	return s, false
}
func (a *wideAutomaton) Terminal(s tokenmask.State) bool { return s == 1 }

// TestConstrainer_WideRowsOnDevice: the FirstInSet device op (LaunchWide / AcceptWide) decides rows whose legal set is wider than the
// gather exactly as the host Pick did (PickFromCandidates), on randomized candidate lists and legal sets.
func TestConstrainer_WideRowsOnDevice(t *testing.T) {
	g, ctx := newCPUCtx(t)
	constrainWideBody(t, g, ctx)
}

// The same on the ROCm platform: Gather and FirstInSet run as compiled (HIP graph) programs there.
func TestConstrainer_WideRowsOnDeviceROCm(t *testing.T) {
	g, err := gpuer.New(gpuer.PLATFORM_RO_CM)
	if err != nil || g == nil || g.Driver == nil {
		t.Skipf("ROCm unavailable: %v", err)
	}
	stream, err := g.Driver.CreateStream()
	require.NoError(t, err)
	t.Cleanup(func() { g.Driver.DestroyStream(stream); g.Close() })
	constrainWideBody(t, g, backend.DriverContext{Driver: g.Driver, Stream: stream})
}

func constrainWideBody(t *testing.T, g *gpuer.Gpuer, ctx backend.DriverContext) {
	const vocab, K, width, rows = 600, 64, 8, 5
	rng := rand.New(rand.NewSource(11))
	for trial := 0; trial < 60; trial++ {
		autos := make([]tokenmask.Automaton, rows)
		sets := make([][]int32, rows)
		for r := 0; r < rows; r++ {
			n := width + 1 + rng.Intn(120)
			seen := map[int32]bool{}
			var ids []int32
			for len(ids) < n {
				if v := int32(rng.Intn(vocab)); !seen[v] {
					seen[v] = true
					ids = append(ids, v)
				}
			}
			sort.Slice(ids, func(i, j int) bool { return ids[i] < ids[j] })
			sets[r] = ids
			autos[r] = &wideAutomaton{allowed: ids}
		}
		dev := NewConstrainerFor(autos, width)
		host := NewConstrainerFor(autos, width)
		t.Cleanup(func() { dev.Close(ctx) })

		topI := make([]int32, rows*K)
		topV := make([]float32, rows*K)
		for i := range topI {
			topI[i] = int32(rng.Intn(vocab+40)) - 20 // includes negative (unused) slots
			topV[i] = float32(K*rows - i)
		}
		if trial%7 == 0 { // a row whose candidates miss its legal set entirely: the degraded pick
			for j := 0; j < K; j++ {
				topI[j] = -1
			}
		}
		pt, err := g.Driver.Alloc(int64(len(topI) * 4))
		require.NoError(t, err)
		t.Cleanup(func() { g.Driver.Free(pt) })
		require.NoError(t, g.Driver.MemcpyH2D(pt, sliceAsBytes(topI)))
		lg, err := g.Driver.Alloc(int64(rows * vocab * 4))
		require.NoError(t, err)
		t.Cleanup(func() { g.Driver.Free(lg) })

		dev.Gather(ctx, g.Engine, lg, vocab)
		for r := 0; r < rows; r++ {
			require.True(t, dev.WideRow(r))
			require.False(t, dev.DeviceRow(r))
		}
		require.False(t, dev.NeedsCandidates(), "wide rows need no host candidates")
		require.NoError(t, dev.LaunchWide(ctx, g.Engine, pt, K))
		require.NoError(t, g.Driver.SynchronizeDevice())
		require.NoError(t, dev.ReadWide(g.Driver))
		for r := 0; r < rows; r++ {
			got, ok := dev.AcceptWide(r)
			require.True(t, ok)
			want, constrained := host.Pick(r, topI[r*K:(r+1)*K], topV[r*K:(r+1)*K])
			require.True(t, constrained)
			assert.Equal(t, want, got, "trial %d row %d", trial, r)
		}
		assert.Equal(t, host.Stats(), dev.Stats(), "trial %d: same degraded picks / releases", trial)
	}
}
