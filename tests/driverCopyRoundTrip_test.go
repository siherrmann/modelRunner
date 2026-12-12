package tests

import (
	"bytes"
	"fmt"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
)

// Device copies of the shapes the chunk store issues: H2D from a Go slice, D2H into
// a sub-slice of a larger Go slice, at sizes and offsets that are not page multiples.
func TestDriverCopyRoundTripShapes(t *testing.T) {
	requireE2E(t)
	g, err := gpuer.New(gpuer.PLATFORM_AUTO)
	require.NoError(t, err)
	defer g.Close()
	drv := g.Driver
	const total = 64 << 20
	dev, err := drv.Alloc(total)
	require.NoError(t, err)
	defer drv.Free(dev)
	r := rand.New(rand.NewSource(1))
	for _, n := range []int{4096, 36864, 147456, 288 * 512, 288 * 768, 1 << 20, 3<<20 + 77} {
		for _, off := range []int64{0, 4096, 1000, 288 * 256} {
			src := make([]byte, n)
			r.Read(src)
			require.NoError(t, drv.MemcpyH2D(dev.Offset(off, int64(n)), src))
			require.NoError(t, drv.SynchronizeDevice())
			big := make([]byte, n+8192)
			for _, doff := range []int{0, 288 * 3, 4096 + 5} {
				if doff+n > len(big) {
					continue
				}
				dst := big[doff : doff+n]
				require.NoError(t, drv.MemcpyD2HDirect(dst, dev.Offset(off, int64(n))))
				if !bytes.Equal(src, dst) {
					for i := range src {
						if src[i] != dst[i] {
							t.Fatalf("n=%d off=%d doff=%d: first difference at byte %d (page %d, in-page %d)", n, off, doff, i, i/4096, i%4096)
						}
					}
				}
			}
		}
	}
}

// BenchmarkDriverH2D measures host-to-device copies of the shapes the chunk
// store issues, from pageable memory and from memory registered with PinHost.
func BenchmarkDriverH2D(b *testing.B) {
	requireE2E(b)
	g, err := gpuer.New(gpuer.PLATFORM_AUTO)
	require.NoError(b, err)
	defer g.Close()
	drv := g.Driver
	dev, err := drv.Alloc(256 << 20)
	require.NoError(b, err)
	defer drv.Free(dev)
	ac, ok := drv.(interface{ PinHost([]byte) error })
	require.True(b, ok)
	for _, n := range []int{73728, 1 << 20, 8 << 20, 32 << 20} {
		pinned := make([]byte, n)
		require.NoError(b, ac.PinHost(pinned))
		for _, c := range []struct {
			name string
			buf  []byte
		}{{"pageable", make([]byte, n)}, {"pinned", pinned}} {
			b.Run(fmt.Sprintf("%s/%d", c.name, n), func(b *testing.B) {
				b.ReportAllocs()
				b.SetBytes(int64(n))
				require.NoError(b, drv.SynchronizeDevice())
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					require.NoError(b, drv.MemcpyH2D(dev.Offset(int64(i%3)*int64(n), int64(n)), c.buf))
				}
				require.NoError(b, drv.SynchronizeDevice())
			})
		}
	}
}

// BenchmarkDriverD2D measures device-to-device copies of chunk-store sized runs.
func BenchmarkDriverD2D(b *testing.B) {
	requireE2E(b)
	g, err := gpuer.New(gpuer.PLATFORM_AUTO)
	require.NoError(b, err)
	defer g.Close()
	drv := g.Driver
	src, err := drv.Alloc(128 << 20)
	require.NoError(b, err)
	defer drv.Free(src)
	dst, err := drv.Alloc(128 << 20)
	require.NoError(b, err)
	defer drv.Free(dst)
	for _, n := range []int{73728, 147456, 1 << 20, 3 << 20} {
		b.Run(fmt.Sprint(n), func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(n))
			require.NoError(b, drv.SynchronizeDevice())
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				require.NoError(b, drv.MemcpyD2D(dst, int64(i%20)*int64(n), src, int64(i%17)*int64(n), int64(n)))
			}
			require.NoError(b, drv.SynchronizeDevice())
		})
	}
}
