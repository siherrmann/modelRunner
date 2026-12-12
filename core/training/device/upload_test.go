package device

import (
	"testing"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
)

// TestH2DOrderedUploads uploads more than one staging chunk of data (the arena rolls over) and reads every buffer
// back; on Metal this exercises the staging arena + stream-ordered blit, elsewhere the direct copy.
func TestH2DOrderedUploads(t *testing.T) {
	s, err := NewSession(gpuer.PLATFORM_AUTO)
	if err != nil {
		t.Skipf("no gpuer device: %v", err)
	}
	t.Cleanup(func() { _ = s.Close() })
	t.Logf("device: %s, ordered uploads: %v", s.G.Driver.Name(), s.orderedUploads())
	s.mu.Lock()
	defer s.mu.Unlock()
	const n = 1 << 20 // 4 MB per buffer, 20 buffers = 80 MB > stagingChunkBytes
	var ptrs []backend.DevicePtr
	defer func() {
		for _, p := range ptrs {
			_ = s.G.Driver.Free(p)
		}
	}()
	for i := 0; i < 20; i++ {
		p, err := s.G.Driver.Alloc(n * 4)
		if err != nil {
			t.Fatal(err)
		}
		ptrs = append(ptrs, p)
		v := make([]float32, n)
		for j := range v {
			v[j] = float32(i*1000 + j%997)
		}
		if err := s.h2d(p, f32bytes(v)); err != nil {
			t.Fatal(err)
		}
	}
	got := make([]float32, n)
	for i, p := range ptrs {
		if err := s.download(p, got); err != nil {
			t.Fatal(err)
		}
		for _, j := range []int{0, 1, n / 2, n - 1} {
			if want := float32(i*1000 + j%997); got[j] != want {
				t.Fatalf("buffer %d element %d: got %v want %v", i, j, got[j], want)
			}
		}
	}
	if s.orderedUploads() && s.arena.cur != 0 {
		t.Fatalf("the download synced the device; the arena should be reset, cur=%d", s.arena.cur)
	}
}
