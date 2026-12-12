package device

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
)

// Host->device uploads that are ordered with the compute stream.
//
// hipMemcpy and cuMemcpy wait for earlier launches, so on ROCm/CUDA a buffer that queued kernels still read can be
// refilled with a plain MemcpyH2D. gpuer's Metal MemcpyH2D instead writes the shared buffer immediately. The trainer
// refills pooled, scratch and staging buffers all the time, so on Metal an upload must not touch a buffer the GPU may
// still use (found on Apple hardware: TestFullDeviceTrainingTracksHost, TestDeviceGraphGroupedMoEMatchesHost/stored).
// Waiting for the device before every upload is correct but serializes thousands of launches per step. Instead the
// bytes go into a slot of a staging arena that no queued work references, and a blit on the compute stream copies them
// into place in order. Slots are recycled only after the session itself waited for the device (syncDevice), when no
// queued work can reference them any more.

const (
	stagingChunkBytes = 64 << 20 // one arena buffer
	maxStagingChunks  = 8        // beyond this the session syncs and recycles the arena
	stagingAlign      = 256
)

type stagingArena struct {
	bufs []backend.DevicePtr
	cur  int   // buffer being filled
	off  int64 // next free byte in bufs[cur]
}

// reset makes every slot reusable; only valid when no queued work references the arena.
func (a *stagingArena) reset() { a.cur, a.off = 0, 0 }

// slot returns n bytes of the arena that no queued work references, or ok=false if the arena is full.
func (a *stagingArena) slot(s *Session, n int64) (backend.DevicePtr, bool, error) {
	n = (n + stagingAlign - 1) &^ (stagingAlign - 1)
	for {
		if a.cur < len(a.bufs) {
			if a.off+n <= stagingChunkBytes {
				p := a.bufs[a.cur].Offset(a.off, n)
				a.off += n
				return p, true, nil
			}
			a.cur, a.off = a.cur+1, 0
			continue
		}
		if len(a.bufs) >= maxStagingChunks {
			return nil, false, nil
		}
		p, err := s.G.Driver.Alloc(stagingChunkBytes)
		if err != nil {
			return nil, false, fmt.Errorf("gpu: staging buffer: %w", err)
		}
		a.bufs = append(a.bufs, p)
	}
}

func (a *stagingArena) free(s *Session) {
	for _, p := range a.bufs {
		_ = s.G.Driver.Free(p)
	}
	a.bufs = nil
	a.reset()
}

// syncDevice waits for all queued work; afterwards the staging arena is free again.
func (s *Session) syncDevice() error {
	if err := s.G.Driver.SynchronizeDevice(); err != nil {
		return err
	}
	s.arena.reset()
	return nil
}

// orderedUploads reports whether uploads go through the staging arena (Metal) or straight to MemcpyH2D.
func (s *Session) orderedUploads() bool { return s.G.Driver.Name() == "metal" }

// h2d copies host bytes into device memory, ordered after every launch queued so far.
func (s *Session) h2d(p backend.DevicePtr, b []byte) error {
	if len(b) == 0 {
		return nil
	}
	if !s.orderedUploads() {
		return s.G.Driver.MemcpyH2D(p, b)
	}
	n := int64(len(b))
	if n%4 != 0 || n > stagingChunkBytes { // blits need 4-byte multiples; huge copies are rare (weights at load time)
		s.prof.Syncs++
		if err := s.syncDevice(); err != nil {
			return err
		}
		return s.G.Driver.MemcpyH2D(p, b)
	}
	st, ok, err := s.arena.slot(s, n)
	if err != nil {
		return err
	}
	if !ok { // arena full: wait once, then everything is free
		s.prof.Syncs++
		if err := s.syncDevice(); err != nil {
			return err
		}
		if st, ok, err = s.arena.slot(s, n); err != nil || !ok {
			return fmt.Errorf("gpu: staging arena unavailable after sync: %v", err)
		}
	}
	if err := s.G.Driver.MemcpyH2D(st, b); err != nil { // the slot is referenced by no queued work
		return err
	}
	return s.G.Driver.MemcpyD2DAsync(p, 0, st, 0, n, s.ctx.Stream)
}
