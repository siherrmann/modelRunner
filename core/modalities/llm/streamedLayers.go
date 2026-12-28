package llm

import "github.com/siherrmann/gpuer/backend"

// streamedLayers holds the packed layers that every pass copies from host memory. Pinned memory is copied by the GPU itself, so as much of them as the
// process may still pin is pinned. The driver allocates that memory: a registered Go slice would stay pinned after the model is closed
// (backend.PinnedAllocator), and a process that loads one model after the other would run into the limit of the runtime.
type streamedLayers struct {
	driver backend.GPUDriver
	left   int64 // what may still be pinned
	free   []func()
}

// keep returns the memory to stream a layer from: a pinned copy of data, or data as it is where nothing can be pinned (any more).
func (s *streamedLayers) keep(data []byte) []byte {
	n := int64(len(data))
	d, ok := s.driver.(backend.PinnedAllocator)
	if !ok || n > s.left {
		return data
	}
	host, _, err := d.AllocPinned(n)
	if err != nil {
		return data
	}
	copy(host, data)
	s.free = append(s.free, func() { _ = d.FreePinned(host) })
	s.left -= n
	return host
}

// close returns the pinned memory; nothing may read a layer any more.
func (s *streamedLayers) close() {
	for _, f := range s.free {
		f()
	}
	s.free = nil
}
