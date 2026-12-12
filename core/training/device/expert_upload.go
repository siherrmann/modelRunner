package device

import (
	"container/list"
	"fmt"
	"sync"
	"time"

	"github.com/siherrmann/gpuer/backend"
)

// Pipelined, asynchronous upload of expert stacks. A pageable hipMemcpy of a 168 MB stack runs at ~10 GB/s; here P worker goroutines copy 32 MB
// chunks of the (memory-mapped) stack into pinned staging buffers and queue asynchronous DMA copies on a dedicated copy stream, so the CPU copy of one
// chunk overlaps the DMA of another and the whole upload overlaps the compute stream. The compute stream orders itself after a stack with a
// device-side event wait, and the next layer's stacks are prefetched while the current layer computes (the direction -- forward or backward through
// the layers -- is inferred from the order in which layers are used). The synchronous pageable copy only serves devices that cannot do this (no AsyncCopier or no pinned host memory).

const uploadChunk = 32 << 20

// defaultUploadWorkers is the default of Session.UploadWorkers (pinned staging slots / copy goroutines).
const defaultUploadWorkers = 3

type uploader struct {
	s      *Session
	ac     backend.AsyncCopier
	copyS  backend.Stream
	slots  [][]byte
	frees  []func()
	jobs   chan *expertStack
	done   sync.WaitGroup
	evPool []uintptr

	mu       sync.Mutex
	stat     UploadStats
	closedCh chan struct{}
}

// UploadStats are the counters of the asynchronous expert upload, reported by bench adapter.
type UploadStats struct {
	Stacks   int
	Bytes    int64
	Prefetch int           // stacks that were uploaded ahead of their first use
	WaitTime time.Duration // host time the compute side waited for a stack that was not ready
}

// UploadStats returns the counters since the session started.
func (s *Session) UploadStats() UploadStats {
	if s.up == nil {
		return UploadStats{}
	}
	s.up.mu.Lock()
	defer s.up.mu.Unlock()
	return s.up.stat
}

func (s *Session) initUploader() *uploader {
	if s.upInit {
		return s.up
	}
	s.upInit = true
	ac, ok := s.G.Driver.(backend.AsyncCopier)
	if !ok {
		return nil
	}
	cs, err := s.G.Driver.CreateStream()
	if err != nil {
		return nil
	}
	workers := s.UploadWorkers
	if workers <= 0 {
		workers = defaultUploadWorkers
	}
	u := &uploader{s: s, ac: ac, copyS: cs, jobs: make(chan *expertStack, 64), closedCh: make(chan struct{})}
	for i := 0; i < workers; i++ {
		b, free, pinned := backend.AllocHostBuffer(s.G.Driver, uploadChunk)
		if !pinned {
			free()
			for _, f := range u.frees {
				f()
			}
			_ = s.G.Driver.DestroyStream(cs)
			return nil
		}
		u.slots, u.frees = append(u.slots, b), append(u.frees, free)
	}
	s.up = u
	u.done.Add(1)
	go u.run()
	return u
}

func (s *Session) closeUploader() {
	u := s.up
	if u == nil {
		return
	}
	close(u.jobs)
	u.done.Wait()
	for _, ev := range u.evPool {
		u.ac.DestroyEvent(ev)
	}
	for _, f := range u.frees {
		f()
	}
	_ = s.G.Driver.DestroyStream(u.copyS)
	s.up = nil
}

func (u *uploader) event() (uintptr, error) {
	u.mu.Lock()
	if n := len(u.evPool); n > 0 {
		ev := u.evPool[n-1]
		u.evPool = u.evPool[:n-1]
		u.mu.Unlock()
		return ev, nil
	}
	u.mu.Unlock()
	return u.ac.NewEvent()
}

func (u *uploader) putEvent(ev uintptr) {
	u.mu.Lock()
	u.evPool = append(u.evPool, ev)
	u.mu.Unlock()
}

// run uploads queued stacks one after the other; the chunks of one stack are spread over the workers.
func (u *uploader) run() {
	defer u.done.Done()
	for st := range u.jobs {
		st.err = u.upload(st)
		close(st.ready)
	}
}

func (u *uploader) upload(st *expertStack) error {
	raw := st.raw
	n := (len(raw) + uploadChunk - 1) / uploadChunk
	var wg sync.WaitGroup
	errs := make([]error, len(u.slots))
	next := 0
	var nmu sync.Mutex
	for w := range u.slots {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			ev, err := u.event()
			if err != nil {
				errs[w] = err
				return
			}
			defer u.putEvent(ev)
			slot := u.slots[w]
			for {
				nmu.Lock()
				c := next
				next++
				nmu.Unlock()
				if c >= n {
					return
				}
				lo := c * uploadChunk
				hi := min(lo+uploadChunk, len(raw))
				copy(slot, raw[lo:hi])
				dst := st.dev.Offset(int64(lo), int64(hi-lo))
				if err := u.s.G.Driver.MemcpyH2DAsync(dst, slot[:hi-lo], u.copyS); err != nil {
					errs[w] = err
					return
				}
				if err := u.ac.RecordEvent(ev, u.copyS); err != nil {
					errs[w] = err
					return
				}
				if err := u.ac.EventSynchronize(ev); err != nil { // the slot is free again once its DMA finished
					errs[w] = err
					return
				}
			}
		}(w)
	}
	wg.Wait()
	for _, e := range errs {
		if e != nil {
			return e
		}
	}
	ev, err := u.event()
	if err != nil {
		return err
	}
	if err := u.ac.RecordEvent(ev, u.copyS); err != nil {
		return err
	}
	st.ev = ev
	u.mu.Lock()
	u.stat.Stacks++
	u.stat.Bytes += int64(len(raw))
	u.mu.Unlock()
	return nil
}

// start queues st for upload (device memory already allocated into st.dev).
func (u *uploader) start(st *expertStack) {
	st.ready = make(chan struct{})
	st.pending = true
	u.jobs <- st
}

// wait makes the compute stream order itself after st's upload (blocks the host only until the upload was queued completely).
func (u *uploader) wait(st *expertStack) error {
	if !st.pending {
		return nil
	}
	t0 := time.Now()
	<-st.ready
	if d := time.Since(t0); d > time.Millisecond {
		u.mu.Lock()
		u.stat.WaitTime += d
		u.mu.Unlock()
	}
	st.pending = false
	if st.err != nil {
		return fmt.Errorf("gpu: uploading expert stack: %w", st.err)
	}
	err := u.ac.StreamWaitEvent(u.s.stream, st.ev)
	// the event may only be recycled once the wait has been enqueued; the enqueue captured it
	u.putEvent(st.ev)
	st.ev = 0
	return err
}

// loadGroup makes sure every stack of a layer is resident or being uploaded. Called with stackMu held.
func (s *Session) loadGroup(g int, prefetch bool) error {
	for _, st := range s.stacks {
		if st.group != g || st.dev != nil {
			continue
		}
		if err := s.admit(st); err != nil {
			return err
		}
		s.up.start(st)
		if prefetch {
			s.up.mu.Lock()
			s.up.stat.Prefetch++
			s.up.mu.Unlock()
		}
	}
	return nil
}

// admit allocates device memory for st (evicting least recently used stacks of other layers) and enters it in the LRU.
func (s *Session) admit(st *expertStack) error {
	need := int64(len(st.raw))
	for s.stackBytes+need > s.stackCap && s.stackLRU.Len() > 0 {
		var victim *list.Element
		for el := s.stackLRU.Back(); el != nil; el = el.Prev() {
			if v := el.Value.(*expertStack); v.group != st.group && v.group != s.upGroup {
				victim = el
				break
			}
		}
		if victim == nil {
			break
		}
		old := victim.Value.(*expertStack)
		if old.pending {
			<-old.ready
			if old.err == nil && old.ev != 0 {
				s.up.putEvent(old.ev)
			}
			old.pending, old.ev = false, 0
		}
		if err := s.Sync(); err != nil { // kernels already queued may still read it
			return err
		}
		_ = s.G.Driver.Free(old.dev)
		s.stackBytes -= int64(len(old.raw))
		old.dev, old.elem = nil, nil
		s.stackLRU.Remove(victim)
	}
	p, err := s.G.Driver.Alloc(need)
	if err != nil {
		return fmt.Errorf("gpu: expert stack of %d MB: %w", need>>20, err)
	}
	st.dev, st.elem = p, s.stackLRU.PushFront(st)
	s.stackBytes += need
	s.stackUploads++
	s.stackUploadBytes += need
	return nil
}

func (st *expertStack) ensureAsync(u *uploader) (backend.DevicePtr, error) {
	s := st.s
	if st.group != s.upGroup || !s.upSeen {
		if s.upSeen && st.group != s.upGroup {
			if st.group > s.upGroup {
				s.upDir = 1
			} else {
				s.upDir = -1
			}
		}
		s.upGroup, s.upSeen = st.group, true
	}
	if err := s.loadGroup(st.group, false); err != nil {
		return nil, err
	}
	if s.upDir == 0 {
		s.upDir = 1
	}
	if next := st.group + s.upDir; next >= 0 && next*3 < len(s.stacks) {
		if err := s.loadGroup(next, true); err != nil {
			return nil, err
		}
	}
	if st.elem != nil {
		s.stackLRU.MoveToFront(st.elem)
	}
	if err := u.wait(st); err != nil {
		return nil, err
	}
	return st.dev, nil
}
