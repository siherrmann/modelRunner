package llm

import (
	"sync"
)

// coldReader reads the cold layers of one streamed pass (one decode step, one prefill tile) from the file-backed cold store into a ring of pinned host buffers,
// ahead of the host-to-device copies that stage them (baseline/QwenDecodeCoder-report.md). Without it the one thread that launches the layer programs also did every
// read -- 12 ms of memory copy per 200 MB layer -- in line with its launches and event waits, so a step took the sum of reads, launches and waits instead of the
// longest of them. The reader runs `len(scratch)` jobs ahead of the copies; a buffer is overwritten only after the copy that used it has completed.
type coldReader struct {
	layers  []int // job -> layer
	scratch [][]byte
	ready   []chan struct{} // closed by the reader once job j's bytes are in scratch[j%K]
	queued  []chan struct{} // closed by the consumer once job j's copy is queued and its completion event is recorded
	n       []int
	err     []error
	stop    chan struct{}
	done    chan struct{}
	once    sync.Once
}

// startColdReader starts reading the given layers in order. read fills dst with the layer's bytes; waitFree(k) blocks until the last copy out of scratch[k] (if any)
// has completed.
func startColdReader(layers []int, scratch [][]byte, read func(layer int, dst []byte) (int, error), waitFree func(k int) error) *coldReader {
	r := &coldReader{
		layers: layers, scratch: scratch,
		ready: make([]chan struct{}, len(layers)), queued: make([]chan struct{}, len(layers)),
		n: make([]int, len(layers)), err: make([]error, len(layers)),
		stop: make(chan struct{}), done: make(chan struct{}),
	}
	for j := range layers {
		r.ready[j], r.queued[j] = make(chan struct{}), make(chan struct{})
	}
	k := len(scratch)
	go func() {
		defer close(r.done)
		for j, l := range layers {
			if j >= k {
				select {
				case <-r.queued[j-k]:
				case <-r.stop:
					return
				}
			}
			slot := j % k
			err := waitFree(slot)
			if err == nil {
				r.n[j], err = read(l, scratch[slot])
			}
			r.err[j] = err
			close(r.ready[j])
			if err != nil {
				return
			}
		}
	}()
	return r
}

// take blocks until job j has been read and returns its bytes.
func (r *coldReader) take(j int) ([]byte, error) {
	<-r.ready[j]
	if r.err[j] != nil {
		return nil, r.err[j]
	}
	return r.scratch[j%len(r.scratch)][:r.n[j]], nil
}

// release tells the reader that the copy out of job j's buffer has been queued, with its completion event recorded: the buffer may be reused once that event completes.
func (r *coldReader) release(j int) { close(r.queued[j]) }

// close stops the reader and waits for it.
func (r *coldReader) close() {
	r.once.Do(func() { close(r.stop) })
	<-r.done
}

// coldReadAhead is how many cold layers the reader may hold ahead of the copies: the number of pinned host buffers (each as large as the biggest layer).
const coldReadAhead = 4
