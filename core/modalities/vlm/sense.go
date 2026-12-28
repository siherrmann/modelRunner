package vlm

import (
	"fmt"
	"slices"
	"sync"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
)

// SENSE_CACHE_BYTES bounds the rows a sight and a hearing each keep in host memory: a conversation sends its media again
// with every turn.
const SENSE_CACHE_BYTES = 256 << 20

// tower is the encoder of a kind of medium on the device.
type tower[M any] struct {
	encode func(medium M) (backend.DevicePtr, error) // the caller frees the rows
	close  func()
}

// sense turns media of one kind into rows for a language model and remembers them. The tower is on the device only while
// it encodes: the memory belongs to the language model.
type sense[M any] struct {
	width int // of the rows, the width of the language model
	load  func(g *gpuer.Gpuer) (*tower[M], error)
	hash  func(medium M) [32]byte
	rows  func(medium M) (int, error)

	g     *gpuer.Gpuer
	mu    sync.Mutex
	kept  map[[32]byte][]byte
	order [][32]byte // of kept, the longest unused first
	bytes int
}

// Encode returns the rows of every medium as [rows, width] fp32 values. Media it has seen lately come from host memory.
func (s *sense[M]) Encode(media []M) (_ [][]byte, err error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	var t *tower[M]
	defer func() {
		if t != nil {
			t.close()
		}
	}()
	out := make([][]byte, len(media))
	for i, m := range media {
		hash := s.hash(m)
		if out[i] = s.recall(hash); out[i] != nil {
			continue
		}
		if t == nil {
			if t, err = s.load(s.g); err != nil {
				return nil, fmt.Errorf("loading the tower: %w", err)
			}
		}
		if out[i], err = s.encodeOne(t, m); err != nil {
			return nil, fmt.Errorf("number %d: %w", i+1, err)
		}
		s.keep(hash, out[i])
	}
	return out, nil
}

// encodeOne runs one medium through the tower and brings its rows to the host.
func (s *sense[M]) encodeOne(t *tower[M], medium M) ([]byte, error) {
	n, err := s.rows(medium)
	if err != nil {
		return nil, err
	}
	rows, err := t.encode(medium)
	if err != nil {
		return nil, err
	}
	defer func() { _ = s.g.Driver.Free(rows) }()
	data := make([]byte, n*s.width*4)
	if err := s.g.Driver.MemcpyD2H(data, rows); err != nil {
		return nil, fmt.Errorf("reading the rows: %w", err)
	}
	return data, nil
}

// recall returns the rows of a medium, nil when they are not kept.
func (s *sense[M]) recall(hash [32]byte) []byte {
	data := s.kept[hash]
	if data != nil {
		s.forget(hash)
		s.keep(hash, data)
	}
	return data
}

// keep remembers the rows of a medium in place of those that were not used for longest.
func (s *sense[M]) keep(hash [32]byte, data []byte) {
	for len(s.order) > 0 && s.bytes+len(data) > SENSE_CACHE_BYTES {
		s.forget(s.order[0])
	}
	if s.kept == nil {
		s.kept = map[[32]byte][]byte{}
	}
	s.kept[hash], s.order, s.bytes = data, append(s.order, hash), s.bytes+len(data)
}

// forget drops the rows of a medium.
func (s *sense[M]) forget(hash [32]byte) {
	if i := slices.Index(s.order, hash); i >= 0 {
		s.order = slices.Delete(s.order, i, i+1)
		s.bytes -= len(s.kept[hash])
		delete(s.kept, hash)
	}
}

// Close forgets everything.
func (s *sense[M]) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.kept, s.order, s.bytes = nil, nil, 0
	return nil
}
