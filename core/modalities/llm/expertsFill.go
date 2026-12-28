package llm

import (
	"errors"
	"fmt"
	"os"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core/formats"
)

// expertSlab is where the experts of a layer are written while they are loaded, expert after expert: the first ones go to VRAM and wait in a buffer,
// the others are at their place already.
type expertSlab struct {
	unit      int64
	hot, host []byte
}

// expert is the memory of an expert.
func (b expertSlab) expert(e int) []byte {
	at := int64(e) * b.unit
	if at < int64(len(b.hot)) {
		return b.hot[at:][:b.unit]
	}
	return b.host[at-int64(len(b.hot)):][:b.unit]
}

// expertCacheMinBytes is ExpertOptions.CacheMinBytes unless it is set: the repacked cache only pays off for large models.
const expertCacheMinBytes = 1 << 30

// openCache finds the repacked cache file for the store: with a reader if it is there, else with a writer if it should be written.
func (s *expertStore) openCache(load expertLoad, layers []int) (cache *expertCacheFile, reader *directFile, writer *expertCacheWriter) {
	var total int64
	for _, l := range layers {
		total += s.layerBytes(l)
	}
	least := load.Options.CacheMinBytes
	if least == 0 {
		least = expertCacheMinBytes
	}
	if load.Checkpoint == "" || total < least || s.stage != nil { // cold experts stay in the checkpoint
		return nil, nil, nil
	}
	if cache = newExpertCacheFile(load.Options.CacheDir, load.Checkpoint, s, layers); cache == nil {
		return nil, nil, nil
	}
	if cache.valid() {
		if reader, err := openDirectReader(cache.path); err == nil {
			return cache, reader, nil
		}
	}
	return cache, nil, cache.createWriter(load.Verbose)
}

// fill loads the experts of every routed layer to their first places.
func (s *expertStore) fill(load expertLoad) error {
	var layers []int
	var hotBytes int64
	for l, y := range s.places {
		if y != nil {
			layers = append(layers, l)
			hotBytes = max(hotBytes, int64(y.hot)*y.unit)
		}
	}
	began := time.Now()
	cache, reader, writer := s.openCache(load, layers)
	if reader != nil {
		defer reader.Close()
	}

	fillOne := func(l int, hot []byte, bounce *[]byte) error {
		y := s.places[l]
		slab := expertSlab{unit: y.unit, hot: hot[:int64(y.hot)*y.unit]}
		if y.host != nil {
			slab.host = y.host.bytes[:int64(y.warm)*y.unit]
		}
		var err error
		if reader != nil {
			err = cache.readLayer(reader, l, slab)
		} else {
			err = s.fillLayer(l, slab, bounce)
		}
		if err != nil {
			return fmt.Errorf("expert store: layer %d: %w", l, err)
		}
		writer.writeLayer(l, slab)
		if y.hot == 0 {
			return nil
		}
		if err := s.driver.MemcpyH2D(y.vram, slab.hot); err != nil {
			return fmt.Errorf("expert store: uploading layer %d: %w", l, err)
		}
		return nil
	}

	// The checkpoint is read in the order of the disk; two workers overlap the conversion of one layer with the read of the next.
	if reader == nil {
		slices.SortStableFunc(layers, func(a, b int) int { return int(s.source.position(a) - s.source.position(b)) })
	}
	jobs := make(chan int, len(layers))
	for _, l := range layers {
		jobs <- l
	}
	close(jobs)
	var done atomic.Int32
	var failed atomic.Bool
	errs := make([]error, 2)
	var wg sync.WaitGroup
	for w := range errs {
		wg.Add(1)
		go func() {
			defer wg.Done()
			hot, free, _ := backend.AllocHostBuffer(s.driver, hotBytes)
			defer free()
			var bounce []byte
			for l := range jobs {
				if failed.Load() {
					return
				}
				if errs[w] = fillOne(l, hot, &bounce); errs[w] != nil {
					failed.Store(true)
					return
				}
				if n := done.Add(1); load.Release != nil && n%6 == 0 {
					load.Release()
				}
			}
		}()
	}
	wg.Wait()
	if err := errors.Join(errs...); err != nil {
		writer.abort()
		return err
	}
	writer.finish(load.Verbose)
	if load.Release != nil {
		load.Release()
	}
	if load.Verbose {
		from := "checkpoint"
		if reader != nil {
			from = "repacked cache"
		}
		fmt.Fprintf(os.Stderr, "[moe] experts loaded from the %s in %.1fs\n", from, time.Since(began).Seconds())
	}
	return nil
}

// fillLayer writes the units of layer l to dst: gate, up and down of every expert that has a place, in the format of the layer.
func (s *expertStore) fillLayer(l int, dst expertSlab, bounce *[]byte) error {
	experts := int(int64(len(dst.hot)+len(dst.host)) / dst.unit)
	for i, p := range s.stored[l].parts {
		to := s.geometry[l].typeOf(p.first)
		at, size := s.geometry[l].matrices(p.first, p.count)
		for first := 0; first < experts; {
			stored, err := s.source.batch(l, i, first, experts-first, bounce)
			if err != nil {
				return err
			}
			n := int(int64(len(stored)) / p.size)
			errs := make([]error, n)
			formats.ParallelRanges(n, func(lo, hi int) {
				for k := lo; k < hi; k++ {
					if err := convertWeights(p.typ, stored[int64(k)*p.size:][:p.size], to, dst.expert(first + k)[at:][:size], s.stored[l].values(p)); err != nil {
						errs[k] = fmt.Errorf("expert %d: %w", first+k, err)
					}
				}
			})
			if err := errors.Join(errs...); err != nil {
				return err
			}
			first += n
		}
	}
	return nil
}
