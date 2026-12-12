package llm

import (
	"fmt"
	"os"
	"runtime"
	"sort"
	"sync"
	"sync/atomic"
	"time"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
)

// readView returns exactly the n bytes at file offset off as a slice into *bounce (an aligned worker-private scratch
// that grows on demand); the view is only valid until the next call with the same bounce.
func (d *directFile) readView(off, n int64, bounce *[]byte) ([]byte, error) {
	start := off &^ (ioAlign - 1)
	end := (off + n + ioAlign - 1) &^ (ioAlign - 1)
	need := int(end - start)
	if len(*bounce) < need {
		*bounce = alignedBytes(need)
	}
	buf := (*bounce)[:need]
	got, err := d.f.ReadAt(buf, start)
	if int64(got) < off-start+n {
		if err == nil {
			err = fmt.Errorf("short read")
		}
		return nil, err
	}
	return buf[off-start : off-start+n], nil
}

// allocAndFill allocates the host memory of every routed layer (pinned driver memory, a plain driver allocation on
// the CPU platform, or a VRAM slab for layers over the pinned budget) and fills it.
func (s *expertStore) allocAndFill(ex formats.LayerWeightExtractor, layerBytes, pinBudget int64, verbose bool, release func()) error {
	pa, hasPA := s.driver.(backend.PinnedAllocator)
	ac, canPin := s.driver.(backend.AsyncCopier)
	hp, hasHostPtr := s.driver.(interface {
		HostDevicePtr(b []byte) (backend.DevicePtr, bool)
	})
	var pinnedBytes int64
	for l := 0; l < s.layers; l++ {
		if !s.isMoE[l] {
			continue
		}
		switch {
		case s.pinned && pinnedBytes+layerBytes > pinBudget:
			// over the pinned budget: park the layer in VRAM for good (filled through a pinned scratch slab below)
			vp, err := s.driver.Alloc(layerBytes)
			if err != nil || vp == nil {
				return fmt.Errorf("expert store: layer %d does not fit the pinned-memory budget (%.1f GiB) and %d MB of VRAM could not be allocated for it: %v", l, float64(pinBudget)/(1<<30), layerBytes>>20, err)
			}
			s.hostPtrs[l], s.vram[l] = vp, true
		case s.pinned && hasPA:
			buf, dp, err := pa.AllocPinned(layerBytes)
			if err != nil {
				return fmt.Errorf("expert store: allocating pinned memory for layer %d (%d MB): %w", l, layerBytes>>20, err)
			}
			pinnedBytes += layerBytes
			s.hostBufs[l], s.hostPtrs[l], s.pinnedAlloc[l] = buf, dp, true
			s.hostSize += layerBytes
		case s.pinned && canPin && hasHostPtr:
			pinnedBytes += layerBytes
			buf := make([]byte, layerBytes)
			if err := ac.PinHost(buf); err != nil {
				return fmt.Errorf("expert store: pinning layer %d (%d MB): %w", l, layerBytes>>20, err)
			}
			dp, ok := hp.HostDevicePtr(buf)
			if !ok {
				return fmt.Errorf("expert store: the driver reported no device address for the pinned host range of layer %d", l)
			}
			s.hostBufs[l], s.hostPtrs[l] = buf, dp
			s.hostSize += layerBytes
		default:
			// CPU backend (device memory is host memory) or a unified-memory GPU: a plain driver allocation.
			p, err := s.driver.Alloc(layerBytes)
			if err != nil || p == nil {
				return fmt.Errorf("expert store: allocating layer %d (%d MB): %v", l, layerBytes>>20, err)
			}
			s.hostOnly[l], s.hostPtrs[l] = p, p
			s.hostSize += layerBytes
		}
	}

	var rd *gguf.Reader
	if gx, ok := ex.(interface{ Reader() *gguf.Reader }); ok {
		rd = gx.Reader()
	}
	var layersAsc []int
	for l := 0; l < s.layers; l++ {
		if s.isMoE[l] {
			layersAsc = append(layersAsc, l)
		}
	}

	// The repacked cache only pays off for big stores (a tiny test model must not litter the user's cache directory).
	var cache *expertCacheFile
	if rd != nil && int64(len(layersAsc))*layerBytes >= expertCacheMinBytes {
		cache = newExpertCacheFile(rd, s, layersAsc)
	}
	var cacheRd, srcRd *directFile
	var writer *expertCacheWriter
	t0 := time.Now()
	fromCache := false
	if cache != nil && cache.valid() {
		if r, err := openDirectReader(cache.path); err == nil {
			cacheRd, fromCache = r, true
			defer r.Close()
		}
	}
	if !fromCache && rd != nil && rd.Path() != "" {
		if r, err := openDirectReader(rd.Path()); err == nil {
			srcRd = r
			defer r.Close()
		}
		if cache != nil {
			writer = cache.createWriter(verbose)
		}
	}

	var firstErr atomic.Value
	var done atomic.Int32
	fillOne := func(l int, dst []byte, bounce *[]byte, async bool) {
		var err error
		if fromCache {
			err = cache.readLayer(cacheRd, l, dst)
		} else {
			err = s.fillLayer(ex, rd, srcRd, l, dst, bounce)
		}
		if err != nil {
			firstErr.CompareAndSwap(nil, err)
			return
		}
		if writer != nil {
			writer.writeLayer(l, dst, async)
		}
		if n := done.Add(1); release != nil && n%6 == 0 {
			release()
		}
	}
	dstOf := func(l int) []byte {
		if s.hostBufs[l] != nil {
			return s.hostBufs[l]
		}
		return s.hostOnly[l].(interface{ Bytes() []byte }).Bytes()
	}

	// Phase 1: layers with their own host buffer. File reads go in disk order; two workers overlap the unit scatter
	// copy of one layer with the read of the next.
	var order []int
	for _, l := range layersAsc {
		if !s.vram[l] {
			order = append(order, l)
		}
	}
	if rd != nil && !fromCache {
		first := "ffn_gate_exps"
		if s.inkling {
			first = "ffn_gate_up_exps"
		}
		off := func(l int) int64 {
			v, _ := rd.TensorFileOffset(fmt.Sprintf("blk.%d.%s.weight", l, first))
			return v
		}
		sort.Slice(order, func(a, b int) bool { return off(order[a]) < off(order[b]) })
	}
	workers := 2
	if rd == nil {
		workers = min(4, max(1, runtime.NumCPU()/2))
	}
	jobs := make(chan int)
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var bounce []byte
			for l := range jobs {
				fillOne(l, dstOf(l), &bounce, true)
			}
		}()
	}
	for _, l := range order {
		jobs <- l
	}
	close(jobs)
	wg.Wait()
	if e := firstErr.Load(); e != nil {
		writer.abort()
		return e.(error)
	}

	// Phase 2: VRAM-resident layers, one at a time through a pinned scratch slab (never a layer-sized Go slice).
	var scratch []byte
	var freeScratch func()
	var bounce []byte
	for _, l := range layersAsc {
		if !s.vram[l] {
			continue
		}
		if scratch == nil {
			scratch, freeScratch, _ = backend.AllocHostBuffer(s.driver, layerBytes)
			defer func() { freeScratch() }()
		}
		fillOne(l, scratch, &bounce, false)
		if e := firstErr.Load(); e != nil {
			writer.abort()
			return e.(error)
		}
		if err := s.driver.MemcpyH2D(s.hostPtrs[l], scratch); err != nil {
			writer.abort()
			return fmt.Errorf("expert store: uploading VRAM-resident layer %d: %w", l, err)
		}
	}
	writer.finish(verbose)
	if release != nil {
		release()
	}
	if verbose {
		src := "checkpoint"
		if fromCache {
			src = "repacked cache"
		}
		fmt.Fprintf(os.Stderr, "[moe] experts loaded from the %s in %.1fs (%.1f GB host, %d layers in VRAM)\n", src, time.Since(t0).Seconds(), float64(s.hostSize)/(1<<30), countTrue(s.vram))
	}
	return nil
}

func (w *expertCacheWriter) abort() {
	if w == nil {
		return
	}
	w.wg.Wait()
	w.f.Close()
	os.Remove(w.c.path)
}

// fillLayer builds layer l's unit slab in dst: gate/up/down of expert e land at e*unitBytes + {0, matBytes, 2*matBytes}.
func (s *expertStore) fillLayer(ex formats.LayerWeightExtractor, rd *gguf.Reader, src *directFile, l int, dst []byte, bounce *[]byte) error {
	if s.inkling {
		return s.fillLayerInkling(ex, l, dst)
	}
	if s.qwen4 {
		return s.fillLayerQwen4(ex, l, dst)
	}
	E, mb, ub := int64(s.experts), s.matBytes, s.unitBytes
	const expertsPerRead = 8
	for m, role := range []string{"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"} {
		name := fmt.Sprintf("blk.%d.%s.weight", l, role)
		if rd != nil {
			if _, found := rd.Tensors()[name]; found {
				base, _ := rd.TensorFileOffset(name)
				// experts of one matrix are contiguous in the file: read them in order, a few at a time
				for e0 := int64(0); e0 < E; e0 += expertsPerRead {
					n := min(int64(expertsPerRead), E-e0)
					var view []byte
					if src != nil {
						var err error
						if view, err = src.readView(base+e0*mb, n*mb, bounce); err != nil {
							return fmt.Errorf("expert store: layer %d %s: %w", l, role, err)
						}
					} else {
						if len(*bounce) < int(n*mb) {
							*bounce = make([]byte, n*mb)
						}
						view = (*bounce)[:n*mb]
						if _, err := rd.ReadTensorAt(name, e0*mb, view); err != nil {
							return fmt.Errorf("expert store: layer %d %s: %w", l, role, err)
						}
					}
					for i := int64(0); i < n; i++ {
						copy(dst[(e0+i)*ub+int64(m)*mb:(e0+i)*ub+int64(m+1)*mb], view[i*mb:(i+1)*mb])
					}
				}
				continue
			}
		}
		t, ok := ex.GetTensorInfo(name)
		if !ok || int64(len(t.Data)) != E*mb {
			return fmt.Errorf("expert store: layer %d tensor %s is missing or has %d bytes, want %d", l, role, len(t.Data), E*mb)
		}
		for e := int64(0); e < E; e++ {
			copy(dst[e*ub+int64(m)*mb:e*ub+int64(m+1)*mb], t.Data[e*mb:(e+1)*mb])
		}
	}
	return nil
}
