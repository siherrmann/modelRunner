package llm

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"unsafe"

	"github.com/siherrmann/modelrunner/core/formats/gguf"
)

// Loading the routed experts: straight from the checkpoint file (unbuffered reads, no page cache, no staging copy
// of the whole layer) into the pinned expert buffers, and -- optionally -- through a persistent repacked cache file.
//
// The checkpoint stores each expert matrix as one tensor (E experts back to back), the GPU wants one unit per expert
// (gate|up|down contiguous). The first load therefore reads the matrices in file order and scatters experts into the
// unit layout; while doing so it also writes the finished layer slabs to a cache file in unit layout (layer-major,
// page aligned). Every later load reads that file with large unbuffered reads straight into the pinned buffers
// (no scatter, no bounce): it runs at the speed of the cache drive instead of the (possibly USB) checkpoint drive.

const (
	ioAlign       = 4096
	expertCacheHd = 4096
)

// alignedBytes returns n bytes (a multiple of ioAlign) starting at an ioAlign-aligned address.
func alignedBytes(n int) []byte {
	b := make([]byte, n+ioAlign)
	off := int(uintptr(unsafe.Pointer(&b[0])) & (ioAlign - 1))
	if off != 0 {
		off = ioAlign - off
	}
	return b[off : off+n]
}

func isAligned(p []byte, off int64) bool {
	return len(p) > 0 && int(uintptr(unsafe.Pointer(&p[0]))&(ioAlign-1)) == 0 && off%ioAlign == 0 && len(p)%ioAlign == 0
}

// directFile reads byte ranges of a file; with direct set the OS cache is bypassed and unaligned requests go through
// an aligned bounce buffer.
type directFile struct {
	f      *os.File
	direct bool
	size   int64
}

func openDirectReader(path string) (*directFile, error) {
	f, direct, err := openDirectFile(path, false)
	if err != nil {
		return nil, err
	}
	st, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, err
	}
	return &directFile{f: f, direct: direct, size: st.Size()}, nil
}

func (d *directFile) Close() error { return d.f.Close() }

// readAt fills dst from file offset off. bounce is a worker-private scratch (grown on demand) used for unaligned
// requests on an unbuffered handle.
func (d *directFile) readAt(dst []byte, off int64, bounce *[]byte) error {
	if len(dst) == 0 {
		return nil
	}
	if !d.direct || isAligned(dst, off) {
		n, err := d.f.ReadAt(dst, off)
		if n == len(dst) {
			return nil
		}
		if err == nil || err == io.EOF {
			err = io.ErrUnexpectedEOF
		}
		return err
	}
	start := off &^ (ioAlign - 1)
	end := (off + int64(len(dst)) + ioAlign - 1) &^ (ioAlign - 1)
	need := int(end - start)
	if len(*bounce) < need {
		*bounce = alignedBytes(need)
	}
	buf := (*bounce)[:need]
	n, err := d.f.ReadAt(buf, start)
	if int64(n) < off-start+int64(len(dst)) {
		if err == nil || err == io.EOF {
			err = io.ErrUnexpectedEOF
		}
		return err
	}
	copy(dst, buf[off-start:])
	return nil
}

// ---- persistent repacked cache ------------------------------------------------------------------------------

type expertCacheFile struct {
	path     string
	layers   []int // routed layer ids, ascending; slot i holds layers[i]
	slotSize int64
	unit     int64
	experts  int
}

// expertCacheMinBytes is the smallest expert store the repacked cache is written for: it only pays off for big stores,
// and a tiny test model must not litter the user's cache directory. A variable so the tests can cache a tiny store.
var expertCacheMinBytes int64 = 1 << 30

// expertCacheDir is the folder of the repacked expert cache files: gpuer/expertcache in the user cache dir, "" when the
// machine has none. A variable so the tests can point it at a temporary folder.
var expertCacheDir = func() string {
	if d, err := os.UserCacheDir(); err == nil {
		return filepath.Join(d, "gpuer", "expertcache")
	}
	return ""
}

// expertCacheKey identifies the checkpoint + geometry a cache file belongs to.
func expertCacheKey(rd *gguf.Reader, s *expertStore, layers []int) (string, bool) {
	p := rd.Path()
	if p == "" {
		return "", false
	}
	st, err := os.Stat(p)
	if err != nil {
		return "", false
	}
	abs, _ := filepath.Abs(p)
	h := sha256.New()
	fmt.Fprintf(h, "%s|%d|%d|%d|%d|%d|%v", strings.ToLower(abs), st.Size(), st.ModTime().UnixNano(), s.unitBytes, s.experts, s.layers, layers)
	return hex.EncodeToString(h.Sum(nil))[:20], true
}

func newExpertCacheFile(rd *gguf.Reader, s *expertStore, layers []int) *expertCacheFile {
	if rd == nil {
		return nil
	}
	dir := expertCacheDir()
	key, ok := expertCacheKey(rd, s, layers)
	if dir == "" || !ok {
		return nil
	}
	return &expertCacheFile{
		path:     filepath.Join(dir, "experts-"+key+".bin"),
		layers:   layers,
		slotSize: int64(s.experts) * s.unitBytes,
		unit:     s.unitBytes,
		experts:  s.experts,
	}
}

var expertCacheMagic = [8]byte{'G', 'P', 'U', 'E', 'X', 'P', 'C', '1'}

func (c *expertCacheFile) header(complete bool) []byte {
	h := alignedBytes(expertCacheHd)
	copy(h, expertCacheMagic[:])
	binary.LittleEndian.PutUint64(h[8:], uint64(c.slotSize))
	binary.LittleEndian.PutUint64(h[16:], uint64(c.unit))
	binary.LittleEndian.PutUint32(h[24:], uint32(c.experts))
	binary.LittleEndian.PutUint32(h[28:], uint32(len(c.layers)))
	if complete {
		binary.LittleEndian.PutUint32(h[32:], 1)
	}
	return h
}

func (c *expertCacheFile) slotOff(i int) int64 { return expertCacheHd + int64(i)*c.slotSize }

func (c *expertCacheFile) slotOf(layer int) int { return sort.SearchInts(c.layers, layer) }

// valid reports whether the cache file exists, is complete and has exactly the expected geometry.
func (c *expertCacheFile) valid() bool {
	st, err := os.Stat(c.path)
	if err != nil || st.Size() != expertCacheHd+int64(len(c.layers))*c.slotSize {
		return false
	}
	f, err := os.Open(c.path)
	if err != nil {
		return false
	}
	defer f.Close()
	h := make([]byte, 64)
	if _, err := io.ReadFull(f, h); err != nil {
		return false
	}
	var got [8]byte
	copy(got[:], h[:8])
	return got == expertCacheMagic && binary.LittleEndian.Uint32(h[32:]) == 1 &&
		int64(binary.LittleEndian.Uint64(h[8:])) == c.slotSize && int64(binary.LittleEndian.Uint64(h[16:])) == c.unit &&
		int(binary.LittleEndian.Uint32(h[24:])) == c.experts && int(binary.LittleEndian.Uint32(h[28:])) == len(c.layers)
}

// expertCacheWriter appends finished layer slabs to a new cache file (best effort: any error removes the file).
type expertCacheWriter struct {
	c    *expertCacheFile
	f    *os.File
	mu   sync.Mutex
	wg   sync.WaitGroup
	err  error
	done int
}

func (c *expertCacheFile) createWriter(verbose bool) *expertCacheWriter {
	dir := filepath.Dir(c.path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil
	}
	need := expertCacheHd + int64(len(c.layers))*c.slotSize
	if free, ok := diskFreeBytes(dir); ok && free < need+(8<<30) {
		if verbose {
			fmt.Fprintf(os.Stderr, "[moe] expert cache: not writing %s (%.1f GB needed, %.1f GB free)\n", c.path, float64(need)/(1<<30), float64(free)/(1<<30))
		}
		return nil
	}
	f, _, err := openDirectFile(c.path, true)
	if err != nil {
		return nil
	}
	if _, err := f.WriteAt(c.header(false), 0); err != nil {
		f.Close()
		os.Remove(c.path)
		return nil
	}
	return &expertCacheWriter{c: c, f: f}
}

// writeLayer writes layer's slab; with async the caller must leave buf unchanged until finish returns.
func (w *expertCacheWriter) writeLayer(layer int, buf []byte, async bool) {
	if w == nil {
		return
	}
	off := w.c.slotOff(w.c.slotOf(layer))
	job := func() {
		const piece = 16 << 20
		for p := 0; p < len(buf); p += piece {
			end := min(p+piece, len(buf))
			if _, err := w.f.WriteAt(buf[p:end], off+int64(p)); err != nil {
				w.mu.Lock()
				if w.err == nil {
					w.err = err
				}
				w.mu.Unlock()
				return
			}
		}
		w.mu.Lock()
		w.done++
		w.mu.Unlock()
	}
	if !async {
		job()
		return
	}
	w.wg.Add(1)
	go func() { defer w.wg.Done(); job() }()
}

// finish marks the file complete when every layer was written, otherwise removes it.
func (w *expertCacheWriter) finish(verbose bool) {
	if w == nil {
		return
	}
	w.wg.Wait()
	ok := w.err == nil && w.done == len(w.c.layers)
	if ok {
		if _, err := w.f.WriteAt(w.c.header(true), 0); err != nil {
			ok = false
		} else if err := w.f.Sync(); err != nil {
			ok = false
		}
	}
	w.f.Close()
	if !ok {
		os.Remove(w.c.path)
		if verbose {
			fmt.Fprintf(os.Stderr, "[moe] expert cache: write failed (%v), removed\n", w.err)
		}
		return
	}
	if verbose {
		fmt.Fprintf(os.Stderr, "[moe] expert cache written: %s (%.1f GB)\n", w.c.path, float64(expertCacheHd+int64(len(w.c.layers))*w.c.slotSize)/(1<<30))
	}
}

// readLayer reads layer's slab from the cache file into dst with large reads.
func (c *expertCacheFile) readLayer(r *directFile, layer int, dst []byte) error {
	off := c.slotOff(c.slotOf(layer))
	const piece = 32 << 20
	var bounce []byte
	for p := 0; p < len(dst); p += piece {
		end := min(p+piece, len(dst))
		if err := r.readAt(dst[p:end], off+int64(p), &bounce); err != nil {
			return err
		}
	}
	return nil
}
