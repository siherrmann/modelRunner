package llm

import (
	"cmp"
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

	"github.com/siherrmann/modelrunner/core/intconv"
)

// expertsCache.go: the repacked cache file. A checkpoint stores the experts matrix by matrix, the GPU wants a unit per expert. The first load of a large
// model writes the units it has put together to a file, and later loads read that with large unbuffered reads straight to where the units live: at the
// speed of the cache drive instead of the (possibly USB) checkpoint drive, and without a conversion.

const (
	ioAlign       = 4096
	expertCacheHd = 4096
)

// alignedBytes returns n bytes (a multiple of ioAlign) starting at an ioAlign-aligned address.
func alignedBytes(n int) []byte {
	b := make([]byte, n+ioAlign)
	off := int(uintptr(unsafe.Pointer(&b[0])) & (ioAlign - 1)) // #nosec G103 -- only the address is read, to align the buffer
	if off != 0 {
		off = ioAlign - off
	}
	return b[off : off+n]
}

// grow makes *buf, which begins on a sector boundary, hold at least n bytes and returns n of them.
func grow(buf *[]byte, n int64) []byte {
	if int64(len(*buf)) < n {
		*buf = alignedBytes(int(n+ioAlign-1) &^ (ioAlign - 1))
	}
	return (*buf)[:n]
}

// isAligned reports whether a read of p at off keeps to sector boundaries.
func isAligned(p []byte, off int64) bool {
	return len(p) > 0 && int(uintptr(unsafe.Pointer(&p[0]))&(ioAlign-1)) == 0 && off%ioAlign == 0 && len(p)%ioAlign == 0 // #nosec G103 -- only the address is read, to check the alignment
}

// directFile reads byte ranges of a file; with direct set the page cache is bypassed and every read has to keep to sector boundaries.
type directFile struct {
	f      *os.File
	direct bool
}

// openDirectReader opens path for reads past the page cache, where the system can do that.
func openDirectReader(path string) (*directFile, error) {
	f, direct, err := openDirectFile(path, false)
	if err != nil {
		return nil, err
	}
	return &directFile{f: f, direct: direct}, nil
}

// Close closes the file.
func (d *directFile) Close() error { return d.f.Close() }

// readView returns the n bytes at file offset off as a slice into *bounce, which grows as needed. The view is valid until the next call with the
// same bounce.
func (d *directFile) readView(off, n int64, bounce *[]byte) ([]byte, error) {
	start := off &^ (ioAlign - 1)
	buf := grow(bounce, (off+n+ioAlign-1)&^(ioAlign-1)-start)
	if got, err := d.f.ReadAt(buf, start); int64(got) < off-start+n {
		if err == nil || err == io.EOF {
			err = io.ErrUnexpectedEOF
		}
		return nil, err
	}
	return buf[off-start:][:n], nil
}

// readAt fills dst from file offset off. What does not keep to sector boundaries goes through bounce when the page cache is bypassed.
func (d *directFile) readAt(dst []byte, off int64, bounce *[]byte) error {
	if d.direct && !isAligned(dst, off) {
		view, err := d.readView(off, int64(len(dst)), bounce)
		copy(dst, view)
		return err
	}
	if n, err := d.f.ReadAt(dst, off); n < len(dst) {
		if err == nil || err == io.EOF {
			err = io.ErrUnexpectedEOF
		}
		return err
	}
	return nil
}

// expertCacheFile is a file with the filled units of a store.
type expertCacheFile struct {
	path     string
	replaces string  // pattern of the files in the same directory that a new one takes the place of, may be empty
	layers   []int   // routed layer ids, ascending; slab i holds layers[i]
	offsets  []int64 // file offset of every slab, then the file size
	slotSize int64   // the largest slab
	unit     int64   // the largest unit
	experts  int
}

// checkpointKey identifies a checkpoint by path, size and time, that of a directory by those of the safetensors files in it. ok is false if there is
// nothing at path.
func checkpointKey(path string) (key string, ok bool) {
	st, err := os.Stat(path)
	if err != nil {
		return "", false
	}
	abs, err := filepath.Abs(path)
	if err != nil {
		return "", false
	}
	if !st.IsDir() {
		return fmt.Sprintf("%s|%d|%d", strings.ToLower(abs), st.Size(), st.ModTime().UnixNano()), true
	}
	key = strings.ToLower(abs)
	files, _ := filepath.Glob(filepath.Join(path, "*.safetensors")) // the pattern is valid
	for _, f := range files {
		if part, ok := checkpointKey(f); ok {
			key += "|" + part
		}
	}
	return key, true
}

// expertCacheName names the cache file of a checkpoint (checkpointKey) in the geometry of s, and the pattern of the files it replaces. A store that
// keeps the checkpoint's formats has one name. One with converted layers has a name per choice of formats, which follows the free memory: only the
// latest choice is kept, because each is as large as the experts.
func expertCacheName(checkpoint string, s *expertStore, layers []int) (name, replaces string) {
	converted := ""
	for _, l := range layers {
		if g := s.geometry[l]; g.gateUpType != s.stored[l].typeOf(0) || g.downType != s.stored[l].typeOf(2) {
			converted += fmt.Sprintf("|%d:%d,%d", l, g.gateUpType, g.downType)
		}
	}
	key := func(text string) string {
		sum := sha256.Sum256([]byte(text))
		return hex.EncodeToString(sum[:])[:20]
	}
	name = key(fmt.Sprintf("%s|%d|%d|%d|%v%s", checkpoint, s.unitBytes, s.experts, s.layers, layers, converted))
	if converted == "" {
		return "experts-" + name + ".bin", ""
	}
	prefix := "experts-converted-" + key(checkpoint) + "-"
	return prefix + name + ".bin", prefix + "*.bin"
}

// newExpertCacheFile finds the cache file of s in dir (empty = the user's cache directory). It is nil if there is no place for one or the checkpoint
// is not in a file.
func newExpertCacheFile(dir, checkpoint string, s *expertStore, layers []int) *expertCacheFile {
	if dir == "" {
		user, err := os.UserCacheDir()
		if err != nil {
			return nil
		}
		dir = filepath.Join(user, "gpuer", "expertcache")
	}
	key, ok := checkpointKey(checkpoint)
	if !ok {
		return nil
	}
	name, replaces := expertCacheName(key, s, layers)
	c := s.cacheFile(filepath.Join(dir, name), layers)
	c.replaces = replaces
	return c
}

// cacheFile describes the cache file at path that holds the given layers of s.
func (s *expertStore) cacheFile(path string, layers []int) *expertCacheFile {
	c := &expertCacheFile{path: path, layers: layers, offsets: []int64{expertCacheHd}, slotSize: int64(s.experts) * s.unitBytes, unit: s.unitBytes, experts: s.experts}
	for i, l := range layers {
		c.offsets = append(c.offsets, c.offsets[i]+s.layerBytes(l))
	}
	return c
}

// expertCacheMagic marks the files.
var expertCacheMagic = [8]byte{'G', 'P', 'U', 'E', 'X', 'P', 'C', '1'}

// header is the first sector of the file.
func (c *expertCacheFile) header(complete bool) []byte {
	h := alignedBytes(expertCacheHd)
	copy(h, expertCacheMagic[:])
	binary.LittleEndian.PutUint64(h[8:], uint64(c.slotSize))
	binary.LittleEndian.PutUint64(h[16:], uint64(c.unit))
	binary.LittleEndian.PutUint32(h[24:], intconv.To[uint32](c.experts))
	binary.LittleEndian.PutUint32(h[28:], intconv.To[uint32](len(c.layers)))
	if complete {
		binary.LittleEndian.PutUint32(h[32:], 1)
	}
	return h
}

// size is the size of the complete file.
func (c *expertCacheFile) size() int64 { return c.offsets[len(c.layers)] }

// slotOf is the number of a layer in the file.
func (c *expertCacheFile) slotOf(layer int) int { return sort.SearchInts(c.layers, layer) }

// valid reports whether the cache file exists, is complete and has exactly the expected geometry.
func (c *expertCacheFile) valid() bool {
	st, err := os.Stat(c.path)
	if err != nil || st.Size() != c.size() {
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

// createWriter starts a new file in the place of those it replaces. It is nil if there is no room for one or it cannot be created: the model runs without.
func (c *expertCacheFile) createWriter(verbose bool) *expertCacheWriter {
	dir := filepath.Dir(c.path)
	if err := os.MkdirAll(dir, 0o750); err != nil {
		return nil
	}
	if c.replaces != "" {
		old, _ := filepath.Glob(filepath.Join(dir, c.replaces))
		for _, path := range old {
			_ = os.Remove(path) // in use by another process: it stays
		}
	}
	need := c.size()
	if free, ok := diskFreeBytes(dir); ok && free < need+(8<<30) {
		if verbose {
			fmt.Fprintf(os.Stderr, "[moe] expert cache: not writing %s (%.1f GB needed, %.1f GB free)\n", c.path, float64(need)/(1<<30), float64(free)/(1<<30))
		}
		return nil
	}
	open := openDirectFile
	if c.unit%ioAlign != 0 { // experts that do not end on a sector (tiny models) cannot be written past the page cache
		open = func(path string, _ bool) (*os.File, bool, error) {
			f, err := os.Create(path) // #nosec G304 -- the cache file next to the model
			return f, false, err
		}
	}
	f, _, err := open(c.path, true)
	if err != nil {
		return nil
	}
	if _, err := f.WriteAt(c.header(false), 0); err != nil {
		_ = f.Close()
		_ = os.Remove(c.path)
		return nil
	}
	return &expertCacheWriter{c: c, f: f}
}

// writeLayer writes a layer's slab. The part for VRAM is written when it returns, the other one has to stay unchanged until finish returns.
func (w *expertCacheWriter) writeLayer(layer int, slab expertSlab) {
	if w == nil {
		return
	}
	off := w.c.offsets[w.c.slotOf(layer)]
	err := w.write(slab.hot, off)
	w.wg.Add(1)
	go func() {
		defer w.wg.Done()
		err := cmp.Or(err, w.write(slab.host, off+int64(len(slab.hot))))
		w.mu.Lock()
		defer w.mu.Unlock()
		w.err = cmp.Or(w.err, err)
		w.done++
	}()
}

// write writes buf at a file offset in pieces.
func (w *expertCacheWriter) write(buf []byte, off int64) error {
	const piece = 16 << 20
	for p := 0; p < len(buf); p += piece {
		if _, err := w.f.WriteAt(buf[p:min(p+piece, len(buf))], off+int64(p)); err != nil {
			return err
		}
	}
	return nil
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
	if err := w.f.Close(); err != nil {
		ok = false
	}
	if !ok {
		_ = os.Remove(w.c.path)
		if verbose {
			fmt.Fprintf(os.Stderr, "[moe] expert cache: write failed (%v), removed\n", w.err)
		}
		return
	}
	if verbose {
		fmt.Fprintf(os.Stderr, "[moe] expert cache written: %s (%.1f GB)\n", w.c.path, float64(w.c.size())/(1<<30))
	}
}

// abort removes the unfinished file.
func (w *expertCacheWriter) abort() {
	if w == nil {
		return
	}
	w.wg.Wait()
	_ = w.f.Close()
	_ = os.Remove(w.c.path)
}

// readLayer reads layer's slab from the cache file into dst with large reads.
func (c *expertCacheFile) readLayer(r *directFile, layer int, dst expertSlab) error {
	off := c.offsets[c.slotOf(layer)]
	const piece = 32 << 20
	var bounce []byte
	for _, part := range [][]byte{dst.hot, dst.host} {
		for p := 0; p < len(part); p += piece {
			if err := r.readAt(part[p:min(p+piece, len(part))], off+int64(p), &bounce); err != nil {
				return err
			}
		}
		off += int64(len(part))
	}
	return nil
}
