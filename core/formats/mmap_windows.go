//go:build windows

package formats

import (
	"fmt"
	"os"
	"sync"
	"syscall"
	"unsafe"

	"github.com/siherrmann/modelrunner/core/intconv"
)

// Real Win32 file mapping, mirroring the CreateFileMappingW/MapViewOfFile
// pair already used by gpuer/core/engine/kvcache's Windows cold-store mapping
// (see mapfile_windows.go there). This used to be a "read the whole file
// into a heap slice" fallback (see the 2026-09-30 safetensors RAM-growth
// investigation): that fallback made a raw checkpoint's bytes count as live
// Go heap for the mapping's entire lifetime, which for a multi-GB raw
// (non-pre-quantized) safetensors checkpoint inflates the GC's live-heap
// baseline so much that the pacer lets many layers' worth of per-layer
// requantization scratch pile up before a GC cycle ever fires -- observed
// climbing past 25GB and still rising for a ~16GB BF16 checkpoint needing
// Q4_K requantization. A real OS-backed mapping keeps the raw file's bytes
// off the Go heap entirely (paged in/out by the OS, not GC-tracked), which
// is what the Unix build (mmap_unix.go) already does and what callers such
// as modelrunner/formats/safetensors/parser.go assume when they say a
// tensor's .Data is "a slice view into the mmap, not a copy".
var (
	winMmapK32                = syscall.NewLazyDLL("kernel32.dll")
	winMmapCreateFileMappingW = winMmapK32.NewProc("CreateFileMappingW")
	winMmapMapViewOfFile      = winMmapK32.NewProc("MapViewOfFile")
	winMmapUnmapViewOfFile    = winMmapK32.NewProc("UnmapViewOfFile")

	winMmapMu      sync.Mutex
	winMmapHandles = map[*byte]syscall.Handle{} // view base pointer -> its file-mapping handle
)

// MmapFile memory-maps file's first size bytes, read-only.
func MmapFile(file *os.File, size int64) ([]byte, error) {
	return MmapFileWithDirectDisk(file, size, false)
}

// MmapFileWithDirectDisk memory-maps file's first size bytes, read-only, via
// a real Win32 file mapping. directDisk is accepted for signature parity
// with the Unix implementation (which issues a madvise hint the kernel can
// act on); Windows has no equivalent hint worth issuing here, so it is a
// no-op on this build.
func MmapFileWithDirectDisk(file *os.File, size int64, directDisk bool) ([]byte, error) {
	if size == 0 {
		return nil, nil
	}
	const pageReadonly = 0x02
	const fileMapRead = 0x04

	// dwMaximumSizeHigh/Low = 0 tells CreateFileMapping to use the file's
	// current size, same as gpuer/core/engine/kvcache/mapfile_windows.go's
	// newFileMapping.
	hMap, _, err := winMmapCreateFileMappingW.Call(file.Fd(), 0, pageReadonly, 0, 0, 0)
	if hMap == 0 {
		return nil, fmt.Errorf("CreateFileMappingW: %w", err)
	}
	h := syscall.Handle(hMap)

	addr, _, err := winMmapMapViewOfFile.Call(uintptr(h), fileMapRead, 0, 0, intconv.To[uintptr](size))
	if addr == 0 {
		_ = syscall.CloseHandle(h)
		return nil, fmt.Errorf("MapViewOfFile: %w", err)
	}
	// addr is an OS-owned address (MapViewOfFile), not Go heap memory; reinterpret
	// the uintptr variable in place to avoid vet's unsafeptr uintptr->Pointer check.
	ptr := *(**byte)(unsafe.Pointer(&addr)) // #nosec G103 -- addr is the address of the mapping

	winMmapMu.Lock()
	winMmapHandles[ptr] = h
	winMmapMu.Unlock()

	return unsafe.Slice(ptr, int(size)), nil // #nosec G103 -- the mapping has size bytes
}

// MunmapFile releases a mapping returned by MmapFile/MmapFileWithDirectDisk.
func MunmapFile(b []byte) error {
	if len(b) == 0 {
		return nil
	}
	ptr := &b[0]

	ok, _, err := winMmapUnmapViewOfFile.Call(uintptr(unsafe.Pointer(ptr))) // #nosec G103 -- the system call takes the address of the mapping

	winMmapMu.Lock()
	h, found := winMmapHandles[ptr]
	delete(winMmapHandles, ptr)
	winMmapMu.Unlock()
	if found {
		_ = syscall.CloseHandle(h)
	}

	if ok == 0 {
		return fmt.Errorf("UnmapViewOfFile: %w", err)
	}
	return nil
}
