//go:build windows

package formats

import (
	"syscall"
	"unsafe"
)

var winVirtualUnlock = syscall.NewLazyDLL("kernel32.dll").NewProc("VirtualUnlock")

// AdviseDontNeed drops the resident pages of a memory-mapped file view from the process working set. Windows has no
// madvise(DONTNEED); calling VirtualUnlock on pages that were never locked removes them from the working set (the
// documented side effect), after which they live on only as standby page-cache and are the first thing the OS
// reclaims. The mapping stays valid: touching a page again simply faults it back in. The call fails with
// ERROR_NOT_LOCKED when the range was not locked, which is the normal case and not an error here.
func AdviseDontNeed(b []byte) error {
	if len(b) == 0 {
		return nil
	}
	const chunk = 1 << 30
	for off := 0; off < len(b); off += chunk {
		n := min(chunk, len(b)-off)
		// the view base is OS memory (MapViewOfFile), not Go heap, so the uintptr arithmetic is safe
		_, _, _ = winVirtualUnlock.Call(uintptr(unsafe.Pointer(&b[off])), uintptr(n)) // #nosec G103 -- the system call takes the address of the mapping
	}
	return nil
}
