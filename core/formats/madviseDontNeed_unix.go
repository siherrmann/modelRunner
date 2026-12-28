//go:build darwin || linux

package formats

import (
	"syscall"
	"unsafe"
)

// TODO: add comment
func AdviseDontNeed(b []byte) error {
	if len(b) == 0 {
		return nil
	}
	_, _, errno := syscall.Syscall(syscall.SYS_MADVISE,
		uintptr(unsafe.Pointer(&b[0])), uintptr(len(b)), uintptr(syscall.MADV_DONTNEED)) // #nosec G103 -- the system call takes the address of the mapping
	if errno != 0 {
		return errno
	}
	return nil
}
