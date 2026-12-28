//go:build !windows

package formats

import (
	"os"
	"syscall"
	"unsafe"
)

// TODO: add comment
func MmapFile(file *os.File, size int64) ([]byte, error) {
	return MmapFileWithDirectDisk(file, size, false)
}

// TODO: add comment
func MmapFileWithDirectDisk(file *os.File, size int64, directDisk bool) ([]byte, error) {
	if size == 0 {
		return nil, nil
	}
	data, err := syscall.Mmap(int(file.Fd()), 0, int(size), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		return nil, err
	}
	if directDisk && len(data) > 0 {
		_, _, _ = syscall.Syscall(syscall.SYS_MADVISE, uintptr(unsafe.Pointer(&data[0])), uintptr(len(data)), 3) // #nosec G103 -- the system call takes the address of the mapping
	}
	return data, nil
}

// TODO: add comment
func MunmapFile(b []byte) error {
	if len(b) == 0 {
		return nil
	}
	return syscall.Munmap(b)
}
