//go:build windows

package llm

import (
	"os"
	"syscall"
	"unsafe"
)

const fileFlagNoBuffering = 0x20000000

// openDirectFile opens path with FILE_FLAG_NO_BUFFERING (the OS page cache is bypassed: nothing read is retained as
// standby memory, and nothing written lingers as dirty cache). Offsets, lengths and buffer addresses of every
// read/write must then be multiples of the sector size (4096 is used everywhere). write creates/truncates the file.
func openDirectFile(path string, write bool) (*os.File, bool, error) {
	p, err := syscall.UTF16PtrFromString(path)
	if err != nil {
		return nil, false, err
	}
	var h syscall.Handle
	if write {
		h, err = syscall.CreateFile(p, syscall.GENERIC_READ|syscall.GENERIC_WRITE, syscall.FILE_SHARE_READ, nil,
			syscall.CREATE_ALWAYS, syscall.FILE_ATTRIBUTE_NORMAL|fileFlagNoBuffering, 0)
	} else {
		h, err = syscall.CreateFile(p, syscall.GENERIC_READ,
			syscall.FILE_SHARE_READ|syscall.FILE_SHARE_WRITE|syscall.FILE_SHARE_DELETE, nil,
			syscall.OPEN_EXISTING, syscall.FILE_ATTRIBUTE_NORMAL|fileFlagNoBuffering, 0)
	}
	if err != nil {
		return nil, false, err
	}
	return os.NewFile(uintptr(h), path), true, nil
}

var procGetDiskFreeSpaceExW = syscall.NewLazyDLL("kernel32.dll").NewProc("GetDiskFreeSpaceExW")

// diskFreeBytes is the space available to this user on the volume holding dir.
func diskFreeBytes(dir string) (int64, bool) {
	p, err := syscall.UTF16PtrFromString(dir)
	if err != nil {
		return 0, false
	}
	var avail, total, free uint64
	r, _, _ := procGetDiskFreeSpaceExW.Call(uintptr(unsafe.Pointer(p)), uintptr(unsafe.Pointer(&avail)), uintptr(unsafe.Pointer(&total)), uintptr(unsafe.Pointer(&free))) // #nosec G103 -- the system call takes the address of the value
	if r == 0 {
		return 0, false
	}
	return int64(avail), true
}
