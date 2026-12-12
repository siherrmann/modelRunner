package llm

import (
	"syscall"
	"unsafe"
)

type procMemCountersEx struct {
	cb                         uint32
	pageFaultCount             uint32
	peakWorkingSetSize         uintptr
	workingSetSize             uintptr
	quotaPeakPagedPoolUsage    uintptr
	quotaPagedPoolUsage        uintptr
	quotaPeakNonPagedPoolUsage uintptr
	quotaNonPagedPoolUsage     uintptr
	pagefileUsage              uintptr
	peakPagefileUsage          uintptr
	privateUsage               uintptr
}

var (
	procGetCurrentProcessT = syscall.NewLazyDLL("kernel32.dll").NewProc("GetCurrentProcess")
	procGetProcMemInfoT    = syscall.NewLazyDLL("psapi.dll").NewProc("GetProcessMemoryInfo")
)

// processPrivateBytes is the process's private (committed) bytes; pinned driver allocations count.
func processPrivateBytes() uint64 {
	h, _, _ := procGetCurrentProcessT.Call()
	var c procMemCountersEx
	c.cb = uint32(unsafe.Sizeof(c))
	procGetProcMemInfoT.Call(h, uintptr(unsafe.Pointer(&c)), uintptr(c.cb))
	return uint64(c.privateUsage)
}
