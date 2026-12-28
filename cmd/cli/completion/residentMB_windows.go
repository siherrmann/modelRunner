//go:build windows

package completion

import (
	"syscall"
	"unsafe"
)

// The Windows calls residentMB reads the working set with.
var (
	psapi                    = syscall.NewLazyDLL("psapi.dll")
	kernel32                 = syscall.NewLazyDLL("kernel32.dll")
	procGetProcessMemoryInfo = psapi.NewProc("GetProcessMemoryInfo")
	procGetCurrentProcess    = kernel32.NewProc("GetCurrentProcess")
)

// processMemoryCounters is PROCESS_MEMORY_COUNTERS of psapi.h.
type processMemoryCounters struct {
	cb                         uint32
	PageFaultCount             uint32
	PeakWorkingSetSize         uintptr
	WorkingSetSize             uintptr
	QuotaPeakPagedPoolUsage    uintptr
	QuotaPagedPoolUsage        uintptr
	QuotaPeakNonPagedPoolUsage uintptr
	QuotaNonPagedPoolUsage     uintptr
	PagefileUsage              uintptr
	PeakPagefileUsage          uintptr
}

// residentMB is the working set of this process in MB.
func residentMB() float64 {
	h, _, _ := procGetCurrentProcess.Call()
	var c processMemoryCounters
	c.cb = uint32(unsafe.Sizeof(c))
	if ok, _, _ := procGetProcessMemoryInfo.Call(h, uintptr(unsafe.Pointer(&c)), uintptr(c.cb)); ok == 0 { // #nosec G103 -- the system call takes the address of the value
		return 0
	}
	return float64(c.WorkingSetSize) / (1 << 20)
}
