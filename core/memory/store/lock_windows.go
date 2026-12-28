//go:build windows

package store

import (
	"syscall"

	"github.com/siherrmann/gpuer/core/intconv"
)

// processAlive reports whether a process with this pid exists (a stale LOCK file left by a crashed process names a dead pid).
func processAlive(pid int) bool {
	id, ok := intconv.Try[uint32](pid)
	if !ok {
		return false
	}
	h, err := syscall.OpenProcess(syscall.PROCESS_QUERY_INFORMATION, false, id)
	if err != nil {
		return false
	}
	defer func() { _ = syscall.CloseHandle(h) }()
	var code uint32
	if syscall.GetExitCodeProcess(h, &code) != nil {
		return false
	}
	return code == 259 // STILL_ACTIVE
}
