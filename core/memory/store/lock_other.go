//go:build !windows

package store

import (
	"errors"
	"syscall"
)

// processAlive reports whether a process with this pid exists (a stale LOCK file left by a crashed process names a dead pid).
func processAlive(pid int) bool {
	err := syscall.Kill(pid, 0)
	return err == nil || errors.Is(err, syscall.EPERM)
}
