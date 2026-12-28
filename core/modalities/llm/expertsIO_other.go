//go:build !windows

package llm

import (
	"os"
	"syscall"
)

// openDirectFile opens path with ordinary buffered I/O (no unbuffered mode is wired up on this platform).
func openDirectFile(path string, write bool) (*os.File, bool, error) {
	var f *os.File
	var err error
	if write {
		f, err = os.OpenFile(path, os.O_RDWR|os.O_CREATE|os.O_TRUNC, 0o644)
	} else {
		f, err = os.Open(path)
	}
	return f, false, err
}

func diskFreeBytes(dir string) (int64, bool) {
	var st syscall.Statfs_t
	if err := syscall.Statfs(dir, &st); err != nil {
		return 0, false
	}
	return int64(st.Bavail) * int64(st.Bsize), true
}
