//go:build !windows

package llm

import (
	"bufio"
	"os"
	"strconv"
	"strings"
)

// totalPhysicalBytes is the installed physical memory from /proc/meminfo (0 when unknown, e.g. on macOS).
func totalPhysicalBytes() uint64 {
	f, err := os.Open("/proc/meminfo")
	if err != nil {
		return 0
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		if rest, ok := strings.CutPrefix(sc.Text(), "MemTotal:"); ok {
			fields := strings.Fields(rest)
			if len(fields) > 0 {
				if kb, err := strconv.ParseUint(fields[0], 10, 64); err == nil {
					return kb << 10
				}
			}
		}
	}
	return 0
}
