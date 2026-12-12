//go:build !windows

package completion

// residentMB is 0: only Windows reports the working set of the process here.
func residentMB() float64 { return 0 }
