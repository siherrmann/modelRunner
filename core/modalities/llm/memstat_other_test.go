//go:build !windows

package llm

func processPrivateBytes() uint64 { return 0 }
