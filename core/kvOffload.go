package core

import (
	"fmt"
	"strings"
)

// KVOffload is where the KV cache lives. The weights have their own setting (OffloadStorage).
type KVOffload int

const (
	KV_OFFLOAD_NONE KVOffload = iota // device memory: the fastest, bounded by the KV budget
	KV_OFFLOAD_RAM                   // host memory the GPU reads and writes in place: frees VRAM for weights, every token crosses the bus
	KV_OFFLOAD_DISK                  // a mapped scratch file: bounded by the disk; only devices that map host memory can use one
)

// String is the name ParseKVOffload reads.
func (k KVOffload) String() string {
	switch k {
	case KV_OFFLOAD_RAM:
		return "ram"
	case KV_OFFLOAD_DISK:
		return "disk"
	default:
		return "memory"
	}
}

// ParseKVOffload reads the setting of a command line or a config file; empty means device memory.
func ParseKVOffload(name string) (KVOffload, error) {
	switch strings.ToLower(strings.TrimSpace(name)) {
	case "", "memory":
		return KV_OFFLOAD_NONE, nil
	case "ram":
		return KV_OFFLOAD_RAM, nil
	case "disk":
		return KV_OFFLOAD_DISK, nil
	default:
		return KV_OFFLOAD_NONE, fmt.Errorf("unknown KV offload %q (memory, ram or disk)", name)
	}
}
