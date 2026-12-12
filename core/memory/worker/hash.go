package worker

import (
	"crypto/sha256"
	"encoding/hex"
)

// Hash16 is a short stable hash of strings (the first 16 hex digits of the SHA-256 of the 0-separated parts).
func Hash16(parts ...string) string {
	h := sha256.New()
	for _, p := range parts {
		h.Write([]byte(p))
		h.Write([]byte{0})
	}
	return hex.EncodeToString(h.Sum(nil))[:16]
}
