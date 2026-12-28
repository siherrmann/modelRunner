package llm

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
)

// packedCache names the on-disk packed-weights file for one model load
// (RunnerOptions.PackedCacheDir). The key covers everything the packed bytes
// depend on: the checkpoint (path, size, modification time), the weight format
// it is packed to, the residency floor (which layers are in the file) and the
// running executable (size and modification time), because the packing code and
// the kernels' expected layout live in it -- a rebuilt binary never trusts a
// file an older build packed.
func packedCache(dir, modelPath, quantization string, numResident int) (path, key string) {
	if dir == "" {
		return "", ""
	}
	if err := os.MkdirAll(dir, 0o750); err != nil {
		return "", ""
	}
	st, err := os.Stat(modelPath)
	if err != nil {
		return "", ""
	}
	abs, err := filepath.Abs(modelPath)
	if err != nil {
		abs = modelPath
	}
	exe := "unknown"
	if p, err := os.Executable(); err == nil {
		if es, err := os.Stat(p); err == nil {
			exe = fmt.Sprintf("%s|%d|%d", filepath.Base(p), es.Size(), es.ModTime().UnixNano())
		}
	}
	key = fmt.Sprintf("v1|%s|%d|%d|%s|%d|%s", abs, st.Size(), st.ModTime().UnixNano(), quantization, numResident, exe)
	// The file name omits the executable so a rebuilt binary overwrites the same
	// file instead of leaving one orphan per build; the key still invalidates it.
	sum := sha256.Sum256([]byte(fmt.Sprintf("%s|%d|%d|%s|%d", abs, st.Size(), st.ModTime().UnixNano(), quantization, numResident)))
	return filepath.Join(dir, "gpuer-packed-"+hex.EncodeToString(sum[:8])+".bin"), key
}
