package safetensors

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"sort"
)

// Entry is one tensor ready to be written into a safetensors file: raw
// bytes already in the file's own little-endian, row-major-contiguous
// layout. DType is a safetensors dtype string (F32, F64, F16, BF16, I64,
// I32, I16, I8, U8, BOOL, ...), the same vocabulary SafetensorMeta.Dtype
// reads back.
type Entry struct {
	Name  string
	DType string
	Shape []int64
	Data  []byte
}

// TODO: add comment
func WriteFile(path string, entries []Entry) (err error) {
	sorted := make([]Entry, len(entries))
	copy(sorted, entries)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].Name < sorted[j].Name })

	type tensorHeader struct {
		DType       string   `json:"dtype"`
		Shape       []int64  `json:"shape"`
		DataOffsets [2]int64 `json:"data_offsets"`
	}
	header := make(map[string]tensorHeader, len(sorted))
	var offset int64
	for _, e := range sorted {
		header[e.Name] = tensorHeader{
			DType:       e.DType,
			Shape:       e.Shape,
			DataOffsets: [2]int64{offset, offset + int64(len(e.Data))},
		}
		offset += int64(len(e.Data))
	}

	headerJSON, err := json.Marshal(header)
	if err != nil {
		return fmt.Errorf("safetensors: marshal header: %w", err)
	}

	out, err := os.Create(path) // #nosec G304 -- a file of the checkpoint the caller names
	if err != nil {
		return err
	}
	defer func() {
		if cerr := out.Close(); err == nil {
			err = cerr
		}
	}()

	var lenBuf [8]byte
	binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(headerJSON)))
	if _, err = out.Write(lenBuf[:]); err != nil {
		return err
	}
	if _, err = out.Write(headerJSON); err != nil {
		return err
	}
	for _, e := range sorted {
		if _, err = out.Write(e.Data); err != nil {
			return err
		}
	}
	return nil
}
