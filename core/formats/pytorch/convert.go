// Package pytorch converts the legacy zip-based pytorch_model.bin
// checkpoint format (torch.save's own pickle-based serialization) into
// safetensors, entirely in Go -- no Python/torch runtime dependency. Some
// real checkpoints (GLiNER, GLiREL, SaT segmentation, and others) only
// ever publish this format, never safetensors; convert once with
// ConvertBinToSafetensors and every other modelrunner loader (formats/
// safetensors, modalities/encoder, modalities/extract, modalities/segment,
// ...) just uses the safetensors file afterward like any other checkpoint.
// See pickle.go's own doc comment for the pickle opcode subset this
// relies on, and convert_test.go for validation against a real torch.save
// output (and, when a local Python+torch+safetensors environment is
// available, against the real reference conversion too).
package pytorch

import (
	"archive/zip"
	"fmt"
	"io"
	"math"
	"path"
	"slices"
	"strings"

	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
)

// ptDTypeInfo maps a torch storage dtype name (ptStorageRef.DType, e.g.
// "Float", "Half", "Long") to its safetensors dtype string and per-element
// byte size. Complex dtypes are deliberately unsupported -- getting a
// complex layout wrong would silently corrupt data rather than fail
// loudly, and no checkpoint this has been validated against uses them.
var ptDTypeInfo = map[string]struct {
	SafetensorsDType string
	ElemSize         int
}{
	"Float":    {"F32", 4},
	"Double":   {"F64", 8},
	"Half":     {"F16", 2},
	"BFloat16": {"BF16", 2},
	"Long":     {"I64", 8},
	"Int":      {"I32", 4},
	"Short":    {"I16", 2},
	"Char":     {"I8", 1},
	"Byte":     {"U8", 1},
	"Bool":     {"BOOL", 1},
}

// TODO: add comment
func ConvertBinToSafetensors(binPath, outPath string) error {
	zr, err := zip.OpenReader(binPath)
	if err != nil {
		return fmt.Errorf("pytorch convert: open %s: %w", binPath, err)
	}
	defer func() { _ = zr.Close() }()

	root, pklFile, err := findDataPkl(&zr.Reader)
	if err != nil {
		return fmt.Errorf("pytorch convert: %w", err)
	}
	pklBytes, err := readZipFile(pklFile)
	if err != nil {
		return fmt.Errorf("pytorch convert: read %s: %w", pklFile.Name, err)
	}

	tensors, err := parsePyTorchStateDict(pklBytes)
	if err != nil {
		return fmt.Errorf("pytorch convert: %w", err)
	}

	storageIndex := indexZipFiles(&zr.Reader, root+"data/")
	storageCache := map[string][]byte{}
	loadStorage := func(key string) ([]byte, error) {
		if b, ok := storageCache[key]; ok {
			return b, nil
		}
		f, ok := storageIndex[key]
		if !ok {
			return nil, fmt.Errorf("storage %q not found in archive", key)
		}
		b, err := readZipFile(f)
		if err != nil {
			return nil, err
		}
		storageCache[key] = b
		return b, nil
	}

	entries := make([]safetensors.Entry, 0, len(tensors))
	for name, t := range tensors {
		info, ok := ptDTypeInfo[t.Storage.DType]
		if !ok {
			return fmt.Errorf("pytorch convert: tensor %q has unsupported dtype %q", name, t.Storage.DType)
		}
		storage, err := loadStorage(t.Storage.Key)
		if err != nil {
			return fmt.Errorf("pytorch convert: tensor %q: %w", name, err)
		}
		data, err := extractTensorBytes(storage, info.ElemSize, t.StorageOffset, t.Shape, t.Stride)
		if err != nil {
			return fmt.Errorf("pytorch convert: tensor %q: %w", name, err)
		}
		entries = append(entries, safetensors.Entry{Name: name, DType: info.SafetensorsDType, Shape: t.Shape, Data: data})
	}

	if err := safetensors.WriteFile(outPath, entries); err != nil {
		return fmt.Errorf("pytorch convert: write %s: %w", outPath, err)
	}
	return nil
}

// TODO: add comment
func findDataPkl(zr *zip.Reader) (root string, f *zip.File, err error) {
	for _, file := range zr.File {
		if strings.HasSuffix(file.Name, "/data.pkl") {
			return strings.TrimSuffix(file.Name, "data.pkl"), file, nil
		}
	}
	return "", nil, fmt.Errorf("no data.pkl member found in archive")
}

// TODO: add comment
func indexZipFiles(zr *zip.Reader, prefix string) map[string]*zip.File {
	out := map[string]*zip.File{}
	for _, file := range zr.File {
		if strings.HasPrefix(file.Name, prefix) {
			out[path.Base(file.Name)] = file
		}
	}
	return out
}

// readZipFile reads an entry. PyTorch stores its entries uncompressed; a compressed one is refused, because a few bytes of it can fill the memory.
func readZipFile(f *zip.File) ([]byte, error) {
	if f.Method != zip.Store {
		return nil, fmt.Errorf("zip entry %q is compressed", f.Name)
	}
	size, ok := intconv.Try[int64](f.UncompressedSize64)
	if !ok || size == math.MaxInt64 {
		return nil, fmt.Errorf("zip entry %q is too large", f.Name)
	}
	rc, err := f.Open()
	if err != nil {
		return nil, err
	}
	defer func() { _ = rc.Close() }()
	return io.ReadAll(io.LimitReader(rc, size+1)) // one byte more, so that the end is reached and the checksum verified
}

// TODO: add comment
func extractTensorBytes(storage []byte, elemSize int, storageOffset int64, shape, stride []int64) ([]byte, error) {
	if len(shape) != len(stride) {
		return nil, fmt.Errorf("shape %v and stride %v differ in length", shape, stride)
	}
	if slices.Contains(shape, 0) {
		return []byte{}, nil
	}
	// A damaged file must neither reserve memory nor read outside its storage: the last element has to lie inside before anything is allocated.
	elems := int64(len(storage) / elemSize)
	if storageOffset < 0 || storageOffset >= elems {
		return nil, fmt.Errorf("element %d exceeds storage length %d", storageOffset, len(storage))
	}
	numel, last := int64(1), storageOffset
	for d, s := range shape {
		if s < 0 || stride[d] < 0 || numel > math.MaxInt64/int64(elemSize)/s {
			return nil, fmt.Errorf("shape %v with stride %v is not valid", shape, stride)
		}
		numel *= s
		if stride[d] > 0 && s-1 > elems/stride[d] {
			return nil, fmt.Errorf("shape %v with stride %v exceeds storage length %d", shape, stride, len(storage))
		}
		last += (s - 1) * stride[d]
		if last >= elems {
			return nil, fmt.Errorf("shape %v with stride %v at element %d exceeds storage length %d", shape, stride, storageOffset, len(storage))
		}
	}

	if isContiguous(shape, stride) {
		start := storageOffset * int64(elemSize)
		end := start + numel*int64(elemSize)
		out := make([]byte, end-start)
		copy(out, storage[start:end])
		return out, nil
	}

	out := make([]byte, numel*int64(elemSize))
	idx := make([]int64, len(shape))
	for outPos := int64(0); outPos < numel; outPos++ {
		srcElem := storageOffset
		for d := range shape {
			srcElem += idx[d] * stride[d]
		}
		srcStart := srcElem * int64(elemSize)
		srcEnd := srcStart + int64(elemSize)
		dstStart := outPos * int64(elemSize)
		copy(out[dstStart:dstStart+int64(elemSize)], storage[srcStart:srcEnd])

		for d := len(shape) - 1; d >= 0; d-- {
			idx[d]++
			if idx[d] < shape[d] {
				break
			}
			idx[d] = 0
		}
	}
	return out, nil
}

// TODO: add comment
func isContiguous(shape, stride []int64) bool {
	if len(shape) != len(stride) {
		return false
	}
	want := int64(1)
	for d := len(shape) - 1; d >= 0; d-- {
		if shape[d] == 1 {
			continue
		}
		if stride[d] != want {
			return false
		}
		want *= shape[d]
	}
	return true
}
