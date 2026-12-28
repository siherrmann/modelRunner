package gguf

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// MetadataValue represents a parsed GGUF metadata key-value pair.
type MetadataValue struct {
	Type  uint32 // Type ID from GGUF spec (0-12)
	Value any    // Parsed value
}

// TensorInfo represents a parsed tensor's metadata and data pointer.
type TensorInfo struct {
	Name        string
	Dims        []uint64
	Type        uint32 // ggml_type enum
	Offset      uint64 // relative to start of tensor data block
	Data        []byte // zero-copy slice of mapped memory
	SizeInBytes uint64 // computed size
}

// Reader parses and maintains the model metadata and weights.
type Reader struct {
	file          *os.File
	data          []byte
	version       uint32
	tensorCount   uint64
	metadataCount uint64
	metadata      map[string]MetadataValue
	tensors       map[string]TensorInfo
	tensorList    []TensorInfo
	dataOffset    uint64 // start of the tensor data block

	parts  []*Reader          // the further files of a split model
	partOf map[string]*Reader // the file of every tensor that is in one of them
}

// binaryReader assists in safe binary parsing with bounds checks.
type binaryReader struct {
	data   []byte
	offset int
	order  binary.ByteOrder
}

func (r *binaryReader) ReadByte() (byte, error) {
	if r.offset >= len(r.data) {
		return 0, io.ErrUnexpectedEOF
	}
	b := r.data[r.offset]
	r.offset++
	return b, nil
}

func (r *binaryReader) ReadBytes(n int) ([]byte, error) {
	if n < 0 || n > len(r.data)-r.offset {
		return nil, io.ErrUnexpectedEOF
	}
	res := r.data[r.offset : r.offset+n]
	r.offset += n
	return res, nil
}

func (r *binaryReader) ReadUint16() (uint16, error) {
	if r.offset+2 > len(r.data) {
		return 0, io.ErrUnexpectedEOF
	}
	val := r.order.Uint16(r.data[r.offset : r.offset+2])
	r.offset += 2
	return val, nil
}

func (r *binaryReader) ReadUint32() (uint32, error) {
	if r.offset+4 > len(r.data) {
		return 0, io.ErrUnexpectedEOF
	}
	val := r.order.Uint32(r.data[r.offset : r.offset+4])
	r.offset += 4
	return val, nil
}

func (r *binaryReader) ReadUint64() (uint64, error) {
	if r.offset+8 > len(r.data) {
		return 0, io.ErrUnexpectedEOF
	}
	val := r.order.Uint64(r.data[r.offset : r.offset+8])
	r.offset += 8
	return val, nil
}

func (r *binaryReader) ReadFloat32() (float32, error) {
	bits, err := r.ReadUint32()
	if err != nil {
		return 0, err
	}
	return math.Float32frombits(bits), nil
}

func (r *binaryReader) ReadFloat64() (float64, error) {
	bits, err := r.ReadUint64()
	if err != nil {
		return 0, err
	}
	return math.Float64frombits(bits), nil
}

func (r *binaryReader) ReadString(br *binaryReader) (string, error) {
	length, err := br.ReadUint64()
	if err != nil {
		return "", err
	}
	if length > 1024*1024 {
		return "", fmt.Errorf("string length too large: %d", length)
	}
	bytes, err := br.ReadBytes(int(length))
	if err != nil {
		return "", err
	}
	return string(bytes), nil
}

// TODO: add comment
func ParseFile(filePath string) (*Reader, error) {
	return ParseFileWithDirectDisk(filePath, false)
}

// ParseFileWithDirectDisk opens a GGUF file; for the first file of a split model it opens the others too and shows the tensors of all of them.
func ParseFileWithDirectDisk(filePath string, directDisk bool) (*Reader, error) {
	r, err := openFile(filePath, directDisk)
	if err != nil {
		return nil, err
	}
	if err := r.openParts(directDisk); err != nil {
		_ = r.Close()
		return nil, err
	}
	return r, nil
}

// openFile maps and parses a single file.
func openFile(filePath string, directDisk bool) (*Reader, error) {
	file, err := os.Open(filePath) // #nosec G304 -- a file of the checkpoint the caller names
	if err != nil {
		return nil, fmt.Errorf("failed to open file: %w", err)
	}

	info, err := file.Stat()
	if err != nil {
		_ = file.Close()
		return nil, fmt.Errorf("failed to stat file: %w", err)
	}

	size := info.Size()
	data, err := formats.MmapFileWithDirectDisk(file, size, directDisk)
	if err != nil {
		_ = file.Close()
		return nil, fmt.Errorf("failed to mmap file: %w", err)
	}

	r := &Reader{
		file:     file,
		data:     data,
		metadata: make(map[string]MetadataValue),
		tensors:  make(map[string]TensorInfo),
	}

	if err := r.parseHeaders(); err != nil {
		_ = r.Close()
		return nil, err
	}

	return r, nil
}

// TODO: add comment
func ParseBytes(data []byte) (*Reader, error) {
	r := &Reader{
		data:     data,
		metadata: make(map[string]MetadataValue),
		tensors:  make(map[string]TensorInfo),
	}

	if err := r.parseHeaders(); err != nil {
		return nil, err
	}

	return r, nil
}

// ReleasePageCache drops the resident pages of the mapped file. Data given to ParseBytes is Go memory, not a mapping: there is nothing to release, and
// madvise(MADV_DONTNEED) on it fails or zeroes it.
func (r *Reader) ReleasePageCache() error {
	if r == nil || r.file == nil || len(r.data) == 0 {
		return nil
	}
	for _, p := range r.parts {
		if err := p.ReleasePageCache(); err != nil {
			return err
		}
	}
	return formats.AdviseDontNeed(r.data)
}

// TODO: add comment
func (r *Reader) Close() error {
	var errs []error
	for _, p := range r.parts {
		if err := p.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	r.parts = nil
	if r.data != nil && r.file != nil {
		if err := formats.MunmapFile(r.data); err != nil {
			errs = append(errs, fmt.Errorf("failed to munmap: %w", err))
		}
		r.data = nil
	}
	if r.file != nil {
		if err := r.file.Close(); err != nil {
			errs = append(errs, fmt.Errorf("failed to close file: %w", err))
		}
		r.file = nil
	}
	if len(errs) > 0 {
		return fmt.Errorf("errors closing reader: %v", errs)
	}
	return nil
}

// maxTensorDims bounds the dimension count read from an untrusted header.
const maxTensorDims = 8

func (r *Reader) parseHeaders() error {
	if len(r.data) < 24 {
		return fmt.Errorf("file too short: %d bytes, need at least 24 for GGUF header", len(r.data))
	}

	var order binary.ByteOrder = binary.LittleEndian
	magic := binary.LittleEndian.Uint32(r.data[0:4])
	if magic == 0x46554747 {
		order = binary.LittleEndian
	} else if binary.BigEndian.Uint32(r.data[0:4]) == 0x46554747 {
		order = binary.BigEndian
	} else {
		return fmt.Errorf("invalid magic value: %x (expected 'GGUF' 0x46554747)", magic)
	}

	br := &binaryReader{
		data:   r.data,
		offset: 4,
		order:  order,
	}

	version, err := br.ReadUint32()
	if err != nil {
		return fmt.Errorf("failed to read version: %w", err)
	}
	if version != 2 && version != 3 {
		return fmt.Errorf("unsupported GGUF version: %d (only v2/v3 are supported)", version)
	}
	r.version = version

	tensorCount, err := br.ReadUint64()
	if err != nil {
		return fmt.Errorf("failed to read tensor count: %w", err)
	}
	r.tensorCount = tensorCount

	metadataCount, err := br.ReadUint64()
	if err != nil {
		return fmt.Errorf("failed to read metadata count: %w", err)
	}
	r.metadataCount = metadataCount

	for i := uint64(0); i < r.metadataCount; i++ {
		key, err := br.ReadString(br)
		if err != nil {
			return fmt.Errorf("failed to read metadata key at index %d: %w", i, err)
		}
		valType, err := br.ReadUint32()
		if err != nil {
			return fmt.Errorf("failed to read metadata value type for key %q: %w", key, err)
		}
		val, err := parseMetadataValue(br, valType)
		if err != nil {
			return fmt.Errorf("failed to parse metadata value for key %q: %w", key, err)
		}
		r.metadata[key] = MetadataValue{
			Type:  valType,
			Value: val,
		}
	}

	// Cap the preallocation: every entry needs at least 24 bytes (8 name length,
	// 4 nDims, 4 type, 8 offset), and a hard cap bounds it for huge files. A
	// corrupt count must fail while reading, not exhaust memory; append grows
	// beyond the cap for genuinely large models.
	const maxPrealloc = 1 << 16
	capHint := r.tensorCount
	if remaining := intconv.To[uint64](len(br.data)-br.offset) / 24; capHint > remaining {
		capHint = remaining
	}
	if capHint > maxPrealloc {
		capHint = maxPrealloc
	}
	r.tensorList = make([]TensorInfo, 0, capHint)
	for i := uint64(0); i < r.tensorCount; i++ {
		name, err := br.ReadString(br)
		if err != nil {
			return fmt.Errorf("failed to read tensor name at index %d: %w", i, err)
		}
		nDims, err := br.ReadUint32()
		if err != nil {
			return fmt.Errorf("failed to read tensor dims count for %q: %w", name, err)
		}
		// GGML_MAX_DIMS is 4; reject absurd counts before allocating from an untrusted uint32.
		if nDims > maxTensorDims {
			return fmt.Errorf("tensor %q has too many dimensions: %d", name, nDims)
		}
		dims := make([]uint64, nDims)
		for j := uint32(0); j < nDims; j++ {
			dim, err := br.ReadUint64()
			if err != nil {
				return fmt.Errorf("failed to read dimension %d for tensor %q: %w", j, name, err)
			}
			dims[j] = dim
		}
		numElements, err := formats.CheckShape(dims)
		if err != nil {
			return fmt.Errorf("tensor %q: %w", name, err)
		}
		// Some writers fill every shape up to four dimensions with ones, others leave them out.
		for len(dims) > 1 && nDims == 4 && dims[len(dims)-1] == 1 {
			dims = dims[:len(dims)-1]
		}
		tType, err := br.ReadUint32()
		if err != nil {
			return fmt.Errorf("failed to read tensor type for %q: %w", name, err)
		}
		offset, err := br.ReadUint64()
		if err != nil {
			return fmt.Errorf("failed to read tensor offset for %q: %w", name, err)
		}

		sizeBytes, err := tensorSizeInBytes(numElements, tType)
		if err != nil {
			return fmt.Errorf("failed to compute tensor size for %q: %w", name, err)
		}

		r.tensorList = append(r.tensorList, TensorInfo{
			Name:        name,
			Dims:        dims,
			Type:        tType,
			Offset:      offset,
			SizeInBytes: sizeBytes,
		})
	}

	alignment := uint64(32)
	if alignVal, ok := r.GetMetadataUint64("general.alignment"); ok {
		alignment = alignVal
	}
	if alignment == 0 || alignment > math.MaxUint32 || alignment&(alignment-1) != 0 {
		return fmt.Errorf("general.alignment %d is not a power of two", alignment)
	}

	currentOffset := intconv.To[uint64](br.offset)
	dataStart := (currentOffset + alignment - 1) & ^(alignment - 1)
	r.dataOffset = dataStart

	for i := range r.tensorList {
		t := &r.tensorList[i]
		start := r.dataOffset + t.Offset
		end := start + t.SizeInBytes

		if start < r.dataOffset || end < start || end > uint64(len(r.data)) {
			return fmt.Errorf("tensor %q data out of bounds: range [%d, %d] exceeds total file/buffer size %d", t.Name, start, end, len(r.data))
		}

		t.Data = r.data[start:end]
		r.tensors[t.Name] = *t
	}

	return nil
}

func parseMetadataValue(br *binaryReader, valType uint32) (any, error) {
	switch valType {
	case 0:
		return br.ReadByte()
	case 1:
		b, err := br.ReadByte()
		return intconv.Wrap[int8](b), err
	case 2:
		return br.ReadUint16()
	case 3:
		v, err := br.ReadUint16()
		return intconv.Wrap[int16](v), err
	case 4:
		return br.ReadUint32()
	case 5:
		v, err := br.ReadUint32()
		return intconv.Wrap[int32](v), err
	case 6:
		return br.ReadFloat32()
	case 7:
		b, err := br.ReadByte()
		return b != 0, err
	case 8:
		return br.ReadString(br)
	case 9:
		elemType, err := br.ReadUint32()
		if err != nil {
			return nil, err
		}
		length, err := br.ReadUint64()
		if err != nil {
			return nil, err
		}
		if length > 1000000 {
			return nil, fmt.Errorf("array length too large: %d", length)
		}
		var arr []any // grows as it is read: the length comes from the file
		for i := uint64(0); i < length; i++ {
			elem, err := parseMetadataValue(br, elemType)
			if err != nil {
				return nil, fmt.Errorf("failed to parse array element at %d: %w", i, err)
			}
			arr = append(arr, elem)
		}
		return arr, nil
	case 10:
		return br.ReadUint64()
	case 11:
		v, err := br.ReadUint64()
		return intconv.Wrap[int64](v), err
	case 12:
		return br.ReadFloat64()
	default:
		return nil, fmt.Errorf("unknown metadata type: %d", valType)
	}
}

func tensorSizeInBytes(numElements uint64, ggmlType uint32) (uint64, error) {
	switch ggmlType {
	case 0:
		return numElements * 4, nil
	case 1:
		return numElements * 2, nil
	case 2:
		if numElements%32 != 0 {
			return 0, fmt.Errorf("Q4_0 tensor size must be a multiple of 32 elements (got %d)", numElements)
		}
		return (numElements / 32) * 18, nil
	case 3:
		if numElements%32 != 0 {
			return 0, fmt.Errorf("Q4_1 tensor size must be a multiple of 32 elements (got %d)", numElements)
		}
		return (numElements / 32) * 20, nil
	case 6:
		if numElements%32 != 0 {
			return 0, fmt.Errorf("Q5_0 tensor size must be a multiple of 32 elements (got %d)", numElements)
		}
		return (numElements / 32) * 22, nil
	case 7:
		if numElements%32 != 0 {
			return 0, fmt.Errorf("Q5_1 tensor size must be a multiple of 32 elements (got %d)", numElements)
		}
		return (numElements / 32) * 24, nil
	case 8:
		if numElements%32 != 0 {
			return 0, fmt.Errorf("Q8_0 tensor size must be a multiple of 32 elements (got %d)", numElements)
		}
		return (numElements / 32) * 34, nil
	case 9:
		if numElements%32 != 0 {
			return 0, fmt.Errorf("Q8_1 tensor size must be a multiple of 32 elements (got %d)", numElements)
		}
		return (numElements / 32) * 36, nil
	case 10:
		if numElements%256 != 0 {
			return 0, fmt.Errorf("Q2_K tensor size must be a multiple of 256 elements (got %d)", numElements)
		}
		return (numElements / 256) * 84, nil
	case 11:
		if numElements%256 != 0 {
			return 0, fmt.Errorf("Q3_K tensor size must be a multiple of 256 elements (got %d)", numElements)
		}
		return (numElements / 256) * 110, nil
	case 12:
		if numElements%256 != 0 {
			return 0, fmt.Errorf("Q4_K tensor size must be a multiple of 256 elements (got %d)", numElements)
		}
		return (numElements / 256) * 144, nil
	case 13:
		if numElements%256 != 0 {
			return 0, fmt.Errorf("Q5_K tensor size must be a multiple of 256 elements (got %d)", numElements)
		}
		return (numElements / 256) * 176, nil
	case 14:
		if numElements%256 != 0 {
			return 0, fmt.Errorf("Q6_K tensor size must be a multiple of 256 elements (got %d)", numElements)
		}
		return (numElements / 256) * 210, nil
	case 142:
		if numElements%128 != 0 {
			return 0, fmt.Errorf("PQ2_0 tensor size must be a multiple of 128 elements (got %d)", numElements)
		}
		return (numElements / 128) * 34, nil
	case 20:
		if numElements%32 != 0 {
			return 0, fmt.Errorf("IQ4_NL tensor size must be a multiple of 32 elements (got %d)", numElements)
		}
		return (numElements / 32) * 18, nil
	case 23:
		if numElements%256 != 0 {
			return 0, fmt.Errorf("IQ4_XS tensor size must be a multiple of 256 elements (got %d)", numElements)
		}
		return (numElements / 256) * 136, nil
	case 24:
		return numElements * 1, nil
	case 25:
		return numElements * 2, nil
	case 26:
		return numElements * 4, nil
	case 27:
		return numElements * 8, nil
	case 28:
		return numElements * 8, nil
	case 30:
		return numElements * 2, nil
	case 39:
		if numElements%32 != 0 {
			return 0, fmt.Errorf("MXFP4 tensor size must be a multiple of 32 elements (got %d)", numElements)
		}
		return (numElements / 32) * 17, nil
	case formats.GGML_TYPE_P5_1:
		if numElements%128 != 0 {
			return 0, fmt.Errorf("P5_1 tensor size must be a multiple of 128 elements (got %d)", numElements)
		}
		return (numElements / 128) * 40, nil
	case formats.GGML_TYPE_U27_1:
		if numElements%128 != 0 {
			return 0, fmt.Errorf("U27_1 tensor size must be a multiple of 128 elements (got %d)", numElements)
		}
		return (numElements / 128) * 80, nil
	case formats.GGML_TYPE_U81_1:
		if numElements%128 != 0 {
			return 0, fmt.Errorf("U81_1 tensor size must be a multiple of 128 elements (got %d)", numElements)
		}
		return (numElements / 128) * 108, nil
	case formats.GGML_TYPE_T3_2:
		if numElements%512 != 0 {
			return 0, fmt.Errorf("T3_2 tensor size must be a multiple of 512 elements (got %d)", numElements)
		}
		return (numElements / 512) * 108, nil
	default:
		return 0, fmt.Errorf("unknown/unsupported tensor ggml_type: %d", ggmlType)
	}
}

func (r *Reader) GetMetadataString(key string) (string, bool) {
	val, ok := r.metadata[key]
	if !ok {
		return "", false
	}
	s, ok := val.Value.(string)
	return s, ok
}

func (r *Reader) GetMetadataUint64(key string) (uint64, bool) {
	val, ok := r.metadata[key]
	if !ok {
		return 0, false
	}
	switch v := val.Value.(type) {
	case uint64:
		return v, true
	case uint32:
		return uint64(v), true
	case uint16:
		return uint64(v), true
	case uint8:
		return uint64(v), true
	case int64:
		return intconv.Wrap[uint64](v), true
	case int32:
		return intconv.Wrap[uint64](v), true
	case int16:
		return intconv.Wrap[uint64](v), true
	case int8:
		return intconv.Wrap[uint64](v), true
	}
	return 0, false
}

// GetMetadataUint32 returns an integer value as 32 bits. A negative value (the -1 of an unset token id) keeps its two's complement form.
func (r *Reader) GetMetadataUint32(key string) (uint32, bool) {
	val, ok := r.GetMetadataUint64(key)
	return intconv.Wrap[uint32](val), ok
}

func (r *Reader) GetMetadataFloat32(key string) (float32, bool) {
	val, ok := r.metadata[key]
	if !ok {
		return 0, false
	}
	switch v := val.Value.(type) {
	case float32:
		return v, true
	case float64:
		return float32(v), true
	case uint32:
		return float32(v), true
	case uint64:
		return float32(v), true
	case int32:
		return float32(v), true
	case int64:
		return float32(v), true
	case int:
		return float32(v), true
	}
	return 0, false
}

func (r *Reader) GetMetadataBool(key string) (bool, bool) {
	val, ok := r.metadata[key]
	if !ok {
		return false, false
	}
	b, ok := val.Value.(bool)
	return b, ok
}

func (r *Reader) GetMetadataStringSlice(key string) ([]string, bool) {
	val, ok := r.metadata[key]
	if !ok {
		return nil, false
	}
	switch v := val.Value.(type) {
	case []string:
		return v, true
	case []any:
		res := make([]string, len(v))
		for i, item := range v {
			if str, ok := item.(string); ok {
				res[i] = str
			}
		}
		return res, true
	}
	return nil, false
}

func (r *Reader) GetMetadataFloat32Slice(key string) ([]float32, bool) {
	val, ok := r.metadata[key]
	if !ok {
		return nil, false
	}
	switch v := val.Value.(type) {
	case []float32:
		return v, true
	case []any:
		res := make([]float32, len(v))
		for i, item := range v {
			if f, ok := item.(float32); ok {
				res[i] = f
			} else if f64, ok := item.(float64); ok {
				res[i] = float32(f64)
			}
		}
		return res, true
	}
	return nil, false
}

// TODO: add comment
func (r *Reader) GetMetadataUint32Slice(key string) ([]uint32, bool) {
	val, ok := r.metadata[key]
	if !ok {
		return nil, false
	}
	toU32 := func(item any) (uint32, bool) {
		switch v := item.(type) {
		case uint32:
			return v, true
		case uint64:
			return intconv.Wrap[uint32](v), true
		case uint16:
			return uint32(v), true
		case uint8:
			return uint32(v), true
		case int32:
			return intconv.Wrap[uint32](v), true
		case int64:
			return intconv.Wrap[uint32](v), true
		case int16:
			return intconv.Wrap[uint32](v), true
		case int8:
			return intconv.Wrap[uint32](v), true
		case int:
			return intconv.Wrap[uint32](v), true
		}
		return 0, false
	}
	switch v := val.Value.(type) {
	case []uint32:
		return v, true
	case []any:
		res := make([]uint32, len(v))
		for i, item := range v {
			u, ok := toU32(item)
			if !ok {
				return nil, false
			}
			res[i] = u
		}
		return res, true
	}
	return nil, false
}

func (r *Reader) Metadata() map[string]MetadataValue {
	return r.metadata
}

func (r *Reader) Tensors() map[string]TensorInfo {
	return r.tensors
}

// TODO: add comment
func (r *Reader) HasTensor(name string) bool {
	if r == nil || r.tensors == nil {
		return false
	}
	_, ok := r.tensors[name]
	return ok
}

// TODO: add comment
func (r *Reader) TensorNames() []string {
	if r == nil || r.tensors == nil {
		return nil
	}
	names := make([]string, 0, len(r.tensors))
	for name := range r.tensors {
		names = append(names, name)
	}
	return names
}

func (r *Reader) GetTensorFloat32(name string) ([]float32, error) {
	if r == nil || r.tensors == nil {
		return nil, fmt.Errorf("tensor %q not found: reader uninitialized", name)
	}
	tensor, ok := r.tensors[name]
	if !ok {
		return nil, fmt.Errorf("tensor %q not found in GGUF reader", name)
	}

	numElements := 1
	for _, d := range tensor.Dims {
		numElements *= intconv.To[int](d)
	}
	out := make([]float32, numElements)

	pInfo := formats.TensorInfo{
		Name:        tensor.Name,
		Dims:        tensor.Dims,
		Type:        tensor.Type,
		Offset:      tensor.Offset,
		Data:        tensor.Data,
		SizeInBytes: tensor.SizeInBytes,
	}

	byteDst := unsafeSliceToBytes(out)
	if err := formats.DequantizeTensor(pInfo, byteDst); err != nil {
		switch tensor.Type {
		case 0:
			if len(tensor.Data) >= numElements*4 {
				for i := 0; i < numElements; i++ {
					bits := binary.LittleEndian.Uint32(tensor.Data[i*4 : (i+1)*4])
					out[i] = math.Float32frombits(bits)
				}
				return out, nil
			}
		case 1:
			if len(tensor.Data) >= numElements*2 {
				for i := 0; i < numElements; i++ {
					u16 := binary.LittleEndian.Uint16(tensor.Data[i*2 : (i+1)*2])
					out[i] = f16ToFloat32(u16)
				}
				return out, nil
			}
		}
		return nil, err
	}
	return out, nil
}

func unsafeSliceToBytes(slice []float32) []byte {
	return formats.Float32SliceToBytes(slice)
}

// TODO: add comment
func f16ToFloat32(u16 uint16) float32 { return formats.F16ToFloat32(u16) }

// GetMetadataBoolSlice returns an array-of-bool metadata value (e.g. <arch>.attention.sliding_window_pattern).
func (r *Reader) GetMetadataBoolSlice(key string) ([]bool, bool) {
	val, ok := r.metadata[key]
	if !ok {
		return nil, false
	}
	switch v := val.Value.(type) {
	case []bool:
		return v, true
	case []any:
		res := make([]bool, len(v))
		for i, item := range v {
			b, ok := item.(bool)
			if !ok {
				return nil, false
			}
			res[i] = b
		}
		return res, true
	}
	return nil, false
}

// ReadTensorAt copies len(dst) bytes of the named tensor, starting at byte offset off inside it, into dst with an
// ordinary file read (large sequential reads at disk speed, instead of demand-paging the mapping one fault at a
// time -- 3-4x faster on a spinning disk). ok is false when the reader has no backing file (ParseBytes) or the
// tensor does not exist; err reports a short or failed read.
func (r *Reader) ReadTensorAt(name string, off int64, dst []byte) (ok bool, err error) {
	if p := r.partOf[name]; p != nil {
		return p.ReadTensorAt(name, off, dst)
	}
	t, found := r.tensors[name]
	if !found || r.file == nil {
		return false, nil
	}
	if off < 0 || off+int64(len(dst)) > intconv.To[int64](t.SizeInBytes) {
		return true, fmt.Errorf("gguf: read of %d bytes at %d outside tensor %q (%d bytes)", len(dst), off, name, t.SizeInBytes)
	}
	n, err := r.file.ReadAt(dst, intconv.To[int64](r.dataOffset+t.Offset)+off)
	if err != nil && !(err == io.EOF && n == len(dst)) {
		return true, fmt.Errorf("gguf: reading tensor %q: %w", name, err)
	}
	return true, nil
}

// TensorFileOffset is the absolute offset of a tensor's data in the file at Path, for ordering reads by disk position. ok is false for a tensor of
// another file of a split model.
func (r *Reader) TensorFileOffset(name string) (int64, bool) {
	t, ok := r.tensors[name]
	if !ok || r.partOf[name] != nil {
		return 0, false
	}
	return intconv.To[int64](r.dataOffset + t.Offset), true
}

// Path is the file the reader was opened from ("" for ParseBytes readers).
func (r *Reader) Path() string {
	if r == nil || r.file == nil {
		return ""
	}
	return r.file.Name()
}
