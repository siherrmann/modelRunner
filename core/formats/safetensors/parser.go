package safetensors

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/intconv"
)

const (
	TYPE_F_32        uint32 = 0  // TODO: add info
	TYPE_F_16        uint32 = 1  // TODO: add info
	TYPE_I_8         uint32 = 24 // TODO: add info
	TYPE_I_16        uint32 = 25 // TODO: add info
	TYPE_I_32        uint32 = 26 // TODO: add info
	TYPE_F_64        uint32 = 27 // TODO: add info
	TYPE_I_64        uint32 = 28 // TODO: add info
	TYPE_BF_16       uint32 = 30 // TODO: add info
	TYPE_U_8         uint32 = 40 // TODO: add info
	TYPE_U_16        uint32 = 41 // TODO: add info
	TYPE_U_32        uint32 = 42 // TODO: add info
	TYPE_U_64        uint32 = 43 // TODO: add info
	TYPE_BOOL        uint32 = 50 // TODO: add info
	TYPE_F_8_E_4_M_3 uint32 = 60 // TODO: add info
	TYPE_F_8_E_5_M_2 uint32 = 61 // TODO: add info
)

// SafetensorType constants for format identification.

// SafetensorMeta describes individual tensor metadata inside the JSON header.
type SafetensorMeta struct {
	Dtype       string   `json:"dtype"`
	Shape       []uint64 `json:"shape"`
	DataOffsets []uint64 `json:"data_offsets"`
}

// Reader parses and maintains Safetensors metadata and memory-mapped weight slices.
type Reader struct {
	file       *os.File
	filePath   string
	data       []byte
	headerSize uint64
	dataOffset uint64
	metadata   map[string]string
	rawMetas   map[string]SafetensorMeta
	tensors    map[string]formats.TensorInfo
	tensorList []formats.TensorInfo
}

// TODO: add comment
func (r *Reader) FilePath() string {
	if r == nil {
		return ""
	}
	return r.filePath
}

// TODO: add comment
func ParseFile(filePath string) (*Reader, error) {
	return ParseFileWithDirectDisk(filePath, false)
}

// TODO: add comment
func ParseFileWithDirectDisk(filePath string, directDisk bool) (*Reader, error) {
	file, err := os.Open(filePath) // #nosec G304 -- a file of the checkpoint the caller names
	if err != nil {
		return nil, fmt.Errorf("failed to open safetensors file: %w", err)
	}

	info, err := file.Stat()
	if err != nil {
		_ = file.Close()
		return nil, fmt.Errorf("failed to stat safetensors file: %w", err)
	}

	size := info.Size()
	data, err := formats.MmapFileWithDirectDisk(file, size, directDisk)
	if err != nil {
		_ = file.Close()
		return nil, fmt.Errorf("failed to mmap safetensors file: %w", err)
	}

	r := &Reader{
		file:     file,
		filePath: filePath,
		data:     data,
		metadata: make(map[string]string),
		rawMetas: make(map[string]SafetensorMeta),
		tensors:  make(map[string]formats.TensorInfo),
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
		metadata: make(map[string]string),
		rawMetas: make(map[string]SafetensorMeta),
		tensors:  make(map[string]formats.TensorInfo),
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
	return formats.AdviseDontNeed(r.data)
}

func (r *Reader) Close() error {
	var errs []error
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
		return fmt.Errorf("errors closing safetensors reader: %v", errs)
	}
	return nil
}

func (r *Reader) parseHeaders() error {
	if len(r.data) < 8 {
		return fmt.Errorf("file too short: %d bytes, need at least 8 bytes for header size", len(r.data))
	}

	r.headerSize = binary.LittleEndian.Uint64(r.data[0:8])
	if r.headerSize > intconv.To[uint64](len(r.data)-8) {
		return fmt.Errorf("safetensors header size %d exceeds total file size %d", r.headerSize, len(r.data))
	}

	r.dataOffset = 8 + r.headerSize
	headerJSON := r.data[8:r.dataOffset]
	dataSize := uint64(len(r.data)) - r.dataOffset

	var rawMap map[string]json.RawMessage
	if err := json.Unmarshal(headerJSON, &rawMap); err != nil {
		return fmt.Errorf("failed to unmarshal safetensors header JSON: %w", err)
	}

	for key, rawMsg := range rawMap {
		if key == "__metadata__" {
			var meta map[string]string
			if err := json.Unmarshal(rawMsg, &meta); err == nil {
				r.metadata = meta
			}
			continue
		}

		var tMeta SafetensorMeta
		if err := json.Unmarshal(rawMsg, &tMeta); err != nil {
			continue
		}

		if len(tMeta.DataOffsets) != 2 {
			return fmt.Errorf("invalid data_offsets for tensor %q: expected 2 elements, got %d", key, len(tMeta.DataOffsets))
		}

		if tMeta.DataOffsets[0] > tMeta.DataOffsets[1] || tMeta.DataOffsets[1] > dataSize {
			return fmt.Errorf("tensor %q data offsets [%d, %d] out of bounds for file size %d", key, tMeta.DataOffsets[0], tMeta.DataOffsets[1], len(r.data))
		}

		startByte, endByte := r.dataOffset+tMeta.DataOffsets[0], r.dataOffset+tMeta.DataOffsets[1]

		tType := MapDtypeToTypeID(tMeta.Dtype)
		sizeInBytes := tMeta.DataOffsets[1] - tMeta.DataOffsets[0]
		elements, err := formats.CheckShape(tMeta.Shape)
		if err != nil {
			return fmt.Errorf("tensor %q: %w", key, err)
		}
		if elements > 8*sizeInBytes { // no type packs an element into less than a bit
			return fmt.Errorf("tensor %q: shape %v does not fit into its %d bytes", key, tMeta.Shape, sizeInBytes)
		}
		tensorData := r.data[startByte:endByte]

		tInfo := formats.TensorInfo{
			Name:        key,
			Dims:        tMeta.Shape,
			Type:        tType,
			Offset:      tMeta.DataOffsets[0],
			Data:        tensorData,
			SizeInBytes: sizeInBytes,
		}

		r.rawMetas[key] = tMeta
		r.tensors[key] = tInfo
		r.tensorList = append(r.tensorList, tInfo)
	}

	return nil
}

// TODO: add comment
func MapDtypeToTypeID(dtype string) uint32 {
	switch dtype {
	case "F32":
		return TYPE_F_32
	case "F16":
		return TYPE_F_16
	case "BF16":
		return TYPE_BF_16
	case "I8":
		return TYPE_I_8
	case "I16":
		return TYPE_I_16
	case "I32":
		return TYPE_I_32
	case "I64":
		return TYPE_I_64
	case "F64":
		return TYPE_F_64
	case "U8":
		return TYPE_U_8
	case "U16":
		return TYPE_U_16
	case "U32":
		return TYPE_U_32
	case "U64":
		return TYPE_U_64
	case "BOOL":
		return TYPE_BOOL
	case "F8_E4M3":
		return TYPE_F_8_E_4_M_3
	case "F8_E5M2":
		return TYPE_F_8_E_5_M_2
	default:
		return TYPE_F_32
	}
}

// TODO: add comment
func (r *Reader) HasTensor(name string) bool {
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

// TODO: add comment
func (r *Reader) Tensors() map[string]formats.TensorInfo {
	return r.tensors
}

// TODO: add comment
func (r *Reader) Metadata() map[string]string {
	return r.metadata
}

// TODO: add comment
func (r *Reader) GetTensorInfo(name string) (formats.TensorInfo, bool) {
	tInfo, ok := r.tensors[name]
	return tInfo, ok
}

// TODO: add comment
func (r *Reader) GetTensorFloat32(name string) ([]float32, error) {
	tensor, ok := r.tensors[name]
	if !ok {
		return nil, fmt.Errorf("tensor %q not found in safetensors reader", name)
	}

	numElements := 1
	for _, d := range tensor.Dims {
		numElements *= intconv.To[int](d)
	}
	if numElements == 0 {
		return []float32{}, nil
	}

	out := make([]float32, numElements)

	// FP8 types are not handled by formats.DequantizeTensor; decode them here.
	switch tensor.Type {
	case TYPE_F_8_E_4_M_3, TYPE_F_8_E_5_M_2:
		if len(tensor.Data) != numElements {
			return nil, fmt.Errorf("failed to dequantize tensor %q: size mismatch: expected %d bytes, got %d", name, numElements, len(tensor.Data))
		}
		dec := F8E4M3ToFloat32
		if tensor.Type == TYPE_F_8_E_5_M_2 {
			dec = F8E5M2ToFloat32
		}
		for i, b := range tensor.Data {
			out[i] = dec(b)
		}
		return out, nil
	}
	byteDst := unsafeSliceToBytes(out)

	if err := formats.DequantizeTensor(tensor, byteDst); err != nil {
		return nil, fmt.Errorf("failed to dequantize tensor %q: %w", name, err)
	}

	return out, nil
}

func unsafeSliceToBytes(slice []float32) []byte {
	return formats.Float32SliceToBytes(slice)
}

// TODO: add comment
func BF16ToFloat32(u16 uint16) float32 { return formats.BF16ToFloat32(u16) }

// TODO: add comment
func Float32ToBF16(f float32) uint16 { return formats.Float32ToBF16(f) }

// F8E4M3ToFloat32 decodes one OCP float8 e4m3fn value (bias 7, no infinities, NaN only at S.1111.111).
func F8E4M3ToFloat32(b byte) float32 { return formats.E4M3Values[b] }

// F8E5M2ToFloat32 decodes one OCP float8 e5m2 value (bias 15, IEEE-style infinities and NaNs).
func F8E5M2ToFloat32(b byte) float32 {
	sign := uint32(b>>7) & 0x1
	exp := uint32(b>>2) & 0x1F
	mant := uint32(b) & 0x3

	if exp == 0 {
		if mant == 0 {
			return math.Float32frombits(sign << 31)
		}
		val := float32(mant) / 4.0 * math.Float32frombits(0x38800000) // subnormal: m/4 * 2^-14
		if sign != 0 {
			return -val
		}
		return val
	}
	if exp == 0x1F {
		if mant == 0 {
			if sign != 0 {
				return float32(math.Inf(-1))
			}
			return float32(math.Inf(1))
		}
		return float32(math.NaN())
	}
	expF32 := exp + 127 - 15
	mantF32 := mant << 21
	bits := (sign << 31) | (expF32 << 23) | mantF32
	return math.Float32frombits(bits)
}
