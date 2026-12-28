package core

import (
	"fmt"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/formats/gguf"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// weightLoader.go: the loader entry points of the weight-format rule (weightFormat.go).

// formatPolicy is the policy the loader applies; the zero value means DefaultFormatPolicy.
func (wm *ModelLoader) formatPolicy() FormatPolicy {
	if wm.Policy == (FormatPolicy{}) {
		return DefaultFormatPolicy
	}
	return wm.Policy
}

// GetFormattedWeight uploads tensor `name` of the GGUF behind the loader in the device format the rule picks for `class` and returns
// the buffer with that format. A ClassMatMul weight comes back wrapped in a FormattedWeight (UnwrapWeight), so it can sit in the weight
// structs of a model family and the matmul recorder multiplies it in its own format; the other classes return the plain buffer.
//
// A tensor the loader cannot read raw (no GGUF reader, a file type outside QuantFromGGML) falls to the float32 path of
// GetEagerGPUWeight, which is the rule's answer for ClassSmall anyway. nil when the tensor does not exist.
func (wm *ModelLoader) GetFormattedWeight(name string, class WeightClass) (backend.DevicePtr, backend.QuantType) {
	if wm == nil {
		return nil, backend.QUANT_FP_32
	}
	wm.mu.RLock()
	if e, ok := wm.formatted[name]; ok {
		wm.mu.RUnlock()
		return e.DevicePtr, e.Format
	}
	wm.mu.RUnlock()

	if info, src, ok := wm.rawTensor(name); ok && class != ClassSmall {
		g := wm.Base.Gpuer
		var elems int64 = 1
		for _, d := range info.Dims {
			elems *= intconv.To[int64](d)
		}
		ptr, f, err := FormatAndUpload(g, info.Data, src, elems, ColsOfGGUF(info.Dims), class, wm.formatPolicy())
		if err != nil {
			panic(fmt.Sprintf("CRITICAL: uploading weight %q: %v", name, err))
		}
		e := FormattedWeight{DevicePtr: ptr, Format: f.Type}
		wm.mu.Lock()
		if wm.formatted == nil {
			wm.formatted = map[string]FormattedWeight{}
		}
		wm.formatted[name] = e
		wm.mu.Unlock()
		if class == ClassMatMul {
			return e, f.Type
		}
		return ptr, f.Type
	}
	ptr := wm.GetEagerGPUWeight(name)
	return ptr, backend.QUANT_FP_32
}

// GetOptionalFormattedWeight is GetFormattedWeight for a tensor that may be absent (nil then).
func (wm *ModelLoader) GetOptionalFormattedWeight(name string, class WeightClass) backend.DevicePtr {
	if wm == nil || !wm.HasWeight(name) {
		return nil
	}
	ptr, _ := wm.GetFormattedWeight(name, class)
	return ptr
}

// ResolveOptionalMatMul is ResolveOptionalLinear for a weight a GEMM reads: the matrix in the format of the rule, the bias as float32.
func (wm *ModelLoader) ResolveOptionalMatMul(prefix string) (backend.DevicePtr, backend.DevicePtr) {
	return wm.GetOptionalFormattedWeight(prefix+".weight", ClassMatMul), wm.GetOptionalGPUWeight(prefix + ".bias")
}

// rawTensor finds the tensor in the GGUF reader (key resolver applied) and maps its file type; ok is false when there is no reader,
// no such tensor, or a file type outside QuantFromGGML.
func (wm *ModelLoader) rawTensor(name string) (info rawInfo, src backend.QuantType, ok bool) {
	if wm.Reader == nil || wm.Base == nil || wm.Base.Gpuer == nil || wm.Base.Gpuer.Driver == nil {
		return rawInfo{}, 0, false
	}
	key := name
	if wm.Resolver != nil {
		key = wm.Resolver.ResolveKey(name)
	}
	ti, found := wm.Reader.Tensors()[key]
	if !found || len(ti.Data) == 0 {
		return rawInfo{}, 0, false
	}
	src, ok = QuantFromGGML(ti.Type)
	if !ok {
		return rawInfo{}, 0, false
	}
	return rawInfo{Dims: ti.Dims, Data: ti.Data}, src, true
}

type rawInfo struct {
	Dims []uint64
	Data []byte
}

// RawTensor returns a tensor of a checkpoint reader as the file stores it: the bytes, the ggml type number, the shape and whether the shape is
// listed outermost first (safetensors) or innermost first (GGUF). ok is false for a provider without raw access (a synthetic test provider) or
// a missing tensor.
func RawTensor(provider TensorFloat32Provider, name string) (data []byte, typ uint32, shape []uint64, rowMajor bool, ok bool) {
	switch p := provider.(type) {
	case interface {
		GetRawTensor(string) (formats.TensorInfo, bool, bool)
	}:
		ti, rm, found := p.GetRawTensor(name)
		if !found || len(ti.Data) == 0 {
			return nil, 0, nil, false, false
		}
		return ti.Data, ti.Type, ti.Dims, rm, true
	case *gguf.Reader:
		if p == nil {
			return nil, 0, nil, false, false
		}
		ti, found := p.Tensors()[name]
		if !found || len(ti.Data) == 0 {
			return nil, 0, nil, false, false
		}
		return ti.Data, ti.Type, ti.Dims, false, true
	case interface {
		GetTensorInfo(string) (formats.TensorInfo, bool)
	}:
		ti, found := p.GetTensorInfo(name)
		if !found || len(ti.Data) == 0 {
			return nil, 0, nil, false, false
		}
		return ti.Data, ti.Type, ti.Dims, true, true
	}
	return nil, 0, nil, false, false
}

// UploadMatMulWeight uploads the projection weight `name` of a checkpoint reader in the format the rule picks for ClassMatMul and returns it
// as a core.FormattedWeight (prog.Builder.MatMul multiplies it in that format). A provider without raw access gets the float32 answer of the
// rule's conservative platform: nil is returned and the caller keeps its own float32 upload.
func UploadMatMulWeight(g *gpuer.Gpuer, provider TensorFloat32Provider, name string) (backend.DevicePtr, error) {
	data, typ, shape, rowMajor, ok := RawTensor(provider, name)
	if !ok {
		return nil, nil
	}
	src, okType := QuantFromGGML(typ)
	if !okType {
		return nil, nil
	}
	var elems int64 = 1
	for _, d := range shape {
		elems *= intconv.To[int64](d)
	}
	cols := ColsOfGGUF(shape)
	if rowMajor {
		cols = ColsOfRowMajor(shape)
	}
	ptr, f, err := FormatAndUpload(g, data, src, elems, cols, ClassMatMul, DefaultFormatPolicy)
	if err != nil {
		return nil, fmt.Errorf("weight %q: %w", name, err)
	}
	return FormattedWeight{DevicePtr: ptr, Format: f.Type}, nil
}

// FreeWeight releases the device buffer of a weight, unwrapping a FormattedWeight (a driver only frees its own pointer type). Nil is a no-op.
func FreeWeight(drv backend.GPUDriver, w backend.DevicePtr) {
	if drv == nil || w == nil {
		return
	}
	p, _ := UnwrapWeight(w)
	_ = drv.Free(p)
}

// SliceThirds splits a raw ClassMatMul tensor stored as three row blocks (a fused q|k|v projection) into its three parts, valid for every
// type whose rows are whole (dense and block formats alike): the file's byte layout is row-major, so each third is a contiguous byte range.
func SliceThirds(data []byte, shape []uint64, rowMajor bool) (parts [3][]byte, partShape []uint64, ok bool) {
	if len(shape) != 2 || len(data)%3 != 0 {
		return parts, nil, false
	}
	rowsIdx := 1
	if rowMajor {
		rowsIdx = 0
	}
	if shape[rowsIdx]%3 != 0 {
		return parts, nil, false
	}
	partShape = append([]uint64(nil), shape...)
	partShape[rowsIdx] /= 3
	third := len(data) / 3
	for i := range parts {
		parts[i] = data[i*third : (i+1)*third]
	}
	return parts, partShape, true
}

// UploadMatMulBytes is UploadMatMulWeight for bytes the caller already holds (a slice of a fused tensor).
func UploadMatMulBytes(g *gpuer.Gpuer, data []byte, typ uint32, shape []uint64, rowMajor bool) (backend.DevicePtr, error) {
	src, ok := QuantFromGGML(typ)
	if !ok {
		return nil, fmt.Errorf("weight type %d has no device format", typ)
	}
	var elems int64 = 1
	for _, d := range shape {
		elems *= intconv.To[int64](d)
	}
	cols := ColsOfGGUF(shape)
	if rowMajor {
		cols = ColsOfRowMajor(shape)
	}
	ptr, f, err := FormatAndUpload(g, data, src, elems, cols, ClassMatMul, DefaultFormatPolicy)
	if err != nil {
		return nil, err
	}
	return FormattedWeight{DevicePtr: ptr, Format: f.Type}, nil
}
