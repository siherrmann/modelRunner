package core

import (
	"fmt"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
)

// weightUpload.go: the device-side half of the weight-format rule (weightFormat.go). UploadFormatted puts the bytes of a tensor as the
// file stores them into device memory in the format the rule chose; every conversion between the two runs as a recorded GPU program
// (Dequantize, ConvertF32ToF16, the Q8_0 quantiser kernel), in chunks, so the device never holds the file copy and the converted
// copy of a large table at the same time. Nothing here does arithmetic on the host.

// QuantizeKernelName is the load-time Q8_0 quantiser (platform/*/shaders/quantization.*, CPU: kernels_quantize.go).
const QuantizeKernelName = "quantize_q8_0_kernel"

// uploadChunkElems (a variable only so that a test can make the chunks small) is the number of values converted per chunk: a multiple of every block size (32, 128, 256) and of the 32-value rows
// of a Q8_0 table; 16M values are 64 MB as float32.
var uploadChunkElems int64 = 1 << 24

// UploadFormatted copies the elems values in data (type src, rows of cols values) into a new device buffer in format dst. src == dst
// is a plain byte copy. Conversions: any type to float32 or float16, and a dense type (f32 / f16 / bf16) to Q8_0.
func UploadFormatted(g *gpuer.Gpuer, data []byte, src backend.QuantType, elems, cols int64, dst backend.QuantType) (backend.DevicePtr, error) {
	if g == nil || g.Driver == nil {
		return nil, fmt.Errorf("upload: no driver")
	}
	if want := FormatBytes(src, elems, cols); int64(len(data)) < want {
		return nil, fmt.Errorf("upload: %d bytes of %v for %d values, need %d", len(data), src, elems, want)
	}
	drv := g.Driver
	if src == dst {
		ptr, err := drv.Alloc(FormatBytes(dst, elems, cols))
		if err != nil {
			return nil, err
		}
		if err := drv.MemcpyH2D(ptr, data[:FormatBytes(src, elems, cols)]); err != nil {
			_ = drv.Free(ptr)
			return nil, err
		}
		return ptr, nil
	}
	switch dst {
	case backend.QUANT_FP_32, backend.QUANT_FP_16:
	case backend.QUANT_Q_8_0:
		if !isDense(src) || cols <= 0 || cols%32 != 0 || elems%32 != 0 {
			return nil, fmt.Errorf("upload: cannot quantise %v (%d values, rows of %d) to Q8_0", src, elems, cols)
		}
	default:
		return nil, fmt.Errorf("upload: no conversion %v -> %v", src, dst)
	}

	out, err := drv.Alloc(FormatBytes(dst, elems, cols))
	if err != nil {
		return nil, err
	}
	stream, err := drv.CreateStream()
	if err != nil {
		_ = drv.Free(out)
		return nil, err
	}
	defer func() { _ = drv.DestroyStream(stream) }()
	ctx := backend.DriverContext{Driver: drv, Stream: stream}

	fail := func(e error) (backend.DevicePtr, error) { _ = drv.Free(out); return nil, e }
	for first := int64(0); first < elems; first += uploadChunkElems {
		n := min(uploadChunkElems, elems-first)
		// source bytes of this chunk: chunk starts are multiples of the block size, so they are exact byte offsets
		be, bb, _ := backend.QuantBlock(src)
		srcOff := first / int64(be) * int64(bb)
		srcLen := (n + int64(be) - 1) / int64(be) * int64(bb)
		dIn, err := drv.Alloc(srcLen)
		if err != nil {
			return fail(err)
		}
		if err := drv.MemcpyH2D(dIn, data[srcOff:srcOff+srcLen]); err != nil {
			_ = drv.Free(dIn)
			return fail(err)
		}
		rec := backend.NewRec(g.Engine, ctx)
		var tmp backend.DevicePtr
		switch dst {
		case backend.QUANT_Q_8_0:
			dOut := out.Offset(first/32*34, n/32*34)
			rec.Call("DispatchKernel", QuantizeKernelName, [3]uint32{intconv.To[uint32]((n/32 + 255) / 256), 1, 1}, [3]uint32{256, 1, 1},
				[]backend.Slot{rec.Ext(dIn), rec.Ext(dOut)}, []any{intconv.To[int32](n / 32), intconv.To[int32](src)})
		case backend.QUANT_FP_32:
			rec.Call("Dequantize", rec.Ext(dIn), rec.Ext(out.Offset(first*4, n*4)), int(n), src)
		case backend.QUANT_FP_16:
			tmp, err = drv.Alloc(n * 4)
			if err != nil {
				_ = drv.Free(dIn)
				return fail(err)
			}
			rec.Call("Dequantize", rec.Ext(dIn), rec.Ext(tmp), int(n), src)
			rec.Call("ConvertF32ToF16", rec.Ext(tmp), rec.Ext(out.Offset(first*2, n*2)), int(n))
		}
		err = rec.RunOnce(nil)
		_ = drv.Free(dIn)
		if tmp != nil {
			_ = drv.Free(tmp)
		}
		if err != nil {
			return fail(fmt.Errorf("upload %v -> %v: %w", src, dst, err))
		}
	}
	return out, nil
}

// ColsOfGGUF is the row width of a GGUF tensor: its dimensions are listed innermost first.
func ColsOfGGUF(dims []uint64) int64 {
	if len(dims) == 0 {
		return 1
	}
	return intconv.To[int64](dims[0])
}

// ColsOfRowMajor is the row width of a tensor whose shape is listed outermost first (safetensors, PyTorch).
func ColsOfRowMajor(shape []uint64) int64 {
	if len(shape) == 0 {
		return 1
	}
	return intconv.To[int64](shape[len(shape)-1])
}

// FormatAndUpload is the whole rule in one call, the entry point for loaders that hold the raw bytes of a tensor themselves (the GGUF
// ModelLoader, the safetensors readers of the embedder, the LLM per-layer-embedding table): decide the format of a tensor of the given
// class and file type with the platform's capabilities (CapsOf(g.Engine)), upload it in that format and return the buffer with the
// decision. data is the tensor as the file stores it (src is its type, elems its value count, cols its row width).
func FormatAndUpload(g *gpuer.Gpuer, data []byte, src backend.QuantType, elems, cols int64, class WeightClass, pol FormatPolicy) (backend.DevicePtr, WeightFormat, error) {
	if g == nil || g.Driver == nil {
		return nil, WeightFormat{}, fmt.Errorf("upload: no driver")
	}
	f, err := DecideWeightFormat(class, WeightSource{Type: src, Elems: elems, Cols: cols}, CapsOf(g.Engine), pol)
	if err != nil {
		return nil, f, err
	}
	ptr, err := UploadFormatted(g, data, src, elems, cols, f.Type)
	return ptr, f, err
}
