package core

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// weightFormat.go: THE rule that decides in which format a weight lives in device memory (baseline/WeightFormats-report.md).
//
// Every loader of the modelrunner (GGUF and safetensors LLMs, the embedder, STT, TTS, the vision encoders) asks this one function
// instead of choosing a format on its own. The decision depends on three things only: the class of the tensor (what reads it), the
// format of the file, and what the platform can do without expanding the weight.
//
//	ClassMatMul  (a dense [N rows, K cols] projection, y = x W^T)
//	  1. The file's block quantisation (Q4_0 ... Q6_K, PQ2_0) stays as it is when the platform multiplies it natively
//	     (FormatCaps.NativeMatMul: fused dequantise+GEMV, no expanded copy). This is the format the file was made for.
//	  2. Otherwise half precision (fp16) when the platform's GEMM takes fp16 weights (FormatCaps.HalfMatMul, GemmWeightType == fp16).
//	  3. Otherwise float32 (the CPU platform multiplies fp32 weights directly and keeps host memory, not VRAM, so it never expands).
//	  A dense file type (f32 / f16 / bf16) takes steps 2-3 directly; a file that already is fp16 stays fp16 (nothing to convert).
//	ClassLookup  (an embedding / per-layer-embedding table read by row id through a gather kernel)
//	  1. A block-quantised or half-precision table stays as it is: every gather kernel decodes those in place.
//	  2. A dense table that is at least FormatPolicy.LookupMinBytes large is quantised once at load to FormatPolicy.LookupQuant
//	     (default Q8_0, 1.0625 B/value) by a GPU kernel (QuantizeOnDevice) -- the loader never does arithmetic on the host.
//	  3. A smaller dense table stays as it is.
//	  The placement of a table is a named parameter, FormatPolicy.LookupPlacement (default PlaceVRAM). PlaceHostPinned (rows read from
//	  pinned host memory by the gather kernel, only the rows of the current tokens cross the bus) is part of the vocabulary so that
//	  callers can name it, but no loader implements it yet: DecideWeightFormat reports ErrPlacementUnsupported for it.
//	ClassSmall   (norms, biases, convolution kernels, position tables, anything a non-GEMM kernel reads)
//	  float32. These tensors are tiny next to the matrices and several kernels read them as float32 only.
//
// The rule is pure (types in, format out) so the same function sizes a model before it is loaded (Bytes, used by the VRAM budget in
// modalities/llm/vrambudget.go) and decides the format while it loads -- there is no second table to keep in step.

// WeightClass says what reads a tensor.
type WeightClass int

const (
	// ClassMatMul is a projection weight multiplied by activations (rows = outputs, cols = inputs).
	ClassMatMul WeightClass = iota
	// ClassLookup is a table that kernels read row by row (token embedding, per-layer embedding).
	ClassLookup
	// ClassSmall is every other tensor (norm, bias, conv kernel, position table).
	ClassSmall
)

func (c WeightClass) String() string {
	switch c {
	case ClassMatMul:
		return "matmul"
	case ClassLookup:
		return "lookup"
	case ClassSmall:
		return "small"
	}
	return fmt.Sprintf("class(%d)", int(c))
}

// Placement says where a lookup table lives.
type Placement int

const (
	// PlaceVRAM keeps the table in device memory (the only implemented placement).
	PlaceVRAM Placement = iota
	// PlaceHostPinned would keep the table in pinned host memory and let the gather kernel read the rows of the current tokens over
	// the bus. Named for the vocabulary of the rule; no loader implements it (see ErrPlacementUnsupported).
	PlaceHostPinned
)

// ErrPlacementUnsupported is returned for a placement no loader implements yet.
var ErrPlacementUnsupported = fmt.Errorf("weight placement not supported")

// FormatCaps are the platform facts the rule needs. The zero value is the most conservative platform (float32 everywhere).
type FormatCaps struct {
	// NativeMatMul reports whether a weight of type qt with rows of k values is multiplied without expanding it. Nil: never.
	NativeMatMul func(qt backend.QuantType, k int) bool
	// HalfMatMul is true when the platform's GEMM takes fp16 weights (MathEngine.GemmWeightType() == QUANT_FP_16).
	HalfMatMul bool
	// QuantizeQ8_0 is true when the platform has the load-time Q8_0 quantiser kernel (QuantizeKernelName).
	QuantizeQ8_0 bool
}

// CapsOf reads the FormatCaps of a math engine through the optional capabilities of the backend package.
func CapsOf(engine any) FormatCaps {
	var c FormatCaps
	if ns, ok := engine.(backend.NativeQuantSupport); ok {
		c.NativeMatMul = ns.NativeQuantMatMul
	}
	if g, ok := engine.(interface{ GemmWeightType() backend.QuantType }); ok {
		c.HalfMatMul = g.GemmWeightType() == backend.QUANT_FP_16
	}
	if ks, ok := engine.(backend.KernelSupport); ok {
		c.QuantizeQ8_0 = ks.HasKernel(QuantizeKernelName)
	}
	return c
}

// FormatPolicy holds the named parameters of the rule. DefaultFormatPolicy is what every loader uses unless a caller says otherwise.
type FormatPolicy struct {
	// LookupQuant is the format a large dense lookup table is quantised to at load. QUANT_UNKNOWN keeps the table as it is.
	// Default QUANT_Q_8_0 (the only quantiser kernel there is; near-lossless: 8 bit with a scale per 32 values).
	LookupQuant backend.QuantType
	// LookupMinBytes is the size from which a dense lookup table is quantised. Default 64 MiB.
	LookupMinBytes int64
	// LookupPlacement is where a lookup table lives. Default PlaceVRAM.
	LookupPlacement Placement
}

// DefaultFormatPolicy is the documented default of the rule.
var DefaultFormatPolicy = FormatPolicy{LookupQuant: backend.QUANT_Q_8_0, LookupMinBytes: 64 << 20, LookupPlacement: PlaceVRAM}

// WeightSource describes a tensor as the file stores it.
type WeightSource struct {
	Type  backend.QuantType // format in the file
	Elems int64             // number of values
	Cols  int64             // values per row (the innermost dimension); 0 when unknown
}

// WeightFormat is the decision: the format in device memory and its placement.
type WeightFormat struct {
	Type      backend.QuantType
	Placement Placement
}

// Bytes is the device memory the tensor takes in this format.
func (f WeightFormat) Bytes(elems, cols int64) int64 { return FormatBytes(f.Type, elems, cols) }

// FormatBytes is the size of elems values of type qt, in rows of cols values (a block format pads nothing: cols must be a multiple
// of the block, otherwise the tensor is sized as if it were one row).
func FormatBytes(qt backend.QuantType, elems, cols int64) int64 {
	be, bb, ok := backend.QuantBlock(qt)
	if !ok {
		return elems * 4
	}
	if be == 1 {
		return elems * int64(bb)
	}
	if cols <= 0 {
		cols = elems
	}
	rows := elems / cols
	if rows == 0 {
		rows = 1
	}
	return rows * ((cols + int64(be) - 1) / int64(be)) * int64(bb)
}

func isBlockQuant(qt backend.QuantType) bool {
	be, _, ok := backend.QuantBlock(qt)
	return ok && be > 1
}

func isDense(qt backend.QuantType) bool {
	be, _, ok := backend.QuantBlock(qt)
	return ok && be == 1 && qt != backend.QUANT_FP_8
}

// DecideWeightFormat applies the rule above.
func DecideWeightFormat(class WeightClass, src WeightSource, caps FormatCaps, pol FormatPolicy) (WeightFormat, error) {
	switch class {
	case ClassMatMul:
		if isBlockQuant(src.Type) && caps.NativeMatMul != nil && src.Cols > 0 && caps.NativeMatMul(src.Type, int(src.Cols)) {
			return WeightFormat{Type: src.Type}, nil
		}
		if src.Type == backend.QUANT_FP_16 {
			if caps.HalfMatMul {
				return WeightFormat{Type: backend.QUANT_FP_16}, nil
			}
			return WeightFormat{Type: backend.QUANT_FP_32}, nil
		}
		if caps.HalfMatMul {
			return WeightFormat{Type: backend.QUANT_FP_16}, nil
		}
		return WeightFormat{Type: backend.QUANT_FP_32}, nil
	case ClassLookup:
		if pol.LookupPlacement != PlaceVRAM {
			return WeightFormat{}, fmt.Errorf("%w: lookup table placement %d", ErrPlacementUnsupported, pol.LookupPlacement)
		}
		if isDense(src.Type) && pol.LookupQuant == backend.QUANT_Q_8_0 && caps.QuantizeQ8_0 &&
			src.Cols > 0 && src.Cols%32 == 0 && FormatBytes(src.Type, src.Elems, src.Cols) >= pol.LookupMinBytes {
			return WeightFormat{Type: backend.QUANT_Q_8_0}, nil
		}
		return WeightFormat{Type: src.Type}, nil
	case ClassSmall:
		return WeightFormat{Type: backend.QUANT_FP_32}, nil
	}
	return WeightFormat{}, fmt.Errorf("weight format: unknown class %d", int(class))
}

// QuantFromGGML maps the tensor type number of a GGUF file (the safetensors reader of this repo uses the same numbers: 0 f32, 1 f16,
// 30 bf16) to the QuantType of the device formats; ok is false for a type the device formats do not cover.
func QuantFromGGML(t uint32) (backend.QuantType, bool) {
	switch t {
	case 0:
		return backend.QUANT_FP_32, true
	case 1:
		return backend.QUANT_FP_16, true
	case 2:
		return backend.QUANT_Q_4_0, true
	case 3:
		return backend.QUANT_Q_4_1, true
	case 8:
		return backend.QUANT_Q_8_0, true
	case 12:
		return backend.QUANT_Q_4_K, true
	case 13:
		return backend.QUANT_Q_5_K, true
	case 14:
		return backend.QUANT_Q_6_K, true
	case 30:
		return backend.QUANT_BF_16, true
	case 142:
		return backend.QUANT_PQ_2_0, true
	}
	return 0, false
}

// FormattedWeight is a ClassMatMul weight together with its device format. It satisfies backend.DevicePtr so it can sit in the
// weight structs of the model families; only a matmul recorder unwraps it (UnwrapWeight) -- a kernel must never be handed the
// wrapper itself.
type FormattedWeight struct {
	backend.DevicePtr
	Format backend.QuantType
}

// UnwrapWeight returns the device buffer of a weight and its format. A plain device pointer is float32.
func UnwrapWeight(w backend.DevicePtr) (backend.DevicePtr, backend.QuantType) {
	if fw, ok := w.(FormattedWeight); ok {
		return fw.DevicePtr, fw.Format
	}
	if fw, ok := w.(*FormattedWeight); ok && fw != nil {
		return fw.DevicePtr, fw.Format
	}
	return w, backend.QUANT_FP_32
}

// EstimateCaps are the capabilities the size estimate assumes: a GPU platform with fused kernels for every block format, a half-precision
// GEMM and the Q8_0 quantiser. The estimate runs before any device exists (the VRAM budget decides what to load), so it cannot ask an engine;
// the CPU platform keeps host memory and is not budgeted.
var EstimateCaps = FormatCaps{
	NativeMatMul: func(qt backend.QuantType, k int) bool {
		be, _, ok := backend.QuantBlock(qt)
		return ok && be > 1 && k%be == 0
	},
	HalfMatMul:   true,
	QuantizeQ8_0: true,
}

// EstimateTensorBytes is the device memory of one checkpoint tensor under the rule: name and shape decide the class (fewer than two
// dimensions: ClassSmall; a name with "embed" / "embd": ClassLookup; everything else ClassMatMul), typ is the file's tensor type number and
// rowMajor says whether the shape is listed outermost first (safetensors) or innermost first (GGUF). fileBytes is returned for a type the
// device formats do not cover.
func EstimateTensorBytes(name string, typ uint32, shape []uint64, rowMajor bool, fileBytes int64) int64 {
	src, ok := QuantFromGGML(typ)
	if !ok {
		return fileBytes
	}
	var elems int64 = 1
	for _, d := range shape {
		elems *= intconv.To[int64](d)
	}
	cols := ColsOfGGUF(shape)
	if rowMajor {
		cols = ColsOfRowMajor(shape)
	}
	class := ClassMatMul
	switch {
	case len(shape) < 2:
		class = ClassSmall
	case containsAny(name, "embed", "embd"):
		class = ClassLookup
	}
	f, err := DecideWeightFormat(class, WeightSource{Type: src, Elems: elems, Cols: cols}, EstimateCaps, DefaultFormatPolicy)
	if err != nil {
		return fileBytes
	}
	return f.Bytes(elems, cols)
}

func containsAny(s string, subs ...string) bool {
	for _, sub := range subs {
		for i := 0; i+len(sub) <= len(s); i++ {
			if s[i:i+len(sub)] == sub {
				return true
			}
		}
	}
	return false
}
