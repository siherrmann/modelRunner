package llm

import (
	"encoding/binary"
	"fmt"
	"strings"
	"sync/atomic"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// weightQuant.go: in which format the weights of a model live, one rule for every architecture and every weight that is multiplied or looked up
// (projections, token embedding, output layer, routed experts):
//
//  1. A weight keeps the format it is stored in. One that no kernel reads becomes Q8_0.
//  2. RunnerOptions.WeightQuant names a smaller format. Every weight that gets smaller by it is converted when it is loaded, whatever format it is
//     stored in; nothing ever gets larger. Rows that are no whole blocks of the format take the next larger one that they fit.
//  3. Norms, biases, routers, convolutions and other small tables stay fp32.
//
// Routed experts have more formats of their own (expertsFormat.go), and move to smaller ones by themselves if memory is short.

// weightFormatNames are the names of tensor types.
var weightFormatNames = map[uint32]string{
	0: "FP32", 1: "FP16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 30: "BF16", 39: "MXFP4",
	142: "PQ2_0", formats.GGML_TYPE_P5_1: "P5_1", formats.TYPE_FP_8_B: "FP8", expertTierType: "T3_2/P5_1",
}

// weightQuantTypes are the formats weights can be converted to on request, the smallest one first.
var weightQuantTypes = []uint32{12, 3, 14, 8}

// weightEncoders pack fp32 values (whole blocks) into the formats weights are converted to.
var weightEncoders = map[uint32]func(values []float32, dst []byte) error{
	0: func(values []float32, dst []byte) error { copy(dst, sliceAsBytes(values)); return nil },
	1: func(values []float32, dst []byte) error {
		for i, v := range values {
			binary.LittleEndian.PutUint16(dst[2*i:], formats.Float32ToFloat16(v))
		}
		return nil
	},
	3: formats.QuantizeF32ToQ4_1Blocks,
	8: func(values []float32, dst []byte) error {
		return formats.QuantizeF32ToQ8_0Bytes(sliceAsBytes(values), dst)
	},
	12: func(values []float32, dst []byte) error {
		return formats.QuantizeF32ToQ4_KBytes(sliceAsBytes(values), dst)
	},
	14: func(values []float32, dst []byte) error { formats.QuantizeQ6_K(values, dst); return nil },
}

// weightQuant is a parsed RunnerOptions.WeightQuant. The zero value keeps the formats of the checkpoint.
type weightQuant struct {
	name   string
	types  []uint32 // what weights are converted to: the format asked for, then the larger ones for rows it does not fit
	native bool     // nothing is converted, not even experts for which memory is short
}

// parseWeightQuant reads RunnerOptions.WeightQuant.
func parseWeightQuant(name string) (weightQuant, error) {
	switch name {
	case "":
		return weightQuant{}, nil
	case "native":
		return weightQuant{name: name, native: true}, nil
	}
	known := []string{"native"}
	for i, typ := range weightQuantTypes {
		format := strings.ToLower(weightFormatNames[typ])
		if format == name {
			return weightQuant{name: name, types: weightQuantTypes[i:]}, nil
		}
		known = append(known, format)
	}
	return weightQuant{}, fmt.Errorf("unknown weight format %q, known are %s", name, strings.Join(known, ", "))
}

// smaller is the format for a weight that has rows of cols values and takes density bytes per value in the format typ: the first one of q that has
// kernels, fits the rows and is smaller, else typ.
func (q weightQuant) smaller(typ uint32, density float64, cols int, kernels func(typ uint32) bool) uint32 {
	for _, to := range q.types {
		quant, _ := ggmlGEMMQuant(to)
		elems, bytes, _ := backend.QuantBlock(quant)
		if kernels(to) && cols > 0 && cols%elems == 0 && float64(bytes)/float64(elems) < density {
			return to
		}
	}
	return typ
}

// deviceWeight is the format of a weight on the device.
type deviceWeight struct {
	typ   uint32 // tensor type
	quant backend.QuantType
	bytes int64
}

// newDeviceWeight is n values in the format typ, one the kernels read.
func newDeviceWeight(typ uint32, n int) deviceWeight {
	quant, _ := ggmlGEMMQuant(typ)
	elems, bytes, _ := backend.QuantBlock(quant)
	return deviceWeight{typ, quant, int64((n+elems-1)/elems) * int64(bytes)}
}

// weight is how a stored weight with rows of cols values is kept.
func (q weightQuant) weight(info formats.TensorInfo, cols int) deviceWeight {
	quant, native := ggmlGEMMQuant(info.Type)
	if !native {
		n := tensorElems(info)
		if cols <= 0 || cols%32 != 0 {
			return newDeviceWeight(0, n)
		}
		return q.values(n, cols)
	}
	elems, bytes, _ := backend.QuantBlock(quant)
	typ := q.smaller(info.Type, float64(bytes)/float64(elems), cols, isGEMMType)
	if typ == info.Type {
		return deviceWeight{typ, quant, int64(len(info.Data))}
	}
	return newDeviceWeight(typ, len(info.Data)/bytes*elems)
}

// values is how a weight of n values in rows of cols is kept that is computed when it is loaded, or that no kernel reads as it is stored.
func (q weightQuant) values(n, cols int) deviceWeight {
	return newDeviceWeight(q.smaller(8, 34.0/32, cols, isGEMMType), n)
}

// isGEMMType reports whether the matrix kernels read a tensor type.
func isGEMMType(typ uint32) bool {
	_, ok := ggmlGEMMQuant(typ)
	return ok
}

// encodeWeights writes values to dst in the format to.
func encodeWeights(values []float32, to uint32, dst []byte) error {
	encode := weightEncoders[to]
	if encode == nil {
		return fmt.Errorf("weights cannot be converted to tensor type %d", to)
	}
	return encode(values, dst)
}

// convertWeights writes n values stored as type from to dst as type to.
func convertWeights(from uint32, src []byte, to uint32, dst []byte, n int) error {
	if from == to {
		copy(dst, src)
		return nil
	}
	if weightEncoders[to] == nil {
		return fmt.Errorf("weights cannot be converted to tensor type %d", to)
	}
	values := make([]float32, n)
	if err := formats.DequantizeTensor(formats.TensorInfo{Type: from, Data: src}, sliceAsBytes(values)); err != nil {
		return err
	}
	return encodeWeights(values, to, dst)
}

// weightChunk is about how many values convertTensor converts at a time.
const weightChunk = 1 << 16

// convertTensor writes a tensor with rows of cols values to dst as type to, on all processors.
func convertTensor(info formats.TensorInfo, cols int, to uint32, dst []byte) error {
	n := tensorElems(info)
	if cols <= 0 || n%cols != 0 {
		cols = n // one row
	}
	if n == 0 {
		return nil
	}
	rows := n / cols
	if info.Type == to || len(info.Data)%rows != 0 || len(dst)%rows != 0 {
		return convertWeights(info.Type, info.Data, to, dst, n)
	}
	src, out, step := len(info.Data)/rows, len(dst)/rows, max(1, weightChunk/cols)
	var failed atomic.Pointer[error]
	formats.ParallelRanges((rows+step-1)/step, func(lo, hi int) {
		for c := lo; c < hi && failed.Load() == nil; c++ {
			first, last := c*step, min(rows, (c+1)*step)
			if err := convertWeights(info.Type, info.Data[first*src:last*src], to, dst[first*out:last*out], (last-first)*cols); err != nil {
				failed.Store(&err)
			}
		}
	})
	if err := failed.Load(); err != nil {
		return fmt.Errorf("converting %s to %s: %w", info.Name, weightFormatNames[to], *err)
	}
	return nil
}

// rowWidth is how many values a row of a stored matrix has, 0 if its shape is unknown: GGUF names the row width first, safetensors last.
func rowWidth(ex formats.LayerWeightExtractor, info formats.TensorInfo) int {
	switch {
	case len(info.Dims) == 0:
		return 0
	case isSafetensorsExtractor(ex):
		return intconv.To[int](info.Dims[len(info.Dims)-1])
	}
	return intconv.To[int](info.Dims[0])
}

// keptWeight is how the matrix info with the given data is kept, and its row width. floatBytes is its size in fp32, for a checkpoint that does not say
// its shape.
func keptWeight(ex formats.LayerWeightExtractor, quant weightQuant, info formats.TensorInfo, data []byte, floatBytes int64) (formats.TensorInfo, int, deviceWeight) {
	info.Data = data
	cols := rowWidth(ex, info)
	if len(info.Dims) == 0 {
		info.Dims = []uint64{intconv.To[uint64](floatBytes / 4)}
	}
	return info, cols, quant.weight(info, cols)
}

// keepTensor is the token embedding or the output layer in the format in which it is kept on the device.
func keepTensor(ex formats.LayerWeightExtractor, quant weightQuant, info formats.TensorInfo) (formats.TensorInfo, backend.QuantType, error) {
	cols := rowWidth(ex, info)
	kept := quant.weight(info, cols)
	if kept.typ == info.Type {
		return info, kept.quant, nil
	}
	data := make([]byte, kept.bytes)
	if err := convertTensor(info, cols, kept.typ, data); err != nil {
		return info, 0, err
	}
	info.Data, info.Type = data, kept.typ
	return info, kept.quant, nil
}
