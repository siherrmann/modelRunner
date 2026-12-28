package formats

import (
	"encoding/binary"
	"fmt"
	"math"
	"unsafe"

	"github.com/siherrmann/modelrunner/core/intconv"
)

// TODO: add comment
func Float16ToFloat32(val uint16) float32 {
	sign := uint32(val&0x8000) << 16
	exponent := uint32(val&0x7c00) >> 10
	mantissa := uint32(val&0x03ff) << 13

	var outBits uint32
	switch exponent {
	case 0:
		if mantissa != 0 {
			for (mantissa & 0x00800000) == 0 {
				mantissa <<= 1
				exponent--
			}
			newExponent := 127 - 15 + exponent + 1
			outBits = sign | (newExponent << 23) | (mantissa & 0x007fffff)
		} else {
			outBits = sign
		}
	case 0x1f:
		outBits = sign | 0x7f800000 | mantissa
	default:
		newExponent := exponent + (127 - 15)
		outBits = sign | (newExponent << 23) | mantissa
	}
	return math.Float32frombits(outBits)
}

// TODO: add comment
func BF16ToFloat32(val uint16) float32 {
	bits := uint32(val) << 16
	return math.Float32frombits(bits)
}

// TODO: add comment
func DequantizeQ4_0ToF32Bytes(src []byte, dst []byte) error {
	if len(src)%18 != 0 {
		return fmt.Errorf("Q4_0 source size (%d) must be a multiple of 18 bytes", len(src))
	}
	numBlocks := len(src) / 18
	requiredSize := numBlocks * 32 * 4
	if len(dst) < requiredSize {
		return fmt.Errorf("destination slice size (%d) too small, need at least %d bytes", len(dst), requiredSize)
	}

	for i := 0; i < numBlocks; i++ {
		off := i * 18
		dVal := binary.LittleEndian.Uint16(src[off : off+2])
		scale := Float16ToFloat32(dVal)
		qs := src[off+2 : off+18]

		blockOffset := i * 32 * 4
		for j := 0; j < 16; j++ {
			b := qs[j]
			q0 := float32(int32(b&0x0F) - 8)
			q1 := float32(int32(b>>4) - 8)

			f0 := q0 * scale
			f1 := q1 * scale

			binary.LittleEndian.PutUint32(dst[blockOffset+j*4:], math.Float32bits(f0))
			binary.LittleEndian.PutUint32(dst[blockOffset+(j+16)*4:], math.Float32bits(f1))
		}
	}
	return nil
}

// TODO: add comment
func DequantizeQ4_1ToF32Bytes(src []byte, dst []byte) error {
	if len(src)%20 != 0 {
		return fmt.Errorf("Q4_1 source size (%d) must be a multiple of 20 bytes", len(src))
	}
	numBlocks := len(src) / 20
	requiredSize := numBlocks * 32 * 4
	if len(dst) < requiredSize {
		return fmt.Errorf("destination slice size (%d) too small, need at least %d bytes", len(dst), requiredSize)
	}

	for i := 0; i < numBlocks; i++ {
		off := i * 20
		dVal := binary.LittleEndian.Uint16(src[off : off+2])
		mVal := binary.LittleEndian.Uint16(src[off+2 : off+4])
		scale := Float16ToFloat32(dVal)
		min := Float16ToFloat32(mVal)
		qs := src[off+4 : off+20]

		blockOffset := i * 32 * 4
		for j := 0; j < 16; j++ {
			b := qs[j]
			q0 := float32(b & 0x0F)
			q1 := float32(b >> 4)

			f0 := q0*scale + min
			f1 := q1*scale + min

			binary.LittleEndian.PutUint32(dst[blockOffset+j*4:], math.Float32bits(f0))
			binary.LittleEndian.PutUint32(dst[blockOffset+(j+16)*4:], math.Float32bits(f1))
		}
	}
	return nil
}

// TODO: add comment
func DequantizeQ8_0ToF32Bytes(src []byte, dst []byte) error {
	if len(src)%34 != 0 {
		return fmt.Errorf("Q8_0 source size (%d) must be a multiple of 34 bytes", len(src))
	}
	numBlocks := len(src) / 34
	requiredSize := numBlocks * 32 * 4
	if len(dst) < requiredSize {
		return fmt.Errorf("destination slice size (%d) too small, need at least %d bytes", len(dst), requiredSize)
	}

	for i := 0; i < numBlocks; i++ {
		off := i * 34
		dVal := binary.LittleEndian.Uint16(src[off : off+2])
		scale := Float16ToFloat32(dVal)
		qs := src[off+2 : off+34]

		blockOffset := i * 32 * 4
		for j := 0; j < 32; j++ {
			q := float32(intconv.Wrap[int8](qs[j]))
			f := q * scale
			binary.LittleEndian.PutUint32(dst[blockOffset+j*4:], math.Float32bits(f))
		}
	}
	return nil
}

// TODO: add comment
func DequantizeF16ToF32Bytes(src []byte, dst []byte) error {
	if len(src)%2 != 0 {
		return fmt.Errorf("F16 source size (%d) must be a multiple of 2 bytes", len(src))
	}
	numElements := len(src) / 2
	requiredSize := numElements * 4
	if len(dst) < requiredSize {
		return fmt.Errorf("destination slice size (%d) too small, need at least %d bytes", len(dst), requiredSize)
	}

	for i := 0; i < numElements; i++ {
		val := binary.LittleEndian.Uint16(src[i*2 : i*2+2])
		f := Float16ToFloat32(val)
		binary.LittleEndian.PutUint32(dst[i*4:], math.Float32bits(f))
	}
	return nil
}

// TODO: add comment
func DequantizeBF16ToF32Bytes(src []byte, dst []byte) error {
	if len(src)%2 != 0 {
		return fmt.Errorf("BF16 source size (%d) must be a multiple of 2 bytes", len(src))
	}
	numElements := len(src) / 2
	requiredSize := numElements * 4
	if len(dst) < requiredSize {
		return fmt.Errorf("destination slice size (%d) too small, need at least %d bytes", len(dst), requiredSize)
	}

	if numElements == 0 {
		return nil
	}

	srcPtr := (*uint16)(unsafe.Pointer(&src[0])) // #nosec G103 -- the lengths of src and dst are checked above
	dstPtr := (*uint32)(unsafe.Pointer(&dst[0])) // #nosec G103 -- the lengths of src and dst are checked above

	srcSlice := unsafe.Slice(srcPtr, numElements) // #nosec G103 -- the lengths of src and dst are checked above
	dstSlice := unsafe.Slice(dstPtr, numElements) // #nosec G103 -- the lengths of src and dst are checked above

	ParallelRanges(numElements, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			dstSlice[i] = uint32(srcSlice[i]) << 16
		}
	})
	return nil
}

// TODO: add comment
func DequantizeF64ToF32Bytes(src []byte, dst []byte) error {
	if len(src)%8 != 0 {
		return fmt.Errorf("F64 source size (%d) must be a multiple of 8 bytes", len(src))
	}
	numElements := len(src) / 8
	requiredSize := numElements * 4
	if len(dst) < requiredSize {
		return fmt.Errorf("destination slice size (%d) too small, need at least %d bytes", len(dst), requiredSize)
	}

	for i := 0; i < numElements; i++ {
		bits := binary.LittleEndian.Uint64(src[i*8 : i*8+8])
		f64 := math.Float64frombits(bits)
		binary.LittleEndian.PutUint32(dst[i*4:], math.Float32bits(float32(f64)))
	}
	return nil
}

// TODO: add comment
func DequantizeI8ToF32Bytes(src []byte, dst []byte) error {
	numElements := len(src)
	requiredSize := numElements * 4
	if len(dst) < requiredSize {
		return fmt.Errorf("destination slice size (%d) too small, need at least %d bytes", len(dst), requiredSize)
	}

	for i := 0; i < numElements; i++ {
		f := float32(intconv.Wrap[int8](src[i]))
		binary.LittleEndian.PutUint32(dst[i*4:], math.Float32bits(f))
	}
	return nil
}

// TODO: add comment
func DequantizeI16ToF32Bytes(src []byte, dst []byte) error {
	if len(src)%2 != 0 {
		return fmt.Errorf("I16 source size (%d) must be a multiple of 2 bytes", len(src))
	}
	numElements := len(src) / 2
	requiredSize := numElements * 4
	if len(dst) < requiredSize {
		return fmt.Errorf("destination slice size (%d) too small, need at least %d bytes", len(dst), requiredSize)
	}

	for i := 0; i < numElements; i++ {
		val := int16(binary.LittleEndian.Uint16(src[i*2 : i*2+2]))
		binary.LittleEndian.PutUint32(dst[i*4:], math.Float32bits(float32(val)))
	}
	return nil
}

// TODO: add comment
func DequantizeI32ToF32Bytes(src []byte, dst []byte) error {
	if len(src)%4 != 0 {
		return fmt.Errorf("I32 source size (%d) must be a multiple of 4 bytes", len(src))
	}
	numElements := len(src) / 4
	requiredSize := numElements * 4
	if len(dst) < requiredSize {
		return fmt.Errorf("destination slice size (%d) too small, need at least %d bytes", len(dst), requiredSize)
	}

	for i := 0; i < numElements; i++ {
		val := int32(binary.LittleEndian.Uint32(src[i*4 : i*4+4]))
		binary.LittleEndian.PutUint32(dst[i*4:], math.Float32bits(float32(val)))
	}
	return nil
}

// TODO: add comment
func DequantizeI64ToF32Bytes(src []byte, dst []byte) error {
	if len(src)%8 != 0 {
		return fmt.Errorf("I64 source size (%d) must be a multiple of 8 bytes", len(src))
	}
	numElements := len(src) / 8
	requiredSize := numElements * 4
	if len(dst) < requiredSize {
		return fmt.Errorf("destination slice size (%d) too small, need at least %d bytes", len(dst), requiredSize)
	}

	for i := 0; i < numElements; i++ {
		val := int64(binary.LittleEndian.Uint64(src[i*8 : i*8+8]))
		binary.LittleEndian.PutUint32(dst[i*4:], math.Float32bits(float32(val)))
	}
	return nil
}

// TODO: add comment
func DequantizeQ4_KToF32Bytes(src []byte, dst []byte) error {
	if len(src)%144 != 0 {
		return fmt.Errorf("Q4_K source size (%d) must be a multiple of 144 bytes", len(src))
	}
	numBlocks := len(src) / 144
	requiredSize := numBlocks * 256 * 4
	if len(dst) < requiredSize {
		return fmt.Errorf("destination slice size (%d) too small, need at least %d bytes", len(dst), requiredSize)
	}

	for i := 0; i < numBlocks; i++ {
		off := i * 144
		dVal := binary.LittleEndian.Uint16(src[off : off+2])
		dminVal := binary.LittleEndian.Uint16(src[off+2 : off+4])
		d := Float16ToFloat32(dVal)
		dmin := Float16ToFloat32(dminVal)

		scales := src[off+4 : off+16]
		qs := src[off+16 : off+144]

		getScaleMin := func(is int) (uint8, uint8) {
			if is < 4 {
				return scales[is] & 0x3F, scales[is+4] & 0x3F
			}
			d8 := (scales[is+4] & 0x0F) | ((scales[is-4] >> 6) << 4)
			m8 := (scales[is+4] >> 4) | ((scales[is] >> 6) << 4)
			return d8, m8
		}

		blockOffset := i * 256 * 4
		for b := 0; b < 4; b++ {
			dSc0, mSc0 := getScaleMin(2 * b)
			dSc1, mSc1 := getScaleMin(2*b + 1)
			sc0 := d * float32(dSc0)
			m0 := dmin * float32(mSc0)
			sc1 := d * float32(dSc1)
			m1 := dmin * float32(mSc1)

			for l := 0; l < 32; l++ {
				qByte := qs[b*32+l]
				p0 := b*64 + l
				p1 := b*64 + 32 + l

				f0 := float32(qByte&0x0F)*sc0 - m0
				f1 := float32(qByte>>4)*sc1 - m1

				binary.LittleEndian.PutUint32(dst[blockOffset+p0*4:], math.Float32bits(f0))
				binary.LittleEndian.PutUint32(dst[blockOffset+p1*4:], math.Float32bits(f1))
			}
		}
	}
	return nil
}

// TODO: add comment
func DequantizeQ6_KToF32Bytes(src []byte, dst []byte) error {
	if len(src)%210 != 0 {
		return fmt.Errorf("Q6_K source size (%d) must be a multiple of 210 bytes", len(src))
	}
	numBlocks := len(src) / 210
	requiredSize := numBlocks * 256 * 4
	if len(dst) < requiredSize {
		return fmt.Errorf("destination slice size (%d) too small, need at least %d bytes", len(dst), requiredSize)
	}

	for i := 0; i < numBlocks; i++ {
		off := i * 210
		ql := src[off : off+128]
		qh := src[off+128 : off+192]
		scales := src[off+192 : off+208]
		dVal := binary.LittleEndian.Uint16(src[off+208 : off+210])
		d := Float16ToFloat32(dVal)

		blockOffset := i * 256 * 4
		for n := 0; n < 256; n += 128 {
			ql_off := n / 2
			qh_off := n / 4
			sc_off := n / 16

			for l := 0; l < 32; l++ {
				is := sc_off + l/16
				q1 := intconv.Wrap[int8]((ql[ql_off+l]&0x0F)|(((qh[qh_off+l]>>0)&3)<<4)) - 32
				q2 := intconv.Wrap[int8]((ql[ql_off+l+32]&0x0F)|(((qh[qh_off+l]>>2)&3)<<4)) - 32
				q3 := intconv.Wrap[int8]((ql[ql_off+l]>>4)|(((qh[qh_off+l]>>4)&3)<<4)) - 32
				q4 := intconv.Wrap[int8]((ql[ql_off+l+32]>>4)|(((qh[qh_off+l]>>6)&3)<<4)) - 32

				f1 := d * float32(intconv.Wrap[int8](scales[is+0])) * float32(q1)
				f2 := d * float32(intconv.Wrap[int8](scales[is+2])) * float32(q2)
				f3 := d * float32(intconv.Wrap[int8](scales[is+4])) * float32(q3)
				f4 := d * float32(intconv.Wrap[int8](scales[is+6])) * float32(q4)

				binary.LittleEndian.PutUint32(dst[blockOffset+(n+l)*4:], math.Float32bits(f1))
				binary.LittleEndian.PutUint32(dst[blockOffset+(n+l+32)*4:], math.Float32bits(f2))
				binary.LittleEndian.PutUint32(dst[blockOffset+(n+l+64)*4:], math.Float32bits(f3))
				binary.LittleEndian.PutUint32(dst[blockOffset+(n+l+96)*4:], math.Float32bits(f4))
			}
		}
	}
	return nil
}

// TODO: add comment
func DequantizeQ5_0ToF32Bytes(src []byte, dst []byte) error {
	if len(src)%22 != 0 {
		return fmt.Errorf("Q5_0 source size (%d) must be a multiple of 22 bytes", len(src))
	}
	numBlocks := len(src) / 22
	requiredSize := numBlocks * 32 * 4
	if len(dst) < requiredSize {
		return fmt.Errorf("destination slice size (%d) too small, need at least %d bytes", len(dst), requiredSize)
	}

	for i := 0; i < numBlocks; i++ {
		off := i * 22
		dVal := binary.LittleEndian.Uint16(src[off : off+2])
		scale := Float16ToFloat32(dVal)
		qh := binary.LittleEndian.Uint32(src[off+2 : off+6])
		qs := src[off+6 : off+22]

		blockOffset := i * 32 * 4
		for j := 0; j < 16; j++ {
			b := qs[j]
			vh0 := byte((qh >> j) & 1)
			vh1 := byte((qh >> (j + 16)) & 1)

			q0 := float32(int32((b&0x0F)|(vh0<<4)) - 16)
			q1 := float32(int32((b>>4)|(vh1<<4)) - 16)

			f0 := q0 * scale
			f1 := q1 * scale

			binary.LittleEndian.PutUint32(dst[blockOffset+j*4:], math.Float32bits(f0))
			binary.LittleEndian.PutUint32(dst[blockOffset+(j+16)*4:], math.Float32bits(f1))
		}
	}
	return nil
}

// DequantizeQ5_1ToF32Bytes decodes ggml Q5_1 blocks (24 bytes: fp16 scale, fp16 minimum, 32 fifth bits, 32 low nibbles) to fp32.
func DequantizeQ5_1ToF32Bytes(src []byte, dst []byte) error {
	const blockBytes = 24
	if len(src)%blockBytes != 0 {
		return fmt.Errorf("Q5_1 source size (%d) must be a multiple of %d bytes", len(src), blockBytes)
	}
	numBlocks := len(src) / blockBytes
	if need := numBlocks * 32 * 4; len(dst) < need {
		return fmt.Errorf("destination slice size (%d) too small, need at least %d bytes", len(dst), need)
	}
	for i := 0; i < numBlocks; i++ {
		blk, out := src[i*blockBytes:(i+1)*blockBytes], dst[i*32*4:]
		scale := Float16ToFloat32(binary.LittleEndian.Uint16(blk))
		minimum := Float16ToFloat32(binary.LittleEndian.Uint16(blk[2:]))
		high := binary.LittleEndian.Uint32(blk[4:])
		for j := 0; j < 32; j++ {
			q := blk[8+j%16]
			if j >= 16 {
				q >>= 4
			}
			v := float32(uint32(q&0x0F) | (high>>j&1)<<4)
			binary.LittleEndian.PutUint32(out[j*4:], math.Float32bits(v*scale+minimum))
		}
	}
	return nil
}

// TODO: add comment
func QuantizeF32ToQ8_0Bytes(src []byte, dst []byte) error {
	if len(src)%4 != 0 {
		return fmt.Errorf("F32 source size (%d) must be a multiple of 4 bytes", len(src))
	}
	numElements := len(src) / 4
	numBlocks := (numElements + 31) / 32
	requiredSize := numBlocks * 34
	if len(dst) < requiredSize {
		return fmt.Errorf("destination slice size (%d) too small, need at least %d bytes", len(dst), requiredSize)
	}

	for b := 0; b < numBlocks; b++ {
		start := b * 32
		end := start + 32
		if end > numElements {
			end = numElements
		}
		absMax := float32(0)
		for i := start; i < end; i++ {
			v := math.Float32frombits(binary.LittleEndian.Uint32(src[i*4:]))
			if a := float32(math.Abs(float64(v))); a > absMax {
				absMax = a
			}
		}
		scale := absMax / 127.0
		invScale := float32(0)
		if scale != 0 {
			invScale = 1.0 / scale
		}

		dstOff := b * 34
		binary.LittleEndian.PutUint16(dst[dstOff:], float32ToFloat16(scale))
		for i := start; i < end; i++ {
			v := math.Float32frombits(binary.LittleEndian.Uint32(src[i*4:]))
			q := int32(math.Round(float64(v * invScale)))
			if q > 127 {
				q = 127
			} else if q < -127 {
				q = -127
			}
			dst[dstOff+2+(i-start)] = intconv.Wrap[byte](int8(q))
		}
	}
	return nil
}

// float32ToFloat16 converts a float32 Q8_0 scale to IEEE half precision.
// It delegates to Float32ToFloat16 (round-to-nearest-even, NaN preserved).
func float32ToFloat16(f float32) uint16 {
	return Float32ToFloat16(f)
}

// TODO: add comment
func Q8_0BytesForElemCount(numElements int) int64 {
	return int64((numElements+31)/32) * 34
}

// TODO: add comment
func RequantizeQ4_1ToQ8_0Bytes(src []byte, dst []byte) error {
	if len(src)%20 != 0 {
		return fmt.Errorf("Q4_1 source size (%d) must be a multiple of 20 bytes", len(src))
	}
	numElements := (len(src) / 20) * 32
	scratch := make([]byte, numElements*4)
	if err := DequantizeQ4_1ToF32Bytes(src, scratch); err != nil {
		return err
	}
	return QuantizeF32ToQ8_0Bytes(scratch, dst)
}

// TODO: add comment
func DequantizeTensor(tInfo TensorInfo, dst []byte) error {
	switch tInfo.Type {
	case 0:
		if len(tInfo.Data) != len(dst) {
			return fmt.Errorf("tensor %s size mismatch: expected %d bytes, got %d", tInfo.Name, len(dst), len(tInfo.Data))
		}
		copy(dst, tInfo.Data)
		return nil
	case 1:
		return DequantizeF16ToF32Bytes(tInfo.Data, dst)
	case 2:
		return DequantizeQ4_0ToF32Bytes(tInfo.Data, dst)
	case 3:
		return DequantizeQ4_1ToF32Bytes(tInfo.Data, dst)
	case 6:
		return DequantizeQ5_0ToF32Bytes(tInfo.Data, dst)
	case 7:
		return DequantizeQ5_1ToF32Bytes(tInfo.Data, dst)
	case 8:
		return DequantizeQ8_0ToF32Bytes(tInfo.Data, dst)
	case 12:
		return DequantizeQ4_KToF32Bytes(tInfo.Data, dst)
	case 13:
		return DequantizeQ5_KToF32Bytes(tInfo.Data, dst)
	case 14:
		return DequantizeQ6_KToF32Bytes(tInfo.Data, dst)
	case TYPE_FP_8_B:
		return DequantizeFP8BToF32Bytes(tInfo.Data, dst)
	case 142:
		return DequantizePQ2_0ToF32Bytes(tInfo.Data, dst)
	case 24, 40, 50:
		return DequantizeI8ToF32Bytes(tInfo.Data, dst)
	case 25, 41:
		return DequantizeI16ToF32Bytes(tInfo.Data, dst)
	case 26, 42:
		return DequantizeI32ToF32Bytes(tInfo.Data, dst)
	case 27:
		return DequantizeF64ToF32Bytes(tInfo.Data, dst)
	case 28, 43:
		return DequantizeI64ToF32Bytes(tInfo.Data, dst)
	case 30:
		return DequantizeBF16ToF32Bytes(tInfo.Data, dst)
	case 39:
		return DequantizeMXFP4ToF32Bytes(tInfo.Data, dst)
	case GGML_TYPE_U27_1, GGML_TYPE_U81_1:
		return DequantizeUToF32Bytes(tInfo.Type, tInfo.Data, dst)
	case GGML_TYPE_T3_2:
		return DequantizeT3_2ToF32Bytes(tInfo.Data, dst)
	case GGML_TYPE_P5_1:
		return DequantizeP5_1ToF32Bytes(tInfo.Data, dst)
	default:
		return fmt.Errorf("unsupported quantization type %d for tensor %s", tInfo.Type, tInfo.Name)
	}
}

// TODO: add comment
func DequantizePQ2_0ToF32Bytes(src []byte, dst []byte) error {
	if len(src)%34 != 0 {
		return fmt.Errorf("PQ2_0 source size (%d) must be a multiple of 34 bytes", len(src))
	}
	numBlocks := len(src) / 34
	requiredSize := numBlocks * 128 * 4
	if len(dst) < requiredSize {
		return fmt.Errorf("destination slice size (%d) too small, need at least %d bytes", len(dst), requiredSize)
	}
	for i := 0; i < numBlocks; i++ {
		off := i * 34
		scale := Float16ToFloat32(binary.LittleEndian.Uint16(src[off : off+2]))
		qs := src[off+2 : off+34]
		blockOffset := i * 128 * 4
		for j := 0; j < 128; j++ {
			code := int(qs[j/4]>>(uint(j%4)*2)) & 3
			binary.LittleEndian.PutUint32(dst[blockOffset+j*4:], math.Float32bits(float32(code-1)*scale))
		}
	}
	return nil
}

// TODO: add comment
func Q4_KBytesForElemCount(n int) int64 {
	return int64(n/256) * 144
}

// TODO: add comment
func QuantizeF32ToQ4_KBytes(src []byte, dst []byte) error {
	if len(src)%4 != 0 {
		return fmt.Errorf("Q4_K source size (%d) is not a whole number of float32 values", len(src))
	}
	n := len(src) / 4
	if n%256 != 0 {
		return fmt.Errorf("Q4_K needs a multiple of 256 values, got %d", n)
	}
	numBlocks := n / 256
	if int64(len(dst)) < int64(numBlocks)*144 {
		return fmt.Errorf("destination slice size (%d) too small, need %d bytes", len(dst), numBlocks*144)
	}

	ParallelRanges(numBlocks, func(lo, hi int) { // the blocks are independent
		var vals [256]float32
		var scale, min [8]float32
		var scaleQ, minQ [8]uint8

		for blk := lo; blk < hi; blk++ {
			base := blk * 256 * 4
			for i := 0; i < 256; i++ {
				vals[i] = math.Float32frombits(binary.LittleEndian.Uint32(src[base+i*4:]))
			}

			for g := 0; g < 8; g++ {
				low, high := vals[g*32], vals[g*32]
				for i := 1; i < 32; i++ {
					v := vals[g*32+i]
					if v < low {
						low = v
					}
					if v > high {
						high = v
					}
				}
				m := float32(0)
				if low < 0 {
					m = -low
				}
				s := (high + m) / 15
				if s < 0 {
					s = 0
				}
				scale[g], min[g] = bestFitQ4(vals[g*32:(g+1)*32], s, m)
			}

			var maxScale, maxMin float32
			for g := 0; g < 8; g++ {
				if scale[g] > maxScale {
					maxScale = scale[g]
				}
				if min[g] > maxMin {
					maxMin = min[g]
				}
			}
			d := maxScale / 63
			dmin := maxMin / 63
			dBits := Float32ToFloat16(d)
			dminBits := Float32ToFloat16(dmin)
			d = Float16ToFloat32(dBits)
			dmin = Float16ToFloat32(dminBits)

			for g := 0; g < 8; g++ {
				scaleQ[g] = quant6(scale[g], d)
				minQ[g] = quant6(min[g], dmin)
			}

			off := blk * 144
			binary.LittleEndian.PutUint16(dst[off:off+2], dBits)
			binary.LittleEndian.PutUint16(dst[off+2:off+4], dminBits)

			scales := dst[off+4 : off+16]
			for i := range scales {
				scales[i] = 0
			}
			for g := 0; g < 4; g++ {
				scales[g] = scaleQ[g] & 0x3F
				scales[g+4] = minQ[g] & 0x3F
			}
			for g := 4; g < 8; g++ {
				scales[g+4] = (scaleQ[g] & 0x0F) | ((minQ[g] & 0x0F) << 4)
				scales[g-4] |= (scaleQ[g] >> 4) << 6
				scales[g] |= (minQ[g] >> 4) << 6
			}

			qs := dst[off+16 : off+144]
			for b := 0; b < 4; b++ {
				s0, m0 := d*float32(scaleQ[2*b]), dmin*float32(minQ[2*b])
				s1, m1 := d*float32(scaleQ[2*b+1]), dmin*float32(minQ[2*b+1])
				for l := 0; l < 32; l++ {
					q0 := quant4(vals[b*64+l], s0, m0)
					q1 := quant4(vals[b*64+32+l], s1, m1)
					qs[b*32+l] = q0 | (q1 << 4)
				}
			}
		}
	})
	return nil
}

// TODO: add comment
func bestFitQ4(vals []float32, scale, min float32) (float32, float32) {
	if scale <= 0 {
		return scale, min
	}
	bestScale, bestMin := scale, min
	bestErr := fitErrQ4(vals, scale, min)
	for _, shrink := range [...]float32{0.98, 0.96, 0.94, 0.92, 0.90, 0.88, 0.85} {
		s := scale * shrink
		if e := fitErrQ4(vals, s, min); e < bestErr {
			bestErr, bestScale, bestMin = e, s, min
		}
	}
	return bestScale, bestMin
}

// TODO: add comment
func fitErrQ4(vals []float32, scale, min float32) float32 {
	var err float32
	for _, v := range vals {
		d := float32(quant4(v, scale, min))*scale - min - v
		err += d * d
	}
	return err
}

// TODO: add comment
func quant6(v, step float32) uint8 {
	if step <= 0 {
		return 0
	}
	q := int(v/step + 0.5)
	if q < 0 {
		q = 0
	}
	if q > 63 {
		q = 63
	}
	return uint8(q)
}

// TODO: add comment
func quant4(v, scale, min float32) uint8 {
	if scale <= 0 {
		return 0
	}
	q := int((v+min)/scale + 0.5)
	if q < 0 {
		q = 0
	}
	if q > 15 {
		q = 15
	}
	return uint8(q)
}
