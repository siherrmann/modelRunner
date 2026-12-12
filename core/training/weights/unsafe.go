package weights

import "unsafe"

// unsafeBytes views a float32 slice as bytes, the form the dequantizers write.
func unsafeBytes(f []float32) []byte {
	if len(f) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&f[0])), len(f)*4)
}
