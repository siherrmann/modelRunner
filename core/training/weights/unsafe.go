package weights

import (
	"github.com/siherrmann/modelrunner/core/membytes"
)

// unsafeBytes views a float32 slice as bytes, the form the dequantizers write.
func unsafeBytes(f []float32) []byte {
	return membytes.Of(f)
}
