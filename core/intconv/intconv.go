// Package intconv converts between integer types without silent overflow.
package intconv

import "fmt"

// Integer is every integer type.
type Integer interface {
	~int | ~int8 | ~int16 | ~int32 | ~int64 | ~uint | ~uint8 | ~uint16 | ~uint32 | ~uint64 | ~uintptr
}

// Try converts v to T and reports whether T can hold the value. It is for values from outside: files, configs, requests.
func Try[T, F Integer](v F) (T, bool) {
	t := T(v)
	return t, F(t) == v && (t < 0) == (v < 0)
}

// To converts v to T and panics when T cannot hold the value. It is for sizes, counts and offsets that were checked where they entered the program:
// a value that does not fit is a bug, and a truncated one would address the wrong memory.
func To[T, F Integer](v F) T {
	t, ok := Try[T](v)
	if !ok {
		panic(fmt.Sprintf("intconv: %d does not fit %T", v, t))
	}
	return t
}

// Wrap converts v to T modulo the width of T. It is for bit patterns, where dropping the high bits or reading the sign bit differently is meant:
// hashes, the bytes of a word, the two's complement form of a signed value.
func Wrap[T, F Integer](v F) T { return T(v) }
