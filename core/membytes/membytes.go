// Package membytes views Go values as their raw bytes, for copies to and from a device.
package membytes

import "unsafe"

// Of returns the memory of s as bytes. The view shares the memory of s; T must hold no pointers.
func Of[T any](s []T) []byte {
	if len(s) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), len(s)*int(unsafe.Sizeof(s[0]))) // #nosec G103 -- the view covers exactly the elements of s
}

// OfValue returns the memory of *v as bytes. T must hold no pointers.
func OfValue[T any](v *T) []byte {
	return unsafe.Slice((*byte)(unsafe.Pointer(v)), unsafe.Sizeof(*v)) // #nosec G103 -- the view covers exactly *v
}
