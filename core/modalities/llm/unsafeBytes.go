package llm

import (
	"github.com/siherrmann/gpuer/core/membytes"
)

// TODO: add comment
func asBytes[T any](v *T) []byte {
	return membytes.OfValue(v)
}

// TODO: add comment
func sliceAsBytes[T any](s []T) []byte {
	return membytes.Of(s)
}
