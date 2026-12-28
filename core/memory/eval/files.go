package eval

import (
	"os"
	"path/filepath"
	"sort"
)

// ReadFiles reads text files.
func ReadFiles(paths []string) []string {
	var out []string
	for _, p := range paths {
		if b, err := os.ReadFile(p); err == nil { // #nosec G304 -- the evaluation reads the repository and files the user names
			out = append(out, string(b))
		}
	}
	return out
}

// Glob returns sorted matches.
func Glob(pat string) []string {
	m, _ := filepath.Glob(pat)
	sort.Strings(m)
	return m
}
