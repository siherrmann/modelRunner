package main

import (
	"fmt"
	"os"
	"sort"

	"github.com/siherrmann/modelrunner/core/formats/gguf"
)

func main() {
	r, err := gguf.ParseFileWithDirectDisk(os.Args[1], true)
	if err != nil {
		panic(err)
	}
	defer r.Close()

	fmt.Println("=== METADATA ===")
	md := r.Metadata()
	keys := make([]string, 0, len(md))
	for k := range md {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		v := md[k].Value
		s := fmt.Sprintf("%v", v)
		if len(s) > 150 {
			s = s[:150] + "...(truncated)"
		}
		fmt.Printf("%s = %s\n", k, s)
	}

	fmt.Println("\n=== TENSORS ===")
	names := r.TensorNames()
	sort.Strings(names)
	tensors := r.Tensors()
	for _, n := range names {
		t := tensors[n]
		fmt.Printf("%-70s dims=%v type=%d\n", n, t.Dims, t.Type)
	}
	fmt.Printf("\ntotal tensors: %d\n", len(names))
}
