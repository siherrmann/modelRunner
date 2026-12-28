package main

import (
	"fmt"
	"os"
	"sort"
	"strings"

	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/intconv"
)

func main() {
	if len(os.Args) < 2 {
		fmt.Println("usage: quantprobe <model.gguf>")
		return
	}
	r, err := gguf.ParseFile(os.Args[1])
	if err != nil {
		fmt.Println("parse:", err)
		return
	}
	defer r.Close()
	type agg struct {
		n     int
		bytes int64
	}
	byType := map[uint32]*agg{}
	var total int64
	for _, ti := range r.Tensors() {
		a := byType[ti.Type]
		if a == nil {
			a = &agg{}
			byType[ti.Type] = a
		}
		n := int64(1)
		for _, d := range ti.Dims {
			n *= intconv.To[int64](d)
		}
		b := tensorBytes(ti.Type, n)
		a.n++
		a.bytes += b
		total += b
	}
	names := map[uint32]string{0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 30: "BF16"}

	type row struct {
		name  string
		t     uint32
		bytes int64
		dims  []uint64
	}
	var rows []row
	for nm, ti := range r.Tensors() {
		n := int64(1)
		for _, d := range ti.Dims {
			n *= intconv.To[int64](d)
		}
		b := tensorBytes(ti.Type, n)
		rows = append(rows, row{nm, ti.Type, b, ti.Dims})
	}
	sort.Slice(rows, func(i, j int) bool { return rows[i].bytes > rows[j].bytes })
	for _, k := range []string{
		"qwen3next.ssm.time_step_rank", "qwen3next.ssm.group_count", "qwen3next.ssm.state_size",
		"qwen3next.ssm.conv_kernel", "qwen3next.ssm.inner_size", "qwen3next.block_count",
		"general.architecture", "qwen3next.attention.head_count", "qwen3next.embedding_length",
	} {
		if v, ok := r.Metadata()[k]; ok {
			fmt.Printf("  meta %-40s = %v\n", k, v)
		}
	}
	for k, v := range r.Metadata() {
		if strings.Contains(k, "ssm") || strings.Contains(k, "linear") || strings.Contains(k, "expert") {
			fmt.Printf("  meta %-40s = %v\n", k, v)
		}
	}
	fmt.Println("largest tensors:")
	for i := 0; i < 6 && i < len(rows); i++ {
		nm := names[rows[i].t]
		if nm == "" {
			nm = fmt.Sprintf("t%d", rows[i].t)
		}
		fmt.Printf("  %-34s %-6s %8.3f GB  dims=%v\n", rows[i].name, nm, float64(rows[i].bytes)/1e9, rows[i].dims)
	}
	fmt.Println()
	keys := []uint32{}
	for k := range byType {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool { return byType[keys[i]].bytes > byType[keys[j]].bytes })
	fmt.Printf("%-8s %8s %12s %8s\n", "type", "tensors", "GB", "share")
	for _, k := range keys {
		nm := names[k]
		if nm == "" {
			nm = fmt.Sprintf("t%d", k)
		}
		fmt.Printf("%-8s %8d %12.3f %7.1f%%\n", nm, byType[k].n, float64(byType[k].bytes)/1e9, 100*float64(byType[k].bytes)/float64(total))
	}
	fmt.Printf("%-8s %8s %12.3f\n", "TOTAL", "", float64(total)/1e9)
}

// tensorBytes returns the on-disk size in bytes of n elements of a GGUF tensor type.
func tensorBytes(typ uint32, n int64) int64 {
	switch typ {
	case 0:
		return n * 4
	case 1, 30:
		return n * 2
	case 2:
		return n / 32 * 18
	case 3:
		return n / 32 * 20
	case 6:
		return n / 32 * 22
	case 7:
		return n / 32 * 24
	case 8:
		return n / 32 * 34
	case 10:
		return n / 256 * 84
	case 11:
		return n / 256 * 110
	case 12:
		return n / 256 * 144
	case 13:
		return n / 256 * 176
	case 14:
		return n / 256 * 210
	default:
		return n
	}
}
