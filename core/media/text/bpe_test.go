package text

import (
	"regexp"
	"sort"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestTrieNode_insert(t *testing.T) {
	t.Run("inserts a word byte by byte", func(t *testing.T) {
		root := &trieNode{}
		root.insert("<s>", 7)
		n := root
		for _, b := range []byte("<s>") {
			require.NotNil(t, n.children[b])
			n = n.children[b]
		}
		assert.True(t, n.hasToken)
		assert.Equal(t, int32(7), n.tokenID)
		assert.False(t, root.hasToken)
	})
	t.Run("shared prefix keeps both tokens", func(t *testing.T) {
		root := &trieNode{}
		root.insert("ab", 1)
		root.insert("abc", 2)
		n := root.children['a'].children['b']
		assert.True(t, n.hasToken)
		assert.Equal(t, int32(1), n.tokenID)
		assert.True(t, n.children['c'].hasToken)
		assert.Equal(t, int32(2), n.children['c'].tokenID)
	})
	t.Run("reinsert overwrites the id", func(t *testing.T) {
		root := &trieNode{}
		root.insert("x", 1)
		root.insert("x", 9)
		assert.Equal(t, int32(9), root.children['x'].tokenID)
	})
	t.Run("empty word marks the root", func(t *testing.T) {
		root := &trieNode{}
		root.insert("", 3)
		assert.True(t, root.hasToken)
		assert.Equal(t, int32(3), root.tokenID)
	})
}

func TestBpeHeap_push(t *testing.T) {
	t.Run("keeps the heap order", func(t *testing.T) {
		h := &bpeHeap{less: lessGPT2}
		for _, r := range []int{5, 3, 8, 1, 4} {
			h.push(heapItem{rank: r})
		}
		require.Len(t, h.data, 5)
		assert.Equal(t, 1, h.data[0].rank)
	})
	t.Run("first push into an empty heap", func(t *testing.T) {
		h := &bpeHeap{less: lessGPT2}
		h.push(heapItem{rank: 2})
		assert.Len(t, h.data, 1)
		assert.Equal(t, 2, h.data[0].rank)
	})
}

func TestBpeHeap_pop(t *testing.T) {
	t.Run("pops in ascending rank order", func(t *testing.T) {
		h := &bpeHeap{less: lessGPT2}
		for _, r := range []int{5, 3, 8, 1, 4, 9, 0} {
			h.push(heapItem{rank: r})
		}
		var got []int
		for len(h.data) > 0 {
			got = append(got, h.pop().rank)
		}
		assert.Equal(t, []int{0, 1, 3, 4, 5, 8, 9}, got)
	})
	t.Run("single element", func(t *testing.T) {
		h := &bpeHeap{less: lessGPT2}
		h.push(heapItem{rank: 4, id: 11})
		item := h.pop()
		assert.Equal(t, int32(11), item.id)
		assert.Empty(t, h.data)
	})
	t.Run("sentencepiece order pops the best score first", func(t *testing.T) {
		h := &bpeHeap{less: lessSentencePiece}
		h.push(heapItem{score: 1, left: 0})
		h.push(heapItem{score: 3, left: 1})
		h.push(heapItem{score: 2, left: 2})
		assert.Equal(t, float32(3), h.pop().score)
		assert.Equal(t, float32(2), h.pop().score)
		assert.Equal(t, float32(1), h.pop().score)
	})
}

func TestBpeHeap_up(t *testing.T) {
	t.Run("bubbles a small element to the root", func(t *testing.T) {
		h := &bpeHeap{less: lessGPT2, data: []heapItem{{rank: 1}, {rank: 2}, {rank: 3}, {rank: 0}}}
		h.up(3)
		assert.Equal(t, []int{0, 1, 3, 2}, []int{h.data[0].rank, h.data[1].rank, h.data[2].rank, h.data[3].rank})
	})
	t.Run("root index is a no-op", func(t *testing.T) {
		h := &bpeHeap{less: lessGPT2, data: []heapItem{{rank: 5}, {rank: 1}}}
		h.up(0)
		assert.Equal(t, 5, h.data[0].rank)
	})
	t.Run("already ordered stays", func(t *testing.T) {
		h := &bpeHeap{less: lessGPT2, data: []heapItem{{rank: 1}, {rank: 2}, {rank: 3}}}
		h.up(2)
		assert.Equal(t, []int{1, 2, 3}, []int{h.data[0].rank, h.data[1].rank, h.data[2].rank})
	})
}

func TestBpeHeap_down(t *testing.T) {
	t.Run("sifts a large root down", func(t *testing.T) {
		h := &bpeHeap{less: lessGPT2, data: []heapItem{{rank: 5}, {rank: 1}, {rank: 2}}}
		moved := h.down(0, 3)
		assert.True(t, moved)
		assert.Equal(t, []int{1, 5, 2}, []int{h.data[0].rank, h.data[1].rank, h.data[2].rank})
	})
	t.Run("picks the smaller child", func(t *testing.T) {
		h := &bpeHeap{less: lessGPT2, data: []heapItem{{rank: 5}, {rank: 3}, {rank: 1}}}
		h.down(0, 3)
		assert.Equal(t, 1, h.data[0].rank)
	})
	t.Run("ordered heap does not move", func(t *testing.T) {
		h := &bpeHeap{less: lessGPT2, data: []heapItem{{rank: 1}, {rank: 2}, {rank: 3}}}
		assert.False(t, h.down(0, 3))
	})
	t.Run("n limits the heap size", func(t *testing.T) {
		h := &bpeHeap{less: lessGPT2, data: []heapItem{{rank: 5}, {rank: 1}}}
		assert.False(t, h.down(0, 1))
		assert.Equal(t, 5, h.data[0].rank)
	})
}

func Test_lessSentencePiece(t *testing.T) {
	tests := []struct {
		name string
		a, b heapItem
		want bool
	}{
		{"higher score wins", heapItem{score: 2}, heapItem{score: 1}, true},
		{"lower score loses", heapItem{score: 1}, heapItem{score: 2}, false},
		{"tie goes to the leftmost", heapItem{score: 1, left: 0}, heapItem{score: 1, left: 3}, true},
		{"tie rightmost loses", heapItem{score: 1, left: 3}, heapItem{score: 1, left: 0}, false},
		{"identical is not less", heapItem{score: 1, left: 2}, heapItem{score: 1, left: 2}, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, lessSentencePiece(tt.a, tt.b))
		})
	}
}

func Test_lessGPT2(t *testing.T) {
	tests := []struct {
		name string
		a, b heapItem
		want bool
	}{
		{"lower rank wins", heapItem{rank: 1}, heapItem{rank: 2}, true},
		{"higher rank loses", heapItem{rank: 2}, heapItem{rank: 1}, false},
		{"tie goes to the leftmost", heapItem{rank: 1, left: 0}, heapItem{rank: 1, left: 3}, true},
		{"tie rightmost loses", heapItem{rank: 1, left: 3}, heapItem{rank: 1, left: 0}, false},
		{"identical is not less", heapItem{rank: 1, left: 2}, heapItem{rank: 1, left: 2}, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, lessGPT2(tt.a, tt.b))
		})
	}
}

func TestBPETokenizer_InitFromGGUF(t *testing.T) {
	tokens, scores, special := spTestVocab(false)

	t.Run("llama initialises sentencepiece mode with bos and eos", func(t *testing.T) {
		tok := &BPETokenizer{}
		require.NoError(t, tok.InitFromGGUF(tokens, scores, special, "llama"))
		isSP, hasRaw, hasFallback, _ := tok.GetDebugInfo()
		assert.True(t, isSP)
		assert.False(t, hasRaw)
		assert.False(t, hasFallback)
		assert.True(t, tok.AddBosToken)
		assert.True(t, tok.AddEosToken)
		assert.Equal(t, int32(2), tok.EosID())
		assert.True(t, tok.IsStopToken(2))
		assert.Equal(t, int32(1), tok.bosID)
		assert.Equal(t, len(tokens), tok.VocabSize())
	})
	t.Run("unsupported model is rejected", func(t *testing.T) {
		tok := &BPETokenizer{}
		err := tok.InitFromGGUF(tokens, scores, special, "unsupported_model")
		assert.ErrorContains(t, err, "unsupported tokenizer model type")
	})
	t.Run("supported model names", func(t *testing.T) {
		for _, m := range []string{"", "llama", "gpt2", "gemma", "gemma4"} {
			tok := &BPETokenizer{}
			assert.NoError(t, tok.InitFromGGUF(tokens, scores, special, m), m)
		}
	})
	t.Run("empty model detects sentencepiece from the underscore marker", func(t *testing.T) {
		tok := &BPETokenizer{}
		require.NoError(t, tok.InitFromGGUF(tokens, scores, special, ""))
		isSP, _, _, _ := tok.GetDebugInfo()
		assert.True(t, isSP)
	})
	t.Run("empty model without marker is not sentencepiece", func(t *testing.T) {
		tok := &BPETokenizer{}
		require.NoError(t, tok.InitFromGGUF([]string{"a", "b"}, []float32{0, 0}, nil, ""))
		isSP, _, _, _ := tok.GetDebugInfo()
		assert.False(t, isSP)
	})
	t.Run("gpt2 forces byte level even with the marker", func(t *testing.T) {
		tok := &BPETokenizer{}
		require.NoError(t, tok.InitFromGGUF(tokens, scores, special, "gpt2"))
		isSP, _, _, _ := tok.GetDebugInfo()
		assert.False(t, isSP)
	})
	t.Run("detects raw byte tokens", func(t *testing.T) {
		tok := newGPT2TestTokenizer(t)
		_, hasRaw, _, table := tok.GetDebugInfo()
		assert.True(t, hasRaw)
		assert.Equal(t, int32(65), table['A'])
		assert.NotNil(t, tok.splitRegexp)
	})
	t.Run("detects byte fallback tokens", func(t *testing.T) {
		tok := newSPTestTokenizer(t, true)
		_, _, hasFallback, _ := tok.GetDebugInfo()
		assert.True(t, hasFallback)
		assert.Equal(t, int32(16+0x41), tok.byteFallbackTokenID[0x41])
	})
	t.Run("partial byte fallback is not enabled", func(t *testing.T) {
		tk := append(append([]string{}, tokens...), "<0x41>")
		sc := append(append([]float32{}, scores...), 0)
		tok := &BPETokenizer{}
		require.NoError(t, tok.InitFromGGUF(tk, sc, special, "llama"))
		_, _, hasFallback, _ := tok.GetDebugInfo()
		assert.False(t, hasFallback)
	})
	t.Run("special names bos and eos are recognised", func(t *testing.T) {
		tok := &BPETokenizer{}
		sp := map[string]int32{"bos": 5, "<eos>": 6}
		require.NoError(t, tok.InitFromGGUF([]string{"a", "b", "c", "d", "e", "f", "g"}, make([]float32, 7), sp, "gpt2"))
		assert.Equal(t, int32(5), tok.bosID)
		assert.Equal(t, int32(6), tok.EosID())
		assert.True(t, tok.IsStopToken(6))
	})
	t.Run("eos aliases from the special map", func(t *testing.T) {
		tok := &BPETokenizer{}
		sp := map[string]int32{"<|im_end|>": 3}
		require.NoError(t, tok.InitFromGGUF([]string{"a", "b", "c", "<|im_end|>"}, make([]float32, 4), sp, "gpt2"))
		assert.Equal(t, int32(3), tok.EosID())
		assert.True(t, tok.IsStopToken(3))
	})
	t.Run("stop tokens come from the vocabulary", func(t *testing.T) {
		tok := &BPETokenizer{}
		v := []string{"a", "<end_of_turn>", "<|im_end|>", "<turn|>"}
		require.NoError(t, tok.InitFromGGUF(v, make([]float32, 4), nil, "gpt2"))
		assert.True(t, tok.IsStopToken(1))
		assert.True(t, tok.IsStopToken(2))
		assert.True(t, tok.IsStopToken(3))
		assert.False(t, tok.IsStopToken(0))
		assert.Equal(t, int32(3), tok.EosID(), "only turn|> is an eos candidate here")
	})
	t.Run("bos found in the vocabulary", func(t *testing.T) {
		tok := &BPETokenizer{}
		require.NoError(t, tok.InitFromGGUF([]string{"a", "<bos>"}, make([]float32, 2), nil, "gpt2"))
		assert.Equal(t, int32(1), tok.bosID)
	})
	t.Run("no bos and no eos leave minus one", func(t *testing.T) {
		tok := &BPETokenizer{}
		require.NoError(t, tok.InitFromGGUF([]string{"a", "b"}, make([]float32, 2), nil, "gpt2"))
		assert.Equal(t, int32(-1), tok.bosID)
		assert.Equal(t, int32(-1), tok.EosID())
		assert.Empty(t, tok.StopIDs())
	})
	t.Run("gemma defaults bos to 2", func(t *testing.T) {
		tok := &BPETokenizer{}
		require.NoError(t, tok.InitFromGGUF([]string{"a", "b", "c"}, make([]float32, 3), nil, "gemma"))
		assert.Equal(t, int32(2), tok.bosID)
	})
	t.Run("angle bracket vocab tokens become special", func(t *testing.T) {
		tok := &BPETokenizer{}
		require.NoError(t, tok.InitFromGGUF([]string{"a", "<foo>", "[bar]"}, make([]float32, 3), nil, "gpt2"))
		assert.Equal(t, []string{"SPECIAL: ID=1"}, tok.SplitSpecial("<foo>"))
		assert.Equal(t, []string{"SPECIAL: ID=2"}, tok.SplitSpecial("[bar]"))
	})
	t.Run("re-initialisation resets the state", func(t *testing.T) {
		tok := newSPTestTokenizer(t, true)
		require.NoError(t, tok.InitFromGGUF([]string{"a"}, []float32{0}, nil, "gpt2"))
		assert.Equal(t, 1, tok.VocabSize())
		assert.Equal(t, int32(-1), tok.EosID())
	})
}

func TestBPETokenizer_SetBOS(t *testing.T) {
	t.Run("sets the bos id used by Encode", func(t *testing.T) {
		tok := newSPTestTokenizer(t, false)
		tok.SetBOS(9)
		got, err := tok.Encode("", true, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{9}, got)
	})
	t.Run("minus one disables bos", func(t *testing.T) {
		tok := newSPTestTokenizer(t, false)
		tok.SetBOS(-1)
		got, err := tok.Encode("", true, false)
		require.NoError(t, err)
		assert.Empty(t, got)
	})
}

func TestBPETokenizer_SetEOS(t *testing.T) {
	t.Run("sets eos and registers it as stop token", func(t *testing.T) {
		tok := newSPTestTokenizer(t, false)
		tok.SetEOS(10)
		assert.Equal(t, int32(10), tok.EosID())
		assert.True(t, tok.IsStopToken(10))
		assert.True(t, tok.IsStopToken(2), "the previous stop token stays")
	})
	t.Run("allocates the stop map on a zero value", func(t *testing.T) {
		tok := &BPETokenizer{}
		tok.SetEOS(4)
		assert.True(t, tok.IsStopToken(4))
	})
}

func TestBPETokenizer_AddStopID(t *testing.T) {
	t.Run("adds stop ids and promotes the first to eos", func(t *testing.T) {
		tok := &BPETokenizer{}
		require.NoError(t, tok.InitFromGGUF([]string{"a", "b", "c"}, []float32{0, 0, 0}, map[string]int32{}, ""))
		assert.Equal(t, int32(-1), tok.EosID())
		assert.False(t, tok.IsStopToken(151645))

		tok.AddStopID(151645)
		tok.AddStopID(151643)

		assert.True(t, tok.IsStopToken(151645))
		assert.True(t, tok.IsStopToken(151643))
		assert.False(t, tok.IsStopToken(1))
		assert.Equal(t, int32(151645), tok.EosID())
		ids := tok.StopIDs()
		sort.Slice(ids, func(i, j int) bool { return ids[i] < ids[j] })
		assert.Equal(t, []int32{151643, 151645}, ids)
	})
	t.Run("negative ids are ignored", func(t *testing.T) {
		tok := &BPETokenizer{}
		tok.AddStopID(-1)
		assert.False(t, tok.IsStopToken(-1))
		assert.Empty(t, tok.StopIDs())
	})
	t.Run("an existing eos is kept", func(t *testing.T) {
		tok := newSPTestTokenizer(t, false)
		tok.AddStopID(7)
		assert.Equal(t, int32(2), tok.EosID())
		assert.True(t, tok.IsStopToken(7))
	})
	t.Run("zero value allocates the map", func(t *testing.T) {
		tok := &BPETokenizer{}
		tok.AddStopID(5)
		assert.True(t, tok.IsStopToken(5))
	})
}

func TestBPETokenizer_StopIDs(t *testing.T) {
	t.Run("returns all stop ids", func(t *testing.T) {
		tok := newSPTestTokenizer(t, false)
		tok.AddStopID(7)
		ids := tok.StopIDs()
		sort.Slice(ids, func(i, j int) bool { return ids[i] < ids[j] })
		assert.Equal(t, []int32{2, 7}, ids)
	})
	t.Run("empty on a zero value", func(t *testing.T) {
		assert.Empty(t, (&BPETokenizer{}).StopIDs())
	})
	t.Run("returned slice is a copy", func(t *testing.T) {
		tok := newSPTestTokenizer(t, false)
		ids := tok.StopIDs()
		require.NotEmpty(t, ids)
		ids[0] = 99
		assert.False(t, tok.IsStopToken(99))
	})
}

func TestBPETokenizer_InitMerges(t *testing.T) {
	t.Run("ranks follow list order", func(t *testing.T) {
		tok := &BPETokenizer{}
		tok.InitMerges([]string{"h e", "l l", "he ll"})
		assert.Equal(t, map[string]int{"h e": 0, "l l": 1, "he ll": 2}, tok.mergeRanks)
	})
	t.Run("empty list yields an empty non-nil map", func(t *testing.T) {
		tok := &BPETokenizer{}
		tok.InitMerges(nil)
		assert.NotNil(t, tok.mergeRanks)
		assert.Empty(t, tok.mergeRanks)
	})
	t.Run("restricts merging during encode", func(t *testing.T) {
		tok := newGPT2TestTokenizer(t)
		tok.InitMerges([]string{"h e"})
		got, err := tok.Encode("hello", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{256, 'l', 'l', 'o'}, got)
	})
}

func TestBPETokenizer_InitMergesMap(t *testing.T) {
	t.Run("stores the map as is", func(t *testing.T) {
		tok := &BPETokenizer{}
		m := map[string]int{"a b": 3}
		tok.InitMergesMap(m)
		assert.Equal(t, m, tok.mergeRanks)
	})
	t.Run("rank order decides the merge order", func(t *testing.T) {
		tok := newGPT2TestTokenizer(t)
		tok.InitMergesMap(map[string]int{"h e": 0, "l l": 1, "he ll": 2, "hell o": 3})
		got, err := tok.Encode("hello", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{259}, got)
	})
	t.Run("nil map falls back to id ranks", func(t *testing.T) {
		tok := newGPT2TestTokenizer(t)
		tok.InitMergesMap(nil)
		got, err := tok.Encode("hello", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{259}, got)
	})
}

func TestBPETokenizer_SplitSpecial(t *testing.T) {
	tok := newSPTestTokenizer(t, false)
	tests := []struct {
		name string
		in   string
		want []string
	}{
		{"text around a special token", "hello <s> world", []string{`TEXT: "hello "`, "SPECIAL: ID=1", `TEXT: " world"`}},
		{"leading special", "<s>abc", []string{"SPECIAL: ID=1", `TEXT: "abc"`}},
		{"trailing special", "abc</s>", []string{`TEXT: "abc"`, "SPECIAL: ID=2"}},
		{"adjacent specials", "<s></s>", []string{"SPECIAL: ID=1", "SPECIAL: ID=2"}},
		{"no special", "plain", []string{`TEXT: "plain"`}},
		{"empty input", "", []string{}},
		{"partial special is text", "<s", []string{`TEXT: "<s"`}},
		{"multibyte text is preserved", "hé", []string{"TEXT: \"hé\""}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, tok.SplitSpecial(tt.in))
		})
	}
	t.Run("longest match wins", func(t *testing.T) {
		tk := &BPETokenizer{}
		require.NoError(t, tk.InitFromGGUF([]string{"a"}, []float32{0}, map[string]int32{"<|a|>": 1, "<|a|>b": 2}, "gpt2"))
		assert.Equal(t, []string{"SPECIAL: ID=2"}, tk.SplitSpecial("<|a|>b"))
		assert.Equal(t, []string{"SPECIAL: ID=1", `TEXT: "c"`}, tk.SplitSpecial("<|a|>c"))
	})
}

func TestBPETokenizer_Encode(t *testing.T) {
	t.Run("empty text with bos", func(t *testing.T) {
		tok := newSPTestTokenizer(t, false)
		got, err := tok.Encode("", true, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{1}, got)
	})
	t.Run("empty text without bos", func(t *testing.T) {
		tok := newSPTestTokenizer(t, false)
		got, err := tok.Encode("", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{}, got)
	})
	t.Run("sentencepiece merges by score and adds the prefix", func(t *testing.T) {
		tok := newSPTestTokenizer(t, false)
		got, err := tok.Encode("hello", true, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{1, 15}, got)
	})
	t.Run("without bos", func(t *testing.T) {
		tok := newSPTestTokenizer(t, false)
		got, err := tok.Encode("hello", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{15}, got)
	})
	t.Run("no bos id available omits the bos", func(t *testing.T) {
		tok := newSPTestTokenizer(t, false)
		tok.SetBOS(-1)
		got, err := tok.Encode("hello", true, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{15}, got)
	})
	t.Run("multiple words", func(t *testing.T) {
		tok := newSPTestTokenizer(t, false)
		got, err := tok.Encode("hello world", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{15, 3, 8, 7, 9, 6, 10}, got)
	})
	t.Run("special tokens are parsed and suppress the prefix after them", func(t *testing.T) {
		tok := newSPTestTokenizer(t, false)
		got, err := tok.Encode("hello</s>hello", false, true)
		require.NoError(t, err)
		assert.Equal(t, []int32{15, 2, 14}, got)
	})
	t.Run("special tokens are plain text when parsing is off", func(t *testing.T) {
		tok := newSPTestTokenizer(t, false)
		got, err := tok.Encode("</s>", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{3, 0, 0, 0, 0}, got)
	})
	t.Run("leading newline suppresses the prefix", func(t *testing.T) {
		tok := newSPTestTokenizer(t, false)
		got, err := tok.Encode("\nhello", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{0, 14}, got)
	})
	t.Run("unknown characters map to unk", func(t *testing.T) {
		tok := newSPTestTokenizer(t, false)
		got, err := tok.Encode("xhello", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{3, 0, 14}, got)
	})
	t.Run("byte fallback encodes unknown characters as bytes", func(t *testing.T) {
		tok := newSPTestTokenizer(t, true)
		got, err := tok.Encode("é", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{3, 16 + 0xC3, 16 + 0xA9}, got)
	})
	t.Run("byte level model uses the regex split and merges", func(t *testing.T) {
		tok := newGPT2TestTokenizer(t)
		got, err := tok.Encode("hello world", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{259, 260, 'o', 'r', 'l', 'd'}, got)
	})
	t.Run("byte level multibyte character", func(t *testing.T) {
		tok := newGPT2TestTokenizer(t)
		got, err := tok.Encode("é", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{0xC3, 0xA9}, got)
	})
	t.Run("byte level digits are split in groups of three", func(t *testing.T) {
		tok := newGPT2TestTokenizer(t)
		got, err := tok.Encode("12345", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{'1', '2', '3', '4', '5'}, got)
	})
	t.Run("byte level without regex still encodes", func(t *testing.T) {
		tokens := []string{"<unk>", "a", "b", "ab"}
		tok := &BPETokenizer{}
		require.NoError(t, tok.InitFromGGUF(tokens, make([]float32, 4), map[string]int32{}, "gpt2"))
		tok.InitMergesMap(map[string]int{"a b": 0})
		got, err := tok.Encode("ab", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{3}, got)
	})
	t.Run("round trip", func(t *testing.T) {
		tok := newSPTestTokenizer(t, true)
		ids, err := tok.Encode("hello wé", false, false)
		require.NoError(t, err)
		out, err := tok.Decode(ids)
		require.NoError(t, err)
		assert.Equal(t, " hello wé", out)
	})
}

func TestBPETokenizer_encodeChunk(t *testing.T) {
	t.Run("adds the sentencepiece prefix", func(t *testing.T) {
		tok := newSPTestTokenizer(t, false)
		assert.Equal(t, []int32{15}, tok.encodeChunk("hello"))
	})
	t.Run("empty text", func(t *testing.T) {
		tok := newSPTestTokenizer(t, false)
		assert.Nil(t, tok.encodeChunk(""))
	})
	t.Run("byte level ignores the prefix", func(t *testing.T) {
		tok := newGPT2TestTokenizer(t)
		assert.Equal(t, []int32{259}, tok.encodeChunk("hello"))
	})
}

func TestBPETokenizer_encodeChunkWithPrefix(t *testing.T) {
	sp := newSPTestTokenizer(t, false)
	tests := []struct {
		name   string
		text   string
		prefix bool
		want   []int32
	}{
		{"empty is nil", "", true, nil},
		{"prefix merges into the word", "hello", true, []int32{15}},
		{"no prefix", "hello", false, []int32{14}},
		{"explicit marker is not doubled", "▁hello", true, []int32{15}},
		{"spaces become markers", " hello", true, []int32{15}},
		{"newline start gets no prefix", "\nhello", true, []int32{0, 14}},
		{"stale heap entries are skipped", "lll", false, []int32{12, 6}},
		{"single symbol", "h", false, []int32{4}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, sp.encodeChunkWithPrefix(tt.text, tt.prefix))
		})
	}
	t.Run("byte level ignores addPrefix", func(t *testing.T) {
		tok := newGPT2TestTokenizer(t)
		assert.Equal(t, []int32{259}, tok.encodeChunkWithPrefix("hello", true))
		assert.Equal(t, []int32{259}, tok.encodeChunkWithPrefix("hello", false))
		assert.Nil(t, tok.encodeChunkWithPrefix("", true))
	})
	t.Run("missing unk token falls back to id zero", func(t *testing.T) {
		tok := &BPETokenizer{}
		require.NoError(t, tok.InitFromGGUF([]string{"a", "b"}, []float32{0, 0}, nil, "llama"))
		assert.Equal(t, []int32{0}, tok.encodeChunkWithPrefix("z", false))
	})
	t.Run("merge pairs absent from the rank map are not merged", func(t *testing.T) {
		tok := newGPT2TestTokenizer(t)
		tok.InitMergesMap(map[string]int{})
		assert.Equal(t, []int32{'h', 'e'}, tok.encodeChunkWithPrefix("he", false))
	})
}

func TestBPETokenizer_Decode(t *testing.T) {
	t.Run("skips control tokens", func(t *testing.T) {
		tok := newSPTestTokenizer(t, false)
		got, err := tok.Decode([]int32{1, 15, 2})
		require.NoError(t, err)
		assert.Equal(t, " hello", got)
	})
	t.Run("underscore markers become spaces", func(t *testing.T) {
		tok := newSPTestTokenizer(t, false)
		got, err := tok.Decode([]int32{15, 3, 8})
		require.NoError(t, err)
		assert.Equal(t, " hello w", got)
	})
	t.Run("out of range ids are skipped", func(t *testing.T) {
		tok := newSPTestTokenizer(t, false)
		got, err := tok.Decode([]int32{-1, 999, 14})
		require.NoError(t, err)
		assert.Equal(t, "hello", got)
	})
	t.Run("empty input", func(t *testing.T) {
		tok := newSPTestTokenizer(t, false)
		got, err := tok.Decode(nil)
		require.NoError(t, err)
		assert.Equal(t, "", got)
	})
	t.Run("byte tokens assemble multibyte characters", func(t *testing.T) {
		tok := newSPTestTokenizer(t, true)
		got, err := tok.Decode([]int32{16 + 0xC3, 16 + 0xA9})
		require.NoError(t, err)
		assert.Equal(t, "é", got)
	})
	t.Run("malformed byte token is kept as text", func(t *testing.T) {
		tok := &BPETokenizer{}
		require.NoError(t, tok.InitFromGGUF([]string{"<0xZZ>", "a"}, []float32{0, 0}, nil, "llama"))
		got, err := tok.Decode([]int32{0, 1})
		require.NoError(t, err)
		assert.Equal(t, "<0xZZ>a", got)
	})
	t.Run("byte level maps the unicode alphabet back to bytes", func(t *testing.T) {
		tok := newGPT2TestTokenizer(t)
		got, err := tok.Decode([]int32{259, 260, 'o'})
		require.NoError(t, err)
		assert.Equal(t, "hello wo", got)
	})
	t.Run("byte level keeps runes outside the byte alphabet", func(t *testing.T) {
		tok := &BPETokenizer{}
		require.NoError(t, tok.InitFromGGUF([]string{"a", "€"}, []float32{0, 0}, nil, "gpt2"))
		got, err := tok.Decode([]int32{0, 1})
		require.NoError(t, err)
		assert.Equal(t, "a€", got)
	})
	t.Run("byte level skips control tokens", func(t *testing.T) {
		tok := &BPETokenizer{}
		require.NoError(t, tok.InitFromGGUF([]string{"a", "<|im_end|>", "<bos>"}, make([]float32, 3), nil, "gpt2"))
		got, err := tok.Decode([]int32{2, 0, 1})
		require.NoError(t, err)
		assert.Equal(t, "a", got)
	})
}

func TestBPETokenizer_GetDebugInfo(t *testing.T) {
	t.Run("sentencepiece with byte fallback", func(t *testing.T) {
		tok := newSPTestTokenizer(t, true)
		isSP, hasRaw, hasFallback, table := tok.GetDebugInfo()
		assert.True(t, isSP)
		assert.False(t, hasRaw)
		assert.True(t, hasFallback)
		assert.Equal(t, int32(4), table['h'], "single byte vocab entries are mapped")
	})
	t.Run("byte level with raw tokens", func(t *testing.T) {
		tok := newGPT2TestTokenizer(t)
		isSP, hasRaw, hasFallback, table := tok.GetDebugInfo()
		assert.False(t, isSP)
		assert.True(t, hasRaw)
		assert.False(t, hasFallback)
		assert.Equal(t, int32(200), table[200])
	})
	t.Run("zero value", func(t *testing.T) {
		isSP, hasRaw, hasFallback, _ := (&BPETokenizer{}).GetDebugInfo()
		assert.False(t, isSP || hasRaw || hasFallback)
	})
}

func TestBPETokenizer_SpecialTokens(t *testing.T) {
	t.Run("returns a copy", func(t *testing.T) {
		tok := newSPTestTokenizer(t, false)
		st := tok.SpecialTokens()
		assert.Equal(t, map[string]int32{"<unk>": 0, "<s>": 1, "</s>": 2}, st)
		st["<s>"] = 99
		assert.Equal(t, int32(1), tok.SpecialTokens()["<s>"])
	})
	t.Run("zero value is empty", func(t *testing.T) {
		st := (&BPETokenizer{}).SpecialTokens()
		assert.NotNil(t, st)
		assert.Empty(t, st)
	})
}

func TestBPETokenizer_LookupToken(t *testing.T) {
	tok := newSPTestTokenizer(t, false)
	tests := []struct {
		name  string
		token string
		want  int32
	}{
		{"known", "hello", 14},
		{"special", "<s>", 1},
		{"unknown", "nope", -1},
		{"empty", "", -1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, tok.LookupToken(tt.token))
		})
	}
	t.Run("zero value", func(t *testing.T) {
		assert.Equal(t, int32(-1), (&BPETokenizer{}).LookupToken("a"))
	})
}

func TestBPETokenizer_LookupID(t *testing.T) {
	tok := newSPTestTokenizer(t, false)
	tests := []struct {
		name string
		id   int32
		want string
	}{
		{"known", 14, "hello"},
		{"first", 0, "<unk>"},
		{"negative", -1, ""},
		{"past the end", 999, ""},
		{"exactly the size", 16, ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, tok.LookupID(tt.id))
		})
	}
}

func TestBPETokenizer_IsStopToken(t *testing.T) {
	tok := newSPTestTokenizer(t, false)
	t.Run("eos is a stop token", func(t *testing.T) {
		assert.True(t, tok.IsStopToken(2))
	})
	t.Run("other tokens are not", func(t *testing.T) {
		assert.False(t, tok.IsStopToken(14))
		assert.False(t, tok.IsStopToken(-1))
	})
	t.Run("zero value", func(t *testing.T) {
		assert.False(t, (&BPETokenizer{}).IsStopToken(0))
	})
}

func TestBPETokenizer_VocabSize(t *testing.T) {
	t.Run("counts the vocabulary", func(t *testing.T) {
		assert.Equal(t, 16, newSPTestTokenizer(t, false).VocabSize())
		assert.Equal(t, 16+256, newSPTestTokenizer(t, true).VocabSize())
	})
	t.Run("zero value", func(t *testing.T) {
		assert.Equal(t, 0, (&BPETokenizer{}).VocabSize())
	})
}

func TestBPETokenizer_EosID(t *testing.T) {
	t.Run("detected from the special map", func(t *testing.T) {
		assert.Equal(t, int32(2), newSPTestTokenizer(t, false).EosID())
	})
	t.Run("follows SetEOS", func(t *testing.T) {
		tok := newSPTestTokenizer(t, false)
		tok.SetEOS(7)
		assert.Equal(t, int32(7), tok.EosID())
	})
	t.Run("zero value is zero", func(t *testing.T) {
		assert.Equal(t, int32(0), (&BPETokenizer{}).EosID())
	})
}

func TestBPETokenizer_SetPreTokenizer(t *testing.T) {
	for pre, want := range map[string]*regexp.Regexp{"gpt-4o": splitO200k, "inkling2": splitO200k, "qwen4": splitQwen35, "tekken-num3": splitTekken} {
		t.Run(pre+" has its own split and ignores merges", func(t *testing.T) {
			tok := newGPT2TestTokenizer(t)
			assert.True(t, tok.SetPreTokenizer(pre))
			assert.Same(t, want, tok.splitRegexp)
			assert.True(t, tok.ignoreMerges)
		})
	}

	t.Run("an unknown name keeps the default split", func(t *testing.T) {
		tok := newGPT2TestTokenizer(t)
		assert.False(t, tok.SetPreTokenizer("gpt2"))
		assert.Same(t, splitLlama3, tok.splitRegexp)
		assert.False(t, tok.ignoreMerges)
	})

	t.Run("a word that is a token needs no merges", func(t *testing.T) {
		tok := newGPT2TestTokenizer(t)
		tok.InitMerges([]string{"h e"})
		assert.Len(t, tok.encodeChunk("hello"), 4)
		tok.SetPreTokenizer("inkling2")
		assert.Equal(t, []int32{tok.LookupToken("hello")}, tok.encodeChunk("hello"))
	})

	t.Run("sentencepiece has none", func(t *testing.T) {
		tok := newSPTestTokenizer(t, false)
		assert.False(t, tok.SetPreTokenizer("inkling2"))
		assert.Nil(t, tok.splitRegexp)
	})
}

func TestBPETokenizer_SetTokenText(t *testing.T) {
	t.Run("replaces the text of the token", func(t *testing.T) {
		tok := newGPT2TestTokenizer(t)
		he, ll := tok.LookupToken("he"), tok.LookupToken("ll")
		tok.SetTokenText(he, "<think>")
		tok.SetTokenText(ll, "")
		got, err := tok.Decode([]int32{he, ll, he})
		require.NoError(t, err)
		assert.Equal(t, "<think><think>", got)
	})
}
