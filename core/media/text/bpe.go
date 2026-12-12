package text

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"unicode/utf8"
)

// trieNode is a node in the byte-level trie used to parse special tokens.
type trieNode struct {
	children [256]*trieNode
	tokenID  int32
	hasToken bool
}

func (t *trieNode) insert(word string, id int32) {
	curr := t
	for i := 0; i < len(word); i++ {
		b := word[i]
		if curr.children[b] == nil {
			curr.children[b] = &trieNode{}
		}
		curr = curr.children[b]
	}
	curr.tokenID = id
	curr.hasToken = true
}

// symbol represents a text unit (initially bytes/characters) during BPE merging.
// A doubly linked list is used to achieve in-place symbol merging without slice shifting.
type symbol struct {
	id   int32
	text string
	prev int
	next int
}

// heapItem is an element in the BPE priority queue representing a candidate merge.
type heapItem struct {
	left     int
	right    int
	leftLen  int
	rightLen int
	score    float32
	id       int32
	rank     int
}

// bpeHeap is a zero-allocation binary heap of candidate merge operations.
type bpeHeap struct {
	data []heapItem
	less func(a, b heapItem) bool
}

func (h *bpeHeap) push(item heapItem) {
	h.data = append(h.data, item)
	h.up(len(h.data) - 1)
}

func (h *bpeHeap) pop() heapItem {
	n := len(h.data) - 1
	h.data[0], h.data[n] = h.data[n], h.data[0]
	h.down(0, n)
	item := h.data[n]
	h.data = h.data[:n]
	return item
}

func (h *bpeHeap) up(j int) {
	for {
		i := (j - 1) / 2
		if i == j || !h.less(h.data[j], h.data[i]) {
			break
		}
		h.data[i], h.data[j] = h.data[j], h.data[i]
		j = i
	}
}

func (h *bpeHeap) down(i0, n int) bool {
	i := i0
	for {
		j1 := 2*i + 1
		if j1 >= n || j1 < 0 {
			break
		}
		j := j1
		if j2 := j1 + 1; j2 < n && h.less(h.data[j2], h.data[j]) {
			j = j2
		}
		if !h.less(h.data[j], h.data[i]) {
			break
		}
		h.data[i], h.data[j] = h.data[j], h.data[i]
		i = j
	}
	return i > i0
}

// TODO: add comment
func lessSentencePiece(a, b heapItem) bool {
	if a.score != b.score {
		return a.score > b.score
	}
	return a.left < b.left
}

// TODO: add comment
func lessGPT2(a, b heapItem) bool {
	if a.rank != b.rank {
		return a.rank < b.rank
	}
	return a.left < b.left
}

// textSegment is a helper structure representing a segment of the input string.
type textSegment struct {
	text    string
	isToken bool
	tokenID int32
}

// BPETokenizer implements Byte-Pair Encoding (BPE) with special token handling and byte fallback.
type BPETokenizer struct {
	vocab               []string
	scores              []float32
	specialTokens       map[string]int32
	tokenToID           map[string]int32
	specialTrie         *trieNode
	isSentencePiece     bool
	hasByteFallback     bool
	hasRawByteTokens    bool
	byteToTokenID       [256]int32
	byteFallbackTokenID [256]int32
	byteEncoder         map[byte]string
	reverseByteEncoder  map[rune]byte
	bosID               int32
	eosID               int32
	stopIDs             map[int32]bool
	mergeRanks          map[string]int
	splitRegexp         *regexp.Regexp
	splitFunc           func(string) []string // replaces splitRegexp when set (pre-tokenizers Go's regexp cannot express)
	ignoreMerges        bool                  // a pre-token that is itself a vocabulary entry is one token (no merges)
	AddBosToken         bool
	AddEosToken         bool
}

// TODO: add comment
func (t *BPETokenizer) InitFromGGUF(vocab []string, scores []float32, specialTokens map[string]int32, tokModel string) error {
	t.AddBosToken = true
	t.AddEosToken = true

	if tokModel != "" && tokModel != "llama" && tokModel != "gpt2" && tokModel != "gemma" && tokModel != "gemma4" {
		return fmt.Errorf("unsupported tokenizer model type: %s (only BPE types llama/gpt2/gemma/gemma4 are supported)", tokModel)
	}

	t.vocab = vocab
	t.scores = scores
	t.specialTokens = specialTokens

	t.tokenToID = make(map[string]int32, len(vocab))
	for id, token := range vocab {
		t.tokenToID[token] = int32(id)
	}

	t.specialTrie = &trieNode{}
	for name, id := range specialTokens {
		t.specialTrie.insert(name, id)
	}
	for id, token := range vocab {
		if (strings.HasPrefix(token, "<") && strings.HasSuffix(token, ">")) ||
			(strings.HasPrefix(token, "[") && strings.HasSuffix(token, "]")) ||
			(strings.HasPrefix(token, "<|") && strings.HasSuffix(token, ">")) ||
			(strings.HasPrefix(token, "<") && strings.HasSuffix(token, "|>")) {
			t.specialTrie.insert(token, int32(id))
		}
	}

	t.isSentencePiece = false
	if tokModel == "llama" || tokModel == "gemma" || tokModel == "gemma4" {
		t.isSentencePiece = true
	} else if tokModel == "gpt2" {
		t.isSentencePiece = false
	} else {
		for _, token := range vocab {
			if strings.Contains(token, "\u2581") {
				t.isSentencePiece = true
				break
			}
		}
	}

	t.byteEncoder = make(map[byte]string, 256)
	t.reverseByteEncoder = make(map[rune]byte, 256)

	for b := 33; b <= 126; b++ {
		t.byteEncoder[byte(b)] = string([]rune{rune(b)})
	}
	for b := 161; b <= 172; b++ {
		t.byteEncoder[byte(b)] = string([]rune{rune(b)})
	}
	for b := 174; b <= 255; b++ {
		t.byteEncoder[byte(b)] = string([]rune{rune(b)})
	}
	nVal := 0
	for b := 0; b < 256; b++ {
		if _, exists := t.byteEncoder[byte(b)]; !exists {
			t.byteEncoder[byte(b)] = string([]rune{rune(256 + nVal)})
			nVal++
		}
	}
	for b, s := range t.byteEncoder {
		runes := []rune(s)
		t.reverseByteEncoder[runes[0]] = b
	}

	t.hasByteFallback = false
	t.hasRawByteTokens = false

	rawCount := 0
	for b := 0; b < 256; b++ {
		s := t.byteEncoder[byte(b)]
		if id, ok := t.tokenToID[s]; ok {
			t.byteToTokenID[b] = id
			rawCount++
		}
	}
	if rawCount == 256 {
		t.hasRawByteTokens = true
	}

	if t.hasRawByteTokens && !t.isSentencePiece {
		t.splitRegexp = regexp.MustCompile(`(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+`)
	}

	fallbackCount := 0
	for b := 0; b < 256; b++ {
		s := fmt.Sprintf("<0x%02X>", b)
		if id, ok := t.tokenToID[s]; ok {
			t.byteFallbackTokenID[b] = id
			fallbackCount++
		}
	}
	if fallbackCount == 256 {
		t.hasByteFallback = true
	}

	t.bosID = -1
	t.eosID = -1
	t.stopIDs = make(map[int32]bool)

	for name, id := range specialTokens {
		lower := strings.ToLower(name)
		if lower == "bos" || name == "<bos>" || lower == "bos_token" {
			t.bosID = id
		}
		if lower == "eos" || name == "<eos>" || lower == "eos_token" {
			t.eosID = id
			t.stopIDs[id] = true
		}
	}
	if t.bosID == -1 {
		for name, id := range specialTokens {
			if name == "<s>" || name == "<|begin_of_text|>" {
				t.bosID = id
			}
		}
	}
	if t.eosID == -1 {
		for name, id := range specialTokens {
			if name == "</s>" || name == "<|end_of_text|>" || name == "<|endoftext|>" || name == "<|eot_id|>" || name == "<|im_end|>" || name == "<end_of_utterance>" {
				t.eosID = id
				t.stopIDs[id] = true
			}
		}
	}

	for id, token := range vocab {
		if token == "</s>" || token == "<eos>" || token == "<|end_of_text|>" || token == "<|endoftext|>" || token == "<|eot_id|>" || token == "<|im_end|>" || token == "<end_of_utterance>" || token == "<turn|>" || token == "<end_of_turn>" {
			t.stopIDs[int32(id)] = true
			if t.eosID == -1 && (token == "</s>" || token == "<eos>" || token == "<|end_of_text|>" || token == "<|endoftext|>" || token == "<|eot_id|>" || token == "<turn|>") {
				t.eosID = int32(id)
			}
		}
		if t.bosID == -1 && (token == "<s>" || token == "<bos>" || token == "<|begin_of_text|>") {
			t.bosID = int32(id)
		}
	}

	if (tokModel == "gemma" || tokModel == "gemma4") && t.bosID == -1 {
		t.bosID = 2
	}

	return nil
}

// qwen35Split is the Qwen3.5 pre-tokenizer regex (single digits, combining marks kept with their letters). Like the
// default split it ends in \s+ instead of \s+(?!\S)|\s+, which Go's regexp cannot express.
var qwen35Split = regexp.MustCompile(`(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+`)

// SetPreTokenizer selects the pre-tokenizer of a GGUF tokenizer.ggml.pre value that needs more than the default
// split; it reports whether pre was recognised. "inkling2" is the GPT-4o split with ignore_merges (and no BOS, which
// the caller sets); "qwen4" is the Qwen3.5 split with ignore_merges (the tiktoken encoding of Qwen4).
func (t *BPETokenizer) SetPreTokenizer(pre string) bool {
	switch pre {
	case "inkling2":
		t.splitFunc, t.ignoreMerges = splitGPT4o, true
		return true
	case "qwen4":
		t.splitFunc, t.splitRegexp, t.ignoreMerges = nil, qwen35Split, true
		return true
	}
	return false
}

// TODO: add comment
func (t *BPETokenizer) SetBOS(id int32) {
	t.bosID = id
}

// TODO: add comment
func (t *BPETokenizer) SetEOS(id int32) {
	t.eosID = id
	if t.stopIDs == nil {
		t.stopIDs = make(map[int32]bool)
	}
	t.stopIDs[id] = true
}

// TODO: add comment
func (t *BPETokenizer) AddStopID(id int32) {
	if id < 0 {
		return
	}
	if t.stopIDs == nil {
		t.stopIDs = make(map[int32]bool)
	}
	t.stopIDs[id] = true
	if t.eosID < 0 {
		t.eosID = id
	}
}

// TODO: add comment
func (t *BPETokenizer) StopIDs() []int32 {
	ids := make([]int32, 0, len(t.stopIDs))
	for id := range t.stopIDs {
		ids = append(ids, id)
	}
	return ids
}

// TODO: add comment
func (t *BPETokenizer) InitMerges(merges []string) {
	t.mergeRanks = make(map[string]int, len(merges))
	for idx, m := range merges {
		t.mergeRanks[m] = idx
	}
}

// TODO: add comment
func (t *BPETokenizer) InitMergesMap(merges map[string]int) {
	t.mergeRanks = merges
}

// TODO: add comment
func (t *BPETokenizer) splitSpecial(text string) []textSegment {
	var segments []textSegment
	n := len(text)
	lastIdx := 0
	i := 0
	for i < n {
		curr := t.specialTrie
		matchLen := 0
		matchID := int32(-1)

		for j := i; j < n; j++ {
			b := text[j]
			curr = curr.children[b]
			if curr == nil {
				break
			}
			if curr.hasToken {
				matchLen = j - i + 1
				matchID = curr.tokenID
			}
		}

		if matchLen > 0 {
			if i > lastIdx {
				segments = append(segments, textSegment{
					text: text[lastIdx:i],
				})
			}
			segments = append(segments, textSegment{
				isToken: true,
				tokenID: matchID,
			})
			i += matchLen
			lastIdx = i
		} else {
			i++
		}
	}
	if lastIdx < n {
		segments = append(segments, textSegment{
			text: text[lastIdx:],
		})
	}
	return segments
}

// TODO: add comment
func (t *BPETokenizer) Encode(text string, addBos, parseSpecial bool) ([]int32, error) {
	if text == "" {
		if addBos && t.bosID != -1 {
			return []int32{t.bosID}, nil
		}
		return []int32{}, nil
	}

	var segments []textSegment
	if parseSpecial && t.specialTrie != nil {
		segments = t.splitSpecial(text)
	} else {
		segments = []textSegment{{text: text}}
	}

	var finalTokens []int32
	if addBos && t.bosID != -1 {
		finalTokens = append(finalTokens, t.bosID)
	}

	for segIdx, seg := range segments {
		if seg.isToken {
			finalTokens = append(finalTokens, seg.tokenID)
			continue
		}

		if t.isSentencePiece {
			addPrefix := true
			if segIdx > 0 && segments[segIdx-1].isToken {
				addPrefix = false
			}
			if strings.HasPrefix(seg.text, "\n") || strings.HasPrefix(seg.text, "\r") {
				addPrefix = false
			}
			chunkTokens := t.encodeChunkWithPrefix(seg.text, addPrefix)
			finalTokens = append(finalTokens, chunkTokens...)
		} else {
			addPrefix := true
			if segIdx > 0 && segments[segIdx-1].isToken {
				addPrefix = false
			}
			if strings.HasPrefix(seg.text, "\n") || strings.HasPrefix(seg.text, "\r") {
				addPrefix = false
			}

			if t.splitFunc != nil || t.splitRegexp != nil {
				var subChunks []string
				if t.splitFunc != nil {
					subChunks = t.splitFunc(seg.text)
				} else {
					subChunks = t.splitRegexp.FindAllString(seg.text, -1)
				}
				for subIdx, sub := range subChunks {
					chunkTokens := t.encodeChunkWithPrefix(sub, addPrefix && subIdx == 0)
					finalTokens = append(finalTokens, chunkTokens...)
				}
			} else {
				chunkTokens := t.encodeChunkWithPrefix(seg.text, addPrefix)
				finalTokens = append(finalTokens, chunkTokens...)
			}
		}
	}

	return finalTokens, nil
}

// TODO: add comment
func (t *BPETokenizer) encodeChunk(text string) []int32 {
	return t.encodeChunkWithPrefix(text, true)
}

func (t *BPETokenizer) encodeChunkWithPrefix(text string, addPrefix bool) []int32 {
	if text == "" {
		return nil
	}

	if t.isSentencePiece {
		text = strings.ReplaceAll(text, " ", "\u2581")
		var sb strings.Builder
		sb.Grow(len(text) + 16)
		if addPrefix && !strings.HasPrefix(text, "\u2581") && !strings.HasPrefix(text, "\n") && !strings.HasPrefix(text, "\r") {
			sb.WriteString("\u2581")
		}
		sb.WriteString(text)
		text = sb.String()
	}

	var symbols []symbol

	if t.isSentencePiece {
		runes := []rune(text)
		symbols = make([]symbol, 0, len(runes))
		for _, r := range runes {
			s := string(r)
			if id, ok := t.tokenToID[s]; ok {
				symbols = append(symbols, symbol{
					id:   id,
					text: s,
				})
			} else if t.hasByteFallback {
				var buf [4]byte
				n := utf8.EncodeRune(buf[:], r)
				for i := 0; i < n; i++ {
					b := buf[i]
					id := t.byteFallbackTokenID[b]
					symbols = append(symbols, symbol{
						id:   id,
						text: fmt.Sprintf("<0x%02X>", b),
					})
				}
			} else {
				unkID := int32(0)
				if id, ok := t.tokenToID["<unk>"]; ok {
					unkID = id
				}
				symbols = append(symbols, symbol{
					id:   unkID,
					text: s,
				})
			}
		}
	} else {
		bytes := []byte(text)
		if t.ignoreMerges {
			var sb strings.Builder
			for _, b := range bytes {
				sb.WriteString(t.byteEncoder[b])
			}
			if id, ok := t.tokenToID[sb.String()]; ok {
				return []int32{id}
			}
		}
		symbols = make([]symbol, 0, len(bytes))
		for _, b := range bytes {
			id := t.byteToTokenID[b]
			symbols = append(symbols, symbol{
				id:   id,
				text: t.byteEncoder[b],
			})
		}
	}

	n := len(symbols)
	if n == 0 {
		return nil
	}

	for i := 0; i < n; i++ {
		symbols[i].prev = i - 1
		symbols[i].next = i + 1
	}
	symbols[n-1].next = -1

	heap := bpeHeap{
		data: make([]heapItem, 0, n),
	}
	if t.isSentencePiece {
		heap.less = lessSentencePiece
	} else {
		heap.less = lessGPT2
	}

	pushPair := func(left, right int) {
		merged := symbols[left].text + symbols[right].text
		if id, ok := t.tokenToID[merged]; ok {
			score := float32(0)
			if int(id) < len(t.scores) {
				score = t.scores[id]
			}

			rank := int(id)
			if t.mergeRanks != nil {
				pair := symbols[left].text + " " + symbols[right].text
				r, exists := t.mergeRanks[pair]
				if !exists {
					return
				}
				rank = r
			}

			heap.push(heapItem{
				left:     left,
				right:    right,
				leftLen:  len(symbols[left].text),
				rightLen: len(symbols[right].text),
				score:    score,
				id:       id,
				rank:     rank,
			})
		}
	}

	for i := 0; i < n-1; i++ {
		pushPair(i, i+1)
	}

	for len(heap.data) > 0 {
		item := heap.pop()
		left := item.left
		right := item.right

		if symbols[left].next != right || symbols[right].prev != left {
			continue
		}
		if len(symbols[left].text) != item.leftLen || len(symbols[right].text) != item.rightLen {
			continue
		}

		symbols[left].text = symbols[left].text + symbols[right].text
		symbols[left].id = item.id

		nextNext := symbols[right].next
		symbols[left].next = nextNext
		if nextNext != -1 {
			symbols[nextNext].prev = left
		}

		symbols[right].prev = -1
		symbols[right].next = -1

		if p := symbols[left].prev; p != -1 {
			pushPair(p, left)
		}
		if nxt := symbols[left].next; nxt != -1 {
			pushPair(left, nxt)
		}
	}

	var res []int32
	curr := 0
	for curr != -1 {
		res = append(res, symbols[curr].id)
		curr = symbols[curr].next
	}

	return res
}

// TODO: add comment
func (t *BPETokenizer) Decode(tokens []int32) (string, error) {
	var outBytes []byte

	for _, tokenID := range tokens {
		if tokenID < 0 || tokenID >= int32(len(t.vocab)) {
			continue
		}

		tokenStr := t.vocab[tokenID]
		if tokenStr == "<s>" || tokenStr == "</s>" || tokenStr == "<pad>" || tokenStr == "<|end_of_text|>" || tokenStr == "<|eot_id|>" || tokenStr == "<|im_end|>" || tokenStr == "<end_of_utterance>" || tokenStr == "<|im_start|>" || tokenStr == "<bos>" || tokenStr == "<eos>" || tokenStr == "<turn|>" || tokenStr == "<|turn>" || tokenStr == "<start_of_turn>" || tokenStr == "<end_of_turn>" {
			continue
		}

		if !t.isSentencePiece {
			var decodedBytes []byte
			for _, r := range tokenStr {
				if b, exists := t.reverseByteEncoder[r]; exists {
					decodedBytes = append(decodedBytes, b)
				} else {
					decodedBytes = append(decodedBytes, []byte(string(r))...)
				}
			}
			outBytes = append(outBytes, decodedBytes...)
		} else {
			if len(tokenStr) == 6 && strings.HasPrefix(tokenStr, "<0x") && strings.HasSuffix(tokenStr, ">") {
				val, err := strconv.ParseUint(tokenStr[3:5], 16, 8)
				if err == nil {
					outBytes = append(outBytes, byte(val))
					continue
				}
			}
			outBytes = append(outBytes, []byte(tokenStr)...)
		}
	}

	res := string(outBytes)
	if t.isSentencePiece {
		res = strings.ReplaceAll(res, "\u2581", " ")
	}
	return res, nil
}

// TODO: add comment
func (t *BPETokenizer) SplitSpecial(text string) []string {
	segs := t.splitSpecial(text)
	res := make([]string, len(segs))
	for i, s := range segs {
		if s.isToken {
			res[i] = fmt.Sprintf("SPECIAL: ID=%d", s.tokenID)
		} else {
			res[i] = fmt.Sprintf("TEXT: %q", s.text)
		}
	}
	return res
}

// TODO: add comment
func (t *BPETokenizer) GetDebugInfo() (bool, bool, bool, [256]int32) {
	return t.isSentencePiece, t.hasRawByteTokens, t.hasByteFallback, t.byteToTokenID
}

// TODO: add comment
func (t *BPETokenizer) SpecialTokens() map[string]int32 {
	res := make(map[string]int32, len(t.specialTokens))
	for k, v := range t.specialTokens {
		res[k] = v
	}
	return res
}

// TODO: add comment
func (t *BPETokenizer) LookupToken(token string) int32 {
	if id, ok := t.tokenToID[token]; ok {
		return id
	}
	return -1
}

// TODO: add comment
func (t *BPETokenizer) LookupID(id int32) string {
	if id >= 0 && id < int32(len(t.vocab)) {
		return t.vocab[id]
	}
	return ""
}

// TODO: add comment
func (t *BPETokenizer) IsStopToken(tokenID int32) bool {
	return t.stopIDs[tokenID]
}

// TODO: add comment
func (t *BPETokenizer) VocabSize() int {
	return len(t.vocab)
}

// TODO: add comment
func (t *BPETokenizer) EosID() int32 {
	return t.eosID
}
