package text

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"math"
	"os"
	"path/filepath"
	"sort"
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/encoding/protowire"
)

// spTestVocab returns a tiny SentencePiece style vocabulary:
// 0 <unk>, 1 <s>, 2 </s>, 3 U+2581, 4 h, 5 e, 6 l, 7 o, 8 w, 9 r, 10 d,
// 11 he, 12 ll, 13 hell, 14 hello, 15 U+2581hello.
func spTestVocab(withByteFallback bool) ([]string, []float32, map[string]int32) {
	tokens := []string{
		"<unk>", "<s>", "</s>", "▁", "h", "e", "l", "o", "w", "r", "d",
		"he", "ll", "hell", "hello", "▁hello",
	}
	scores := []float32{0, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1, 1, 2, 3, 4, 5}
	if withByteFallback {
		for b := 0; b < 256; b++ {
			tokens = append(tokens, fmt.Sprintf("<0x%02X>", b))
			scores = append(scores, 0)
		}
	}
	special := map[string]int32{"<unk>": 0, "<s>": 1, "</s>": 2}
	return tokens, scores, special
}

// newSPTestTokenizer builds a llama style (SentencePiece) BPE tokenizer.
func newSPTestTokenizer(t *testing.T, withByteFallback bool) *BPETokenizer {
	t.Helper()
	tokens, scores, special := spTestVocab(withByteFallback)
	tok := &BPETokenizer{}
	require.NoError(t, tok.InitFromGGUF(tokens, scores, special, "llama"))
	return tok
}

// gpt2ByteStrings returns the GPT-2 byte to unicode mapping as strings indexed by byte.
func gpt2ByteStrings() [256]string {
	var out [256]string
	have := map[int]bool{}
	for b := 33; b <= 126; b++ {
		have[b] = true
	}
	for b := 161; b <= 172; b++ {
		have[b] = true
	}
	for b := 174; b <= 255; b++ {
		have[b] = true
	}
	n := 0
	for b := 0; b < 256; b++ {
		if have[b] {
			out[b] = string(rune(b))
		} else {
			out[b] = string(rune(256 + n))
			n++
		}
	}
	return out
}

// newGPT2TestTokenizer builds a byte level BPE tokenizer with all 256 byte tokens
// (id == byte value) followed by 256 he, 257 ll, 258 hell, 259 hello, 260 Gw.
func newGPT2TestTokenizer(t *testing.T) *BPETokenizer {
	t.Helper()
	bs := gpt2ByteStrings()
	tokens := make([]string, 0, 261)
	for b := 0; b < 256; b++ {
		tokens = append(tokens, bs[b])
	}
	tokens = append(tokens, "he", "ll", "hell", "hello", bs[' ']+"w")
	scores := make([]float32, len(tokens))
	tok := &BPETokenizer{}
	require.NoError(t, tok.InitFromGGUF(tokens, scores, map[string]int32{}, "gpt2"))
	return tok
}

// dartsUnitsFor builds a darts-clone style double array for the given keys
// (key bytes -> value). Keys must not contain NUL bytes.
func dartsUnitsFor(keys map[string]uint32) []uint32 {
	type node struct {
		kids  map[byte]*node
		label byte
		leaf  bool
		val   uint32
		pos   int
	}
	root := &node{kids: map[byte]*node{}}
	for k, v := range keys {
		n := root
		for i := 0; i < len(k); i++ {
			c := k[i]
			ch := n.kids[c]
			if ch == nil {
				ch = &node{kids: map[byte]*node{}, label: c}
				n.kids[c] = ch
			}
			n = ch
		}
		n.leaf = true
		n.val = v
	}
	used := map[int]bool{0: true}
	units := map[int]uint32{}
	maxPos := 0
	var place func(n *node)
	place = func(n *node) {
		for o := 1; ; o++ {
			base := n.pos ^ o
			var slots []int
			if n.leaf {
				slots = append(slots, base)
			}
			for c := range n.kids {
				slots = append(slots, base^int(c))
			}
			free := true
			for _, s := range slots {
				if used[s] {
					free = false
					break
				}
			}
			if !free {
				continue
			}
			u := uint32(n.label) | uint32(o)<<10
			if n.leaf {
				u |= 1 << 8
				units[base] = n.val | 1<<31
				used[base] = true
				if base > maxPos {
					maxPos = base
				}
			}
			units[n.pos] = u
			if n.pos > maxPos {
				maxPos = n.pos
			}
			for c, ch := range n.kids {
				ch.pos = base ^ int(c)
				used[ch.pos] = true
			}
			for _, ch := range n.kids {
				place(ch)
			}
			return
		}
	}
	place(root)
	out := make([]uint32, maxPos+1)
	for p, u := range units {
		out[p] = u
	}
	return out
}

// dartsBlobFor serialises dartsUnitsFor little endian.
func dartsBlobFor(keys map[string]uint32) []byte {
	units := dartsUnitsFor(keys)
	blob := make([]byte, len(units)*4)
	for i, u := range units {
		binary.LittleEndian.PutUint32(blob[i*4:], u)
	}
	return blob
}

// charsmapBlobFor builds a precompiled_charsmap blob replacing each key by its value.
func charsmapBlobFor(repl map[string]string) []byte {
	var normalized []byte
	keys := map[string]uint32{}
	for k, v := range repl {
		keys[k] = uint32(len(normalized))
		normalized = append(normalized, v...)
		normalized = append(normalized, 0)
	}
	if len(normalized) == 0 {
		normalized = []byte{0}
	}
	trie := dartsBlobFor(keys)
	blob := make([]byte, 4, 4+len(trie)+len(normalized))
	binary.LittleEndian.PutUint32(blob, uint32(len(trie)))
	blob = append(blob, trie...)
	return append(blob, normalized...)
}

// newTestCharsmap returns a normalizer with a few replacement rules.
func newTestCharsmap(t *testing.T) *charsmapNormalizer {
	t.Helper()
	norm, err := newCharsmapNormalizer(charsmapBlobFor(map[string]string{
		"A":      "a",
		"\u00e9": "e",
		"\u00a0": " ",
		"ab":     "X",
		"a":      "a",
	}))
	require.NoError(t, err)
	return norm
}

func appendSortedVarints(b []byte, fields map[protowire.Number]uint64) []byte {
	nums := make([]int, 0, len(fields))
	for n := range fields {
		nums = append(nums, int(n))
	}
	sort.Ints(nums)
	for _, n := range nums {
		b = protowire.AppendTag(b, protowire.Number(n), protowire.VarintType)
		b = protowire.AppendVarint(b, fields[protowire.Number(n)])
	}
	return b
}

// spmPieceBytes encodes one ModelProto.SentencePiece message body.
func spmPieceBytes(p spmPiece) []byte {
	var pb []byte
	pb = protowire.AppendTag(pb, 1, protowire.BytesType)
	pb = protowire.AppendString(pb, p.Piece)
	pb = protowire.AppendTag(pb, 2, protowire.Fixed32Type)
	pb = protowire.AppendFixed32(pb, math.Float32bits(p.Score))
	pb = protowire.AppendTag(pb, 3, protowire.VarintType)
	pb = protowire.AppendVarint(pb, uint64(p.Type))
	return pb
}

// buildSPM encodes a SentencePiece ModelProto. trainer and norm hold varint
// fields (nil omits the whole sub message); charsmap is normalizer field 2.
func buildSPM(pieces []spmPiece, trainer, norm map[protowire.Number]uint64, charsmap []byte) []byte {
	var out []byte
	for _, p := range pieces {
		out = protowire.AppendTag(out, 1, protowire.BytesType)
		out = protowire.AppendBytes(out, spmPieceBytes(p))
	}
	if trainer != nil {
		out = protowire.AppendTag(out, 2, protowire.BytesType)
		out = protowire.AppendBytes(out, appendSortedVarints(nil, trainer))
	}
	if norm != nil || charsmap != nil {
		var nb []byte
		if charsmap != nil {
			nb = protowire.AppendTag(nb, 2, protowire.BytesType)
			nb = protowire.AppendBytes(nb, charsmap)
		}
		nb = appendSortedVarints(nb, norm)
		out = protowire.AppendTag(out, 3, protowire.BytesType)
		out = protowire.AppendBytes(out, nb)
	}
	return out
}

func b2u(b bool) uint64 {
	if b {
		return 1
	}
	return 0
}

// buildIdentitySPM builds a unigram model without a precompiled charsmap.
func buildIdentitySPM(pieces []spmPiece, removeExtraWhitespaces bool) []byte {
	return buildSPM(pieces,
		map[protowire.Number]uint64{3: 1},
		map[protowire.Number]uint64{3: 1, 4: b2u(removeExtraWhitespaces), 5: 1},
		nil)
}

// unigramTestPieces: 0 unk, 1 s, 2 /s, 3 hi, 4 there, 5 sp, 6 h, 7 i, 8 sp-h, 9 user <x>, 10 [MASK].
func unigramTestPieces() []spmPiece {
	return []spmPiece{
		{Piece: "<unk>", Score: 0, Type: SPM_TYPE_UNKNOWN},
		{Piece: "<s>", Score: 0, Type: SPM_TYPE_CONTROL},
		{Piece: "</s>", Score: 0, Type: SPM_TYPE_CONTROL},
		{Piece: "\u2581hi", Score: -1, Type: SPM_TYPE_NORMAL},
		{Piece: "\u2581there", Score: -1, Type: SPM_TYPE_NORMAL},
		{Piece: "\u2581", Score: -5, Type: SPM_TYPE_NORMAL},
		{Piece: "h", Score: -6, Type: SPM_TYPE_NORMAL},
		{Piece: "i", Score: -6, Type: SPM_TYPE_NORMAL},
		{Piece: "\u2581h", Score: -3, Type: SPM_TYPE_NORMAL},
		{Piece: "<x>", Score: 0, Type: 4},
		{Piece: "[MASK]", Score: 0, Type: SPM_TYPE_CONTROL},
	}
}

func newTestUnigram(t *testing.T) *UnigramTokenizer {
	t.Helper()
	tok, err := LoadUnigramTokenizerFromSPM(buildIdentitySPM(unigramTestPieces(), true))
	require.NoError(t, err)
	return tok
}

// bertMiniVocab is a tiny BERT style WordPiece vocabulary.
func bertMiniVocab() []string {
	return []string{
		"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
		"hello", "world", "how", "are", "you", "cafe",
		"play", "##ing", "un", "##aff", "##able", "run",
		".", ",", "!",
	}
}

func newBertMiniTokenizer(t *testing.T) *WordPieceTokenizer {
	t.Helper()
	tok := &WordPieceTokenizer{}
	require.NoError(t, tok.InitFromVocab(bertMiniVocab(), true))
	return tok
}

// createExtractorTestGGUF writes a metadata-only GGUF file and opens it.
func createExtractorTestGGUF(t *testing.T, meta map[string]any) *gguf.Reader {
	t.Helper()
	headerBuf := new(bytes.Buffer)
	headerBuf.WriteString("GGUF")
	_ = binary.Write(headerBuf, binary.LittleEndian, uint32(3))
	_ = binary.Write(headerBuf, binary.LittleEndian, uint64(0))
	_ = binary.Write(headerBuf, binary.LittleEndian, uint64(len(meta)))

	writeStr := func(buf *bytes.Buffer, s string) {
		_ = binary.Write(buf, binary.LittleEndian, uint64(len(s)))
		buf.WriteString(s)
	}

	for k, v := range meta {
		writeStr(headerBuf, k)
		switch val := v.(type) {
		case uint32:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(4))
			_ = binary.Write(headerBuf, binary.LittleEndian, val)
		case float32:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(6))
			_ = binary.Write(headerBuf, binary.LittleEndian, val)
		case string:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(8))
			writeStr(headerBuf, val)
		case []string:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(9))
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(8))
			_ = binary.Write(headerBuf, binary.LittleEndian, uint64(len(val)))
			for _, s := range val {
				writeStr(headerBuf, s)
			}
		case []float32:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(9))
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(6))
			_ = binary.Write(headerBuf, binary.LittleEndian, uint64(len(val)))
			for _, f := range val {
				_ = binary.Write(headerBuf, binary.LittleEndian, f)
			}
		case uint64:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(10))
			_ = binary.Write(headerBuf, binary.LittleEndian, val)
		default:
			require.Failf(t, "unsupported meta type", "%T", v)
		}
	}

	headerBytes := headerBuf.Bytes()
	const alignment = 32
	padding := (alignment - (len(headerBytes) % alignment)) % alignment
	headerBytes = append(headerBytes, make([]byte, padding)...)

	filePath := filepath.Join(t.TempDir(), "meta.gguf")
	require.NoError(t, os.WriteFile(filePath, headerBytes, 0644))

	reader, err := gguf.ParseFile(filePath)
	require.NoError(t, err)
	t.Cleanup(func() { reader.Close() })
	return reader
}

// writeTempFile writes content into a fresh temp dir and returns the path.
func writeTempFile(t *testing.T, name, content string) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), name)
	require.NoError(t, os.WriteFile(p, []byte(content), 0644))
	return p
}
