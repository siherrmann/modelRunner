package text

import (
	"encoding/json"
	"math"
	"os"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/encoding/protowire"
)

func loadUnigramFixture(t *testing.T) *UnigramTokenizer {
	t.Helper()
	data, err := os.ReadFile(SPM_FIXTURE_PATH)
	if err != nil {
		t.Skipf("skipping: no spm.model fixture at %s (%v)", SPM_FIXTURE_PATH, err)
	}
	tok, err := LoadUnigramTokenizerFromSPM(data)
	require.NoError(t, err)
	return tok
}

// newViterbiUnigram: 0 unk, 1 sp(-1), 2 a(-1), 3 b(-1), 4 ab(-5), 5 sp-a(-1), 6 sp-ab(-10); no cls/sep.
func newViterbiUnigram(t *testing.T) *UnigramTokenizer {
	t.Helper()
	pieces := []spmPiece{
		{Piece: "<unk>", Type: SPM_TYPE_UNKNOWN},
		{Piece: "▁", Score: -1, Type: SPM_TYPE_NORMAL},
		{Piece: "a", Score: -1, Type: SPM_TYPE_NORMAL},
		{Piece: "b", Score: -1, Type: SPM_TYPE_NORMAL},
		{Piece: "ab", Score: -5, Type: SPM_TYPE_NORMAL},
		{Piece: "▁a", Score: -1, Type: SPM_TYPE_NORMAL},
		{Piece: "▁ab", Score: -10, Type: SPM_TYPE_NORMAL},
	}
	tok, err := LoadUnigramTokenizerFromSPM(buildIdentitySPM(pieces, true))
	require.NoError(t, err)
	return tok
}

// newByteFallbackUnigram: 0 unk, 1 sp, 2 a, 3 <0xC3>, 4 <0xA9> with byte fallback on.
func newByteFallbackUnigram(t *testing.T) *UnigramTokenizer {
	t.Helper()
	pieces := []spmPiece{
		{Piece: "<unk>", Type: SPM_TYPE_UNKNOWN},
		{Piece: "▁", Score: -1, Type: SPM_TYPE_NORMAL},
		{Piece: "a", Score: -1, Type: SPM_TYPE_NORMAL},
		{Piece: "<0xC3>", Type: 6},
		{Piece: "<0xA9>", Type: 6},
	}
	data := buildSPM(pieces,
		map[protowire.Number]uint64{3: 1, 35: 1},
		map[protowire.Number]uint64{3: 1, 4: 1, 5: 1}, nil)
	tok, err := LoadUnigramTokenizerFromSPM(data)
	require.NoError(t, err)
	return tok
}

func pieceStrings(tok *UnigramTokenizer, ids []int32) []string {
	out := make([]string, len(ids))
	for i, id := range ids {
		out[i] = tok.LookupID(id)
	}
	return out
}

func TestLoadUnigramTokenizerFromSPM(t *testing.T) {
	t.Run("loads pieces scores and types", func(t *testing.T) {
		tok := newTestUnigram(t)
		assert.Equal(t, 11, tok.VocabSize())
		assert.Equal(t, "▁hi", tok.pieces[3])
		assert.EqualValues(t, -1, tok.scores[3])
		assert.Equal(t, SPM_TYPE_CONTROL, tok.types[1])
		assert.Equal(t, int32(3), tok.tokenToID["▁hi"])
	})
	t.Run("a missing charsmap is the identity normalizer", func(t *testing.T) {
		tok := newTestUnigram(t)
		ids, err := tok.Encode("hi there", false, false)
		require.NoError(t, err)
		assert.Equal(t, []string{"▁hi", "▁there"}, pieceStrings(tok, ids))
	})
	t.Run("identity normalization does not fold full width letters", func(t *testing.T) {
		pieces := []spmPiece{
			{Piece: "<unk>", Type: SPM_TYPE_UNKNOWN},
			{Piece: "▁", Score: -5, Type: SPM_TYPE_NORMAL},
			{Piece: "A", Score: -1, Type: SPM_TYPE_NORMAL},
		}
		tok, err := LoadUnigramTokenizerFromSPM(buildIdentitySPM(pieces, true))
		require.NoError(t, err)

		ids, err := tok.Encode("Ａ", false, false)
		require.NoError(t, err)
		require.Len(t, ids, 2)
		assert.Equal(t, "▁", tok.LookupID(ids[0]))
		assert.Equal(t, tok.UnkID(), ids[1])

		ids, err = tok.Encode("A", false, false)
		require.NoError(t, err)
		assert.Equal(t, []string{"▁", "A"}, pieceStrings(tok, ids))
	})
	t.Run("a precompiled charsmap is applied", func(t *testing.T) {
		charsmap := charsmapBlobFor(map[string]string{"Ｈ": "h"})
		data := buildSPM(unigramTestPieces(),
			map[protowire.Number]uint64{3: 1},
			map[protowire.Number]uint64{3: 1, 4: 1, 5: 1}, charsmap)
		tok, err := LoadUnigramTokenizerFromSPM(data)
		require.NoError(t, err)
		ids, err := tok.Encode("Ｈi", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{3}, ids)
	})
	t.Run("special pieces are recognised", func(t *testing.T) {
		tok := newTestUnigram(t)
		assert.Equal(t, int32(1), tok.clsID)
		assert.Equal(t, int32(2), tok.sepID)
		assert.Equal(t, int32(10), tok.maskID)
	})
	t.Run("bert style special pieces", func(t *testing.T) {
		pieces := []spmPiece{
			{Piece: "<unk>", Type: SPM_TYPE_UNKNOWN},
			{Piece: "[CLS]", Type: SPM_TYPE_CONTROL},
			{Piece: "[SEP]", Type: SPM_TYPE_CONTROL},
			{Piece: "<mask>", Type: SPM_TYPE_CONTROL},
		}
		tok, err := LoadUnigramTokenizerFromSPM(buildIdentitySPM(pieces, true))
		require.NoError(t, err)
		assert.Equal(t, int32(1), tok.ClsID())
		assert.Equal(t, int32(2), tok.SepID())
		assert.Equal(t, int32(3), tok.MaskID())
	})
	t.Run("missing special pieces stay minus one", func(t *testing.T) {
		tok := newViterbiUnigram(t)
		assert.Equal(t, int32(-1), tok.ClsID())
		assert.Equal(t, int32(-1), tok.SepID())
		assert.Equal(t, int32(-1), tok.MaskID())
	})
	t.Run("min score covers normal pieces only", func(t *testing.T) {
		tok := newTestUnigram(t)
		assert.EqualValues(t, -6, tok.minScore)
	})
	t.Run("min score is zero without normal pieces", func(t *testing.T) {
		pieces := []spmPiece{{Piece: "<unk>", Type: SPM_TYPE_UNKNOWN}}
		tok, err := LoadUnigramTokenizerFromSPM(buildIdentitySPM(pieces, true))
		require.NoError(t, err)
		assert.Equal(t, float32(0), tok.minScore)
		assert.False(t, math.IsInf(float64(tok.minScore), 0))
	})
	t.Run("only normal and user defined pieces enter the trie", func(t *testing.T) {
		tok := newTestUnigram(t)
		assert.NotEmpty(t, tok.trie.commonPrefixMatches([]byte("<x>")))
		assert.NotEmpty(t, tok.trie.commonPrefixMatches([]byte("hi")))
		assert.Empty(t, tok.trie.commonPrefixMatches([]byte("<s>")))
	})
	t.Run("byte fallback pieces are mapped", func(t *testing.T) {
		tok := newByteFallbackUnigram(t)
		assert.True(t, tok.byteFallback)
		assert.Equal(t, int32(3), tok.byteToID[0xC3])
		assert.Equal(t, int32(4), tok.byteToID[0xA9])
		assert.Equal(t, int32(-1), tok.byteToID[0x41])
	})
	t.Run("special token ids come from the trainer spec", func(t *testing.T) {
		data := buildSPM(unigramTestPieces(),
			map[protowire.Number]uint64{3: 1, 40: 0, 41: 1, 42: 2, 43: 4}, nil, nil)
		tok, err := LoadUnigramTokenizerFromSPM(data)
		require.NoError(t, err)
		assert.Equal(t, int32(4), tok.padID)
		assert.Equal(t, int32(1), tok.bosID)
		assert.Equal(t, int32(2), tok.eosID)
	})
	t.Run("rejects garbage", func(t *testing.T) {
		tok, err := LoadUnigramTokenizerFromSPM([]byte{0xFF, 0xFF, 0xFF})
		assert.ErrorContains(t, err, "LoadUnigramTokenizerFromSPM")
		assert.Nil(t, tok)
	})
	t.Run("rejects non unigram models", func(t *testing.T) {
		data := buildSPM(unigramTestPieces(), map[protowire.Number]uint64{3: 2}, nil, nil)
		_, err := LoadUnigramTokenizerFromSPM(data)
		assert.ErrorContains(t, err, "is not UNIGRAM")
	})
	t.Run("rejects a malformed charsmap", func(t *testing.T) {
		data := buildSPM(unigramTestPieces(), map[protowire.Number]uint64{3: 1}, nil, []byte{1, 2, 3, 4, 5})
		_, err := LoadUnigramTokenizerFromSPM(data)
		assert.ErrorContains(t, err, "exceeds blob size")
	})
	t.Run("empty model has an empty vocabulary", func(t *testing.T) {
		tok, err := LoadUnigramTokenizerFromSPM(nil)
		require.NoError(t, err)
		assert.Equal(t, 0, tok.VocabSize())
	})
	t.Run("special ids of the real deberta model", func(t *testing.T) {
		tok := loadUnigramFixture(t)
		assert.EqualValues(t, 1, tok.ClsID())
		assert.EqualValues(t, 2, tok.SepID())
		assert.EqualValues(t, 3, tok.UnkID())
		assert.EqualValues(t, 128000, tok.VocabSize())
	})
}

func Test_parseByteFallbackPiece(t *testing.T) {
	tests := []struct {
		name  string
		piece string
		want  byte
		ok    bool
	}{
		{"ascii", "<0x41>", 0x41, true},
		{"zero", "<0x00>", 0x00, true},
		{"max", "<0xFF>", 0xFF, true},
		{"lowercase hex", "<0x4a>", 0x4a, true},
		{"too short", "<0x4>", 0, false},
		{"too long", "<0x411>", 0, false},
		{"not hex", "<0xZZ>", 0, false},
		{"missing prefix", "0x41ab", 0, false},
		{"missing suffix", "<0x41]", 0, false},
		{"negative", "<0x-1>", 0, false},
		{"empty", "", 0, false},
		{"plain piece", "hello", 0, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b, ok := parseByteFallbackPiece(tt.piece)
			assert.Equal(t, tt.ok, ok)
			assert.Equal(t, tt.want, b)
		})
	}
}

func TestUnigramTokenizer_ClsID(t *testing.T) {
	t.Run("present", func(t *testing.T) { assert.Equal(t, int32(1), newTestUnigram(t).ClsID()) })
	t.Run("absent", func(t *testing.T) { assert.Equal(t, int32(-1), newViterbiUnigram(t).ClsID()) })
}

func TestUnigramTokenizer_SepID(t *testing.T) {
	t.Run("present", func(t *testing.T) { assert.Equal(t, int32(2), newTestUnigram(t).SepID()) })
	t.Run("absent", func(t *testing.T) { assert.Equal(t, int32(-1), newViterbiUnigram(t).SepID()) })
}

func TestUnigramTokenizer_MaskID(t *testing.T) {
	t.Run("present", func(t *testing.T) { assert.Equal(t, int32(10), newTestUnigram(t).MaskID()) })
	t.Run("absent", func(t *testing.T) { assert.Equal(t, int32(-1), newViterbiUnigram(t).MaskID()) })
}

func TestUnigramTokenizer_UnkID(t *testing.T) {
	t.Run("default from the trainer spec", func(t *testing.T) { assert.Equal(t, int32(0), newTestUnigram(t).UnkID()) })
	t.Run("custom unk id", func(t *testing.T) {
		data := buildSPM(unigramTestPieces(), map[protowire.Number]uint64{3: 1, 40: 5}, nil, nil)
		tok, err := LoadUnigramTokenizerFromSPM(data)
		require.NoError(t, err)
		assert.Equal(t, int32(5), tok.UnkID())
	})
}

func TestUnigramTokenizer_VocabSize(t *testing.T) {
	t.Run("counts pieces", func(t *testing.T) { assert.Equal(t, 11, newTestUnigram(t).VocabSize()) })
	t.Run("zero value", func(t *testing.T) { assert.Equal(t, 0, (&UnigramTokenizer{}).VocabSize()) })
}

func TestUnigramTokenizer_LookupToken(t *testing.T) {
	tok := newTestUnigram(t)
	tests := []struct {
		name  string
		token string
		want  int32
	}{
		{"normal", "▁hi", 3},
		{"control", "<s>", 1},
		{"unknown", "nope", -1},
		{"empty", "", -1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, tok.LookupToken(tt.token))
		})
	}
}

func TestUnigramTokenizer_LookupID(t *testing.T) {
	tok := newTestUnigram(t)
	tests := []struct {
		name string
		id   int32
		want string
	}{
		{"first", 0, "<unk>"},
		{"normal", 3, "▁hi"},
		{"last", 10, "[MASK]"},
		{"negative", -1, ""},
		{"past the end", 11, ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, tok.LookupID(tt.id))
		})
	}
}

func TestTrieNode_commonPrefixMatches(t *testing.T) {
	root := &trieNode{}
	root.insert("a", 1)
	root.insert("ab", 2)
	root.insert("abcd", 3)
	t.Run("every prefix token is reported", func(t *testing.T) {
		got := root.commonPrefixMatches([]byte("abcdef"))
		assert.Equal(t, []trieCommonMatch{{tokenID: 1, length: 1}, {tokenID: 2, length: 2}, {tokenID: 3, length: 4}}, got)
	})
	t.Run("stops where the trie ends", func(t *testing.T) {
		got := root.commonPrefixMatches([]byte("abx"))
		assert.Equal(t, []trieCommonMatch{{tokenID: 1, length: 1}, {tokenID: 2, length: 2}}, got)
	})
	t.Run("intermediate nodes without a token are skipped", func(t *testing.T) {
		got := root.commonPrefixMatches([]byte("abc"))
		assert.Len(t, got, 2)
	})
	t.Run("no match", func(t *testing.T) {
		assert.Empty(t, root.commonPrefixMatches([]byte("zzz")))
	})
	t.Run("empty key", func(t *testing.T) {
		assert.Empty(t, root.commonPrefixMatches(nil))
	})
	t.Run("multibyte tokens report byte lengths", func(t *testing.T) {
		r := &trieNode{}
		r.insert("▁hi", 5)
		got := r.commonPrefixMatches([]byte("▁hi!"))
		assert.Equal(t, []trieCommonMatch{{tokenID: 5, length: 5}}, got)
	})
}

func TestUnigramTokenizer_Encode(t *testing.T) {
	tok := newTestUnigram(t)
	t.Run("raw ids without framing", func(t *testing.T) {
		ids, err := tok.Encode("hi there", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{3, 4}, ids)
	})
	t.Run("cls and sep framing", func(t *testing.T) {
		ids, err := tok.Encode("hi there", true, true)
		require.NoError(t, err)
		assert.Equal(t, []int32{1, 3, 4, 2}, ids)
	})
	t.Run("cls only", func(t *testing.T) {
		ids, err := tok.Encode("hi", true, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{1, 3}, ids)
	})
	t.Run("sep only", func(t *testing.T) {
		ids, err := tok.Encode("hi", false, true)
		require.NoError(t, err)
		assert.Equal(t, []int32{3, 2}, ids)
	})
	t.Run("empty text", func(t *testing.T) {
		ids, err := tok.Encode("", false, false)
		require.NoError(t, err)
		assert.Empty(t, ids)
	})
	t.Run("empty text still gets framing", func(t *testing.T) {
		ids, err := tok.Encode("", true, true)
		require.NoError(t, err)
		assert.Equal(t, []int32{1, 2}, ids)
	})
	t.Run("a model without cls and sep skips the framing", func(t *testing.T) {
		v := newViterbiUnigram(t)
		framed, err := v.Encode("ab", true, true)
		require.NoError(t, err)
		raw, err := v.Encode("ab", false, false)
		require.NoError(t, err)
		assert.Equal(t, raw, framed)
	})
	t.Run("framing around the real deberta encoding", func(t *testing.T) {
		real := loadUnigramFixture(t)
		raw, err := real.Encode("Hello world", false, false)
		require.NoError(t, err)
		framed, err := real.Encode("Hello world", true, true)
		require.NoError(t, err)
		require.Len(t, framed, len(raw)+2)
		assert.EqualValues(t, real.ClsID(), framed[0])
		assert.EqualValues(t, real.SepID(), framed[len(framed)-1])
		assert.Equal(t, raw, framed[1:len(framed)-1])
	})
	t.Run("matches real sentencepiece", func(t *testing.T) {
		real := loadUnigramFixture(t)
		cases := loadNormalizeReference(t)
		require.NotEmpty(t, cases)
		for _, c := range cases {
			if c.Input == "" {
				continue
			}
			ids, err := real.Encode(c.Input, false, false)
			require.NoError(t, err)
			gotIDs := make([]int, len(ids))
			for i, id := range ids {
				gotIDs[i] = int(id)
			}
			assert.Equal(t, c.IDs, gotIDs, "token ids for %q", c.Input)
			assert.Equal(t, c.Pieces, pieceStrings(real, ids), "pieces for %q", c.Input)
		}
	})
	t.Run("longer real sentences", func(t *testing.T) {
		data, err := os.ReadFile(charsmapFixtureDir + "/longer_sentences.json")
		if err != nil {
			t.Skipf("skipping: no longer_sentences.json fixture (%v)", err)
		}
		var cases []normalizeRefCase
		require.NoError(t, json.Unmarshal(data, &cases))
		require.NotEmpty(t, cases)
		real := loadUnigramFixture(t)
		for _, c := range cases {
			ids, err := real.Encode(c.Input, false, false)
			require.NoError(t, err)
			gotIDs := make([]int, len(ids))
			for i, id := range ids {
				gotIDs[i] = int(id)
			}
			assert.Equal(t, c.IDs, gotIDs, c.Input)
		}
	})
	t.Run("matches pocket tts sentencepiece", func(t *testing.T) {
		const path = "../../../.cache/pocket-tts/tokenizer.model"
		data, err := os.ReadFile(path)
		if err != nil {
			t.Skipf("skipping: no Pocket TTS tokenizer at %s (%v)", path, err)
		}
		pocket, err := LoadUnigramTokenizerFromSPM(data)
		require.NoError(t, err)
		require.Equal(t, 4000, pocket.VocabSize())
		cases := []struct {
			text string
			want []int32
		}{
			{"Yes, the tests all pass.", []int32{713, 262, 265, 1115, 261, 317, 823, 263}},
			{"Hello world. I am Kyutai's Pocket TTS.", []int32{2994, 578, 263, 268, 686, 862, 327, 805, 1537, 264, 261, 1456, 603, 597, 602, 854, 640, 263}},
			{"Sure. The build finished about two minutes ago, and all of the tests are passing now.", []int32{2756, 263, 364, 779, 260, 1548, 278, 315, 434, 260, 833, 261, 971, 262, 269, 317, 272, 265, 1115, 261, 304, 823, 273, 372, 263}},
		}
		for _, c := range cases {
			t.Run(c.text, func(t *testing.T) {
				ids, err := pocket.Encode(c.text, false, false)
				require.NoError(t, err)
				assert.Equal(t, c.want, ids)
			})
		}
	})
}

func TestUnigramTokenizer_EncodePair(t *testing.T) {
	tok := newTestUnigram(t)
	t.Run("segments and type ids", func(t *testing.T) {
		ids, types, err := tok.EncodePair("hi", "there")
		require.NoError(t, err)
		assert.Equal(t, []int32{1, 3, 2, 4, 2}, ids)
		assert.Equal(t, []int32{0, 0, 0, 1, 1}, types)
	})
	t.Run("empty second segment", func(t *testing.T) {
		ids, types, err := tok.EncodePair("hi", "")
		require.NoError(t, err)
		assert.Equal(t, []int32{1, 3, 2, 2}, ids)
		assert.Equal(t, []int32{0, 0, 0, 1}, types)
	})
	t.Run("both empty", func(t *testing.T) {
		ids, types, err := tok.EncodePair("", "")
		require.NoError(t, err)
		assert.Equal(t, []int32{1, 2, 2}, ids)
		assert.Equal(t, []int32{0, 0, 1}, types)
	})
	t.Run("model without cls and sep", func(t *testing.T) {
		v := newViterbiUnigram(t)
		ids, types, err := v.EncodePair("ab", "a")
		require.NoError(t, err)
		assert.Equal(t, []int32{5, 3, 5}, ids)
		assert.Equal(t, []int32{0, 0, 1}, types)
	})
	t.Run("lengths always match", func(t *testing.T) {
		ids, types, err := tok.EncodePair("hi there", "hi")
		require.NoError(t, err)
		assert.Len(t, types, len(ids))
	})
	t.Run("real deberta pair layout", func(t *testing.T) {
		real := loadUnigramFixture(t)
		idsA, err := real.Encode("Hello", false, false)
		require.NoError(t, err)
		idsB, err := real.Encode("world", false, false)
		require.NoError(t, err)
		ids, types, err := real.EncodePair("Hello", "world")
		require.NoError(t, err)
		require.Len(t, ids, 1+len(idsA)+1+len(idsB)+1)
		require.Len(t, types, len(ids))
		assert.EqualValues(t, real.ClsID(), ids[0])
		assert.EqualValues(t, real.SepID(), ids[len(ids)-1])
		for i := 0; i < 1+len(idsA)+1; i++ {
			assert.EqualValues(t, 0, types[i])
		}
		for i := 1 + len(idsA) + 1; i < len(types); i++ {
			assert.EqualValues(t, 1, types[i])
		}
	})
}

func TestUnigramTokenizer_encodeRaw(t *testing.T) {
	t.Run("viterbi prefers the best total score over the longest piece", func(t *testing.T) {
		v := newViterbiUnigram(t)
		ids, err := v.encodeRaw("ab")
		require.NoError(t, err)
		assert.Equal(t, []string{"▁a", "b"}, pieceStrings(v, ids))
	})
	t.Run("whole piece wins when it scores best", func(t *testing.T) {
		tok := newTestUnigram(t)
		ids, err := tok.encodeRaw("hi")
		require.NoError(t, err)
		assert.Equal(t, []int32{3}, ids)
	})
	t.Run("empty and whitespace only inputs", func(t *testing.T) {
		tok := newTestUnigram(t)
		for _, in := range []string{"", "   "} {
			ids, err := tok.encodeRaw(in)
			require.NoError(t, err)
			assert.Nil(t, ids, in)
		}
	})
	t.Run("unknown characters become one unk each", func(t *testing.T) {
		tok := newTestUnigram(t)
		ids, err := tok.encodeRaw("hzz")
		require.NoError(t, err)
		assert.Equal(t, []int32{8, 0, 0}, ids)
	})
	t.Run("a multibyte unknown character is one unk", func(t *testing.T) {
		tok := newTestUnigram(t)
		ids, err := tok.encodeRaw("hé")
		require.NoError(t, err)
		assert.Equal(t, []int32{8, 0}, ids)
	})
	t.Run("invalid utf8 does not fail", func(t *testing.T) {
		tok := newTestUnigram(t)
		ids, err := tok.encodeRaw("h\xff")
		require.NoError(t, err)
		assert.Equal(t, []int32{8, 0}, ids)
	})
	t.Run("user defined pieces match", func(t *testing.T) {
		tok := newTestUnigram(t)
		ids, err := tok.encodeRaw("<x>")
		require.NoError(t, err)
		assert.Contains(t, ids, int32(9))
	})
	t.Run("control pieces are not matched from text", func(t *testing.T) {
		tok := newTestUnigram(t)
		ids, err := tok.encodeRaw("</s>")
		require.NoError(t, err)
		assert.NotContains(t, ids, int32(2))
	})
	t.Run("byte fallback expands unknown characters to byte pieces", func(t *testing.T) {
		tok := newByteFallbackUnigram(t)
		ids, err := tok.encodeRaw("aé")
		require.NoError(t, err)
		assert.Equal(t, []int32{1, 2, 3, 4}, ids)
	})
	t.Run("byte fallback without a byte piece yields unk for that byte", func(t *testing.T) {
		tok := newByteFallbackUnigram(t)
		ids, err := tok.encodeRaw("aÿ")
		require.NoError(t, err)
		assert.Equal(t, []int32{1, 2, 3, 0}, ids)
	})
	t.Run("without byte fallback the unk id is kept", func(t *testing.T) {
		tok := newViterbiUnigram(t)
		ids, err := tok.encodeRaw("aé")
		require.NoError(t, err)
		assert.Equal(t, []int32{5, 0}, ids)
	})
}
