package text

import (
	"encoding/binary"
	"encoding/json"
	"os"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// charsmapFixtureDir holds the raw precompiled_charsmap bytes extracted from a
// real downloaded microsoft/deberta-v3-small spm.model, plus real
// sentencepiece-library-computed normalize() references. It lives in the
// module's .cache (not committed); tests that need it skip when it is absent.
const charsmapFixtureDir = "../../../.cache/grapher-models/deberta-v3-small"

type normalizeRefCase struct {
	Input      string   `json:"input"`
	Normalized string   `json:"normalized"`
	Pieces     []string `json:"pieces"`
	IDs        []int    `json:"ids"`
}

func loadCharsmapFixture(t *testing.T) *charsmapNormalizer {
	t.Helper()
	blob, err := os.ReadFile(charsmapFixtureDir + "/charsmap.bin")
	if err != nil {
		t.Skipf("skipping: no charsmap fixture at %s (%v)", charsmapFixtureDir, err)
	}
	norm, err := newCharsmapNormalizer(blob)
	require.NoError(t, err)
	return norm
}

func loadNormalizeReference(t *testing.T) []normalizeRefCase {
	t.Helper()
	data, err := os.ReadFile(charsmapFixtureDir + "/normalize_reference.json")
	require.NoError(t, err)
	var cases []normalizeRefCase
	require.NoError(t, json.Unmarshal(data, &cases))
	return cases
}

func Test_newDartsTrie(t *testing.T) {
	t.Run("rejects a blob that is not a multiple of four", func(t *testing.T) {
		tr, err := newDartsTrie([]byte{1, 2, 3})
		assert.ErrorContains(t, err, "not a multiple of 4")
		assert.Nil(t, tr)
	})
	t.Run("empty blob gives an empty trie", func(t *testing.T) {
		tr, err := newDartsTrie(nil)
		require.NoError(t, err)
		assert.Empty(t, tr.units)
	})
	t.Run("units are read little endian", func(t *testing.T) {
		blob := make([]byte, 8)
		binary.LittleEndian.PutUint32(blob, 0x01020304)
		binary.LittleEndian.PutUint32(blob[4:], 7)
		tr, err := newDartsTrie(blob)
		require.NoError(t, err)
		assert.Equal(t, []uint32{0x01020304, 7}, tr.units)
	})
}

func Test_unitHasLeaf(t *testing.T) {
	tests := []struct {
		name string
		u    uint32
		want bool
	}{
		{"bit 8 set", 1 << 8, true},
		{"zero", 0, false},
		{"other bits only", 0xFFFFFEFF, false},
		{"all bits", 0xFFFFFFFF, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, unitHasLeaf(tt.u))
		})
	}
}

func Test_unitValue(t *testing.T) {
	tests := []struct {
		name string
		u    uint32
		want uint32
	}{
		{"plain", 42, 42},
		{"sign bit is masked", 1<<31 | 42, 42},
		{"maximum", 0xFFFFFFFF, 0x7FFFFFFF},
		{"zero", 0, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, unitValue(tt.u))
		})
	}
}

func Test_unitLabel(t *testing.T) {
	tests := []struct {
		name string
		u    uint32
		want uint32
	}{
		{"low byte", 0x161, 0x61},
		{"keeps the sign bit", 1<<31 | 0x61, 1<<31 | 0x61},
		{"ignores middle bits", 0x7FFFFF00, 0},
		{"zero", 0, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, unitLabel(tt.u))
		})
	}
}

func Test_unitOffset(t *testing.T) {
	tests := []struct {
		name string
		u    uint32
		want uint32
	}{
		{"plain offset", 3 << 10, 3},
		{"extended offset shifts by eight", 3<<10 | 1<<9, 3 << 8},
		{"zero", 0, 0},
		{"leaf and label bits are ignored", 5<<10 | 1<<8 | 0x61, 5},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, unitOffset(tt.u))
		})
	}
}

func TestDartsTrie_commonPrefixSearch(t *testing.T) {
	tr, err := newDartsTrie(dartsBlobFor(map[string]uint32{"a": 10, "ab": 11, "abc": 12, "é": 13}))
	require.NoError(t, err)

	t.Run("returns every prefix match shortest first", func(t *testing.T) {
		got := tr.commonPrefixSearch([]byte("abcd"))
		assert.Equal(t, []trieMatch{{1, 10}, {2, 11}, {3, 12}}, got)
	})
	t.Run("partial path yields the shorter matches only", func(t *testing.T) {
		assert.Equal(t, []trieMatch{{1, 10}}, tr.commonPrefixSearch([]byte("ax")))
	})
	t.Run("exact key", func(t *testing.T) {
		assert.Equal(t, []trieMatch{{1, 10}, {2, 11}}, tr.commonPrefixSearch([]byte("ab")))
	})
	t.Run("multibyte key reports byte length", func(t *testing.T) {
		assert.Equal(t, []trieMatch{{2, 13}}, tr.commonPrefixSearch([]byte("éx")))
	})
	t.Run("no match", func(t *testing.T) {
		assert.Empty(t, tr.commonPrefixSearch([]byte("zzz")))
	})
	t.Run("empty key", func(t *testing.T) {
		assert.Nil(t, tr.commonPrefixSearch(nil))
	})
	t.Run("empty trie", func(t *testing.T) {
		assert.Nil(t, (&dartsTrie{}).commonPrefixSearch([]byte("a")))
	})
	t.Run("positions outside the array stop the search", func(t *testing.T) {
		small := &dartsTrie{units: []uint32{1 << 10}}
		assert.Empty(t, small.commonPrefixSearch([]byte{0x7f}))
	})
	t.Run("leaf pointing outside the array stops the search", func(t *testing.T) {
		units := make([]uint32, 4)
		units[1] = 1 | 1<<8 | uint32(100)<<10 // label 1, leaf flag, offset 100
		small := &dartsTrie{units: units}
		assert.Empty(t, small.commonPrefixSearch([]byte{1}))
	})
}

func Test_newIdentityNormalizer(t *testing.T) {
	t.Run("has an empty trie and passes text through", func(t *testing.T) {
		n := newIdentityNormalizer()
		require.NotNil(t, n)
		require.NotNil(t, n.trie)
		assert.Empty(t, n.trie.units)
		assert.Empty(t, n.normalized)
		assert.Equal(t, "Éa", n.Normalize("Éa", false, false, false))
	})
}

func Test_newCharsmapNormalizer(t *testing.T) {
	t.Run("valid blob", func(t *testing.T) {
		n, err := newCharsmapNormalizer(charsmapBlobFor(map[string]string{"A": "a"}))
		require.NoError(t, err)
		assert.NotEmpty(t, n.trie.units)
		assert.Equal(t, []byte("a\x00"), n.normalized)
	})
	t.Run("rejects malformed blobs", func(t *testing.T) {
		tooBig := make([]byte, 8)
		binary.LittleEndian.PutUint32(tooBig, 100)
		unaligned := []byte{3, 0, 0, 0, 1, 2, 3, 0}
		tests := []struct {
			name string
			blob []byte
			msg  string
		}{
			{"nil", nil, "too short"},
			{"exactly four bytes", []byte{0, 0, 0, 0}, "too short"},
			{"trie size beyond blob", tooBig, "exceeds blob size"},
			{"unaligned trie", unaligned, "not a multiple of 4"},
			{"missing nul terminator", []byte{0, 0, 0, 0, 'x'}, "NUL-terminated"},
			{"empty normalized block", []byte{4, 0, 0, 0, 0, 0, 0, 0}, "NUL-terminated"},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				n, err := newCharsmapNormalizer(tt.blob)
				assert.ErrorContains(t, err, tt.msg)
				assert.Nil(t, n)
			})
		}
	})
	t.Run("short garbage blob is rejected", func(t *testing.T) {
		_, err := newCharsmapNormalizer([]byte{1, 2, 3, 4, 5})
		assert.ErrorContains(t, err, "exceeds blob size")
	})
}

func TestCharsmapNormalizer_normalizePrefix(t *testing.T) {
	n := newTestCharsmap(t)
	tests := []struct {
		name     string
		in       string
		want     string
		consumed int
	}{
		{"empty", "", "", 0},
		{"mapped key", "Axyz", "a", 1},
		{"longest match wins", "abc", "X", 2},
		{"shorter key when longer does not match", "ac", "a", 1},
		{"multibyte key", "ét", "e", 2},
		{"unmapped ascii passes through", "zed", "z", 1},
		{"unmapped multibyte rune passes through", "üx", "ü", 2},
		{"invalid utf8 becomes the replacement rune", "\xffa", "�", 1},
		{"truncated utf8 becomes the replacement rune", "\xc3", "�", 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, consumed := n.normalizePrefix([]byte(tt.in))
			assert.Equal(t, tt.want, got)
			assert.Equal(t, tt.consumed, consumed)
		})
	}
	t.Run("value outside the normalized block falls back to passthrough", func(t *testing.T) {
		bad := &charsmapNormalizer{
			trie:       &dartsTrie{units: dartsUnitsFor(map[string]uint32{"q": 99})},
			normalized: []byte("x\x00"),
		}
		got, consumed := bad.normalizePrefix([]byte("q"))
		assert.Equal(t, "q", got)
		assert.Equal(t, 1, consumed)
	})
	t.Run("identity normalizer", func(t *testing.T) {
		got, consumed := newIdentityNormalizer().normalizePrefix([]byte("é"))
		assert.Equal(t, "é", got)
		assert.Equal(t, 2, consumed)
	})
}

func TestCharsmapNormalizer_Normalize(t *testing.T) {
	n := newTestCharsmap(t)
	tests := []struct {
		name                 string
		in                   string
		dummy, strip, escape bool
		want                 string
	}{
		{"empty input", "", true, true, true, ""},
		{"dummy prefix and escaping", "Hello", true, true, true, "▁Hello"},
		{"rule application", "A b", true, true, true, "▁a▁b"},
		{"leading and trailing whitespace stripped", "  hi  ", true, true, true, "▁hi"},
		{"repeated whitespace collapsed", "a   b", true, true, true, "▁a▁b"},
		{"only whitespace", "   ", true, true, true, ""},
		{"no dummy prefix", "a b", false, true, true, "a▁b"},
		{"no escaping", "a b", true, true, false, " a b"},
		{"keep extra whitespace", "a  b", false, false, false, "a  b"},
		{"keep whitespace only input", "  ", false, false, true, "▁▁"},
		{"non breaking space maps to space", "a b", true, true, true, "▁a▁b"},
		{"accent folding", "café", true, true, true, "▁cafe"},
		{"multi byte rule", "ab", true, true, true, "▁X"},
		{"invalid utf8", "\xff", true, true, true, "▁�"},
		{"trailing whitespace is trimmed after rules", "a ", true, true, true, "▁a"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, n.Normalize(tt.in, tt.dummy, tt.strip, tt.escape))
		})
	}
	t.Run("identity normalizer only does whitespace handling", func(t *testing.T) {
		assert.Equal(t, "▁A▁b", newIdentityNormalizer().Normalize(" A  b ", true, true, true))
	})
	t.Run("matches real sentencepiece", func(t *testing.T) {
		norm := loadCharsmapFixture(t)
		cases := loadNormalizeReference(t)
		require.NotEmpty(t, cases)
		for _, c := range cases {
			assert.Equal(t, c.Normalized, norm.Normalize(c.Input, true, true, true), "input: %q", c.Input)
		}
	})
	t.Run("real charsmap handles empty input", func(t *testing.T) {
		norm := loadCharsmapFixture(t)
		assert.Equal(t, "", norm.Normalize("", true, true, true))
	})
}
