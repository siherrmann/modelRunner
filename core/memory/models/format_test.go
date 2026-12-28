package models

import (
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestFormatID_version(t *testing.T) {
	for id, want := range map[FormatID]int{FormatStore1: 1, FormatStore2: 2, "store/10": 10, "other": 0, "store/x": 0} {
		t.Run(string(id), func(t *testing.T) { assert.Equal(t, want, id.version()) })
	}
}

func TestFormatInfo_Encode(t *testing.T) {
	t.Run("one line", func(t *testing.T) {
		enc, err := FormatInfo{ID: FormatStore2, Tokenizer: "abc123", Dim: 64}.Encode()
		require.NoError(t, err)
		require.Equal(t, "gpuer-memory store/2 tokenizer=abc123 dim=64\n", string(enc))
	})
	t.Run("golden bytes", func(t *testing.T) {
		f, err := FormatInfo{ID: FormatStore2, Tokenizer: "tok-9f2c", Dim: 64}.Encode()
		require.NoError(t, err)
		golden(t, "wal/format_file", f)
	})
	t.Run("rejects invalid fields", func(t *testing.T) {
		for _, bad := range []FormatInfo{{ID: "", Tokenizer: "a", Dim: 1}, {ID: "store/2", Tokenizer: "a b", Dim: 1}, {ID: "store/2", Tokenizer: "", Dim: 1}, {ID: "store/2", Tokenizer: "a", Dim: 0}} {
			_, err := bad.Encode()
			assert.Error(t, err, "Encode(%+v) accepted", bad)
		}
	})
}

func TestParseFormat(t *testing.T) {
	t.Run("reads what Encode writes", func(t *testing.T) {
		want := FormatInfo{ID: FormatStore2, Tokenizer: "abc123", Dim: 64}
		enc, err := want.Encode()
		require.NoError(t, err)
		got, err := ParseFormat(enc)
		require.NoError(t, err)
		assert.Equal(t, want, got)
	})
	t.Run("rejects malformed lines", func(t *testing.T) {
		for _, bad := range []string{"", "gpuer-memory", "x store/2 tokenizer=a dim=1", "gpuer-memory store/2 tokenizer=a", "gpuer-memory store/2 tokenizer= dim=1", "gpuer-memory store/2 tokenizer=a dim=0", "gpuer-memory store/2 tokenizer=a dim=x", "gpuer-memory store/2 tokenizer=a dim=1 extra", "gpuer-memory store/2 tokenizer=a dim=1\nsecond"} {
			_, err := ParseFormat([]byte(bad))
			assert.Error(t, err, "ParseFormat(%q) accepted", bad)
		}
	})
}

func TestFormatError_Error(t *testing.T) {
	t.Run("directory, found, wanted and hint", func(t *testing.T) {
		e := &FormatError{Dir: "d", Found: "f", Want: "w", Hint: "h"}
		assert.Equal(t, "memory directory d: format f; this build reads w only; h", e.Error())
	})
}

func TestFormatError_Is(t *testing.T) {
	t.Run("matches ErrFormat only", func(t *testing.T) {
		assert.True(t, errors.Is(&FormatError{}, ErrFormat))
		assert.False(t, errors.Is(&FormatError{}, ErrWALCorrupt))
	})
}

func TestLegacyFormatError(t *testing.T) {
	t.Run("names the marker and tells to re-ingest", func(t *testing.T) {
		e := LegacyFormatError("d", "registry.json")
		assert.Equal(t, "d", e.Dir)
		assert.Contains(t, e.Found, "registry.json")
		assert.Equal(t, string(FormatStore2), e.Want)
		assert.Equal(t, reingestHint, e.Hint)
	})
}

func TestFormatCheck(t *testing.T) {
	want := FormatInfo{ID: FormatStore2, Tokenizer: "tokA", Dim: 64}
	t.Run("matching format", func(t *testing.T) {
		ok, err := want.Encode()
		require.NoError(t, err)
		assert.NoError(t, FormatCheck("d", ok, nil, "", want))
	})
	// legacy directory: the exact user-facing message of design 3.7
	t.Run("legacy directory", func(t *testing.T) {
		err := FormatCheck(`E:\mem\alice`, nil, nil, "endless.json", want)
		var fe *FormatError
		require.ErrorAs(t, err, &fe)
		require.ErrorIs(t, err, ErrFormat)
		for _, frag := range []string{`memory directory E:\mem\alice: format store/1 was written by memory <=V2.W3`, "found endless.json", "this build reads store/2 only", "create a new directory and re-ingest (brain.Endless.SyncAtoms)"} {
			assert.Contains(t, err.Error(), frag)
		}
	})
	encode := func(t *testing.T, f FormatInfo) []byte {
		b, err := f.Encode()
		require.NoError(t, err)
		return b
	}
	for _, c := range []struct {
		name, frag string
		found      FormatInfo
	}{
		{"tokenizer mismatch", "tokB", FormatInfo{ID: FormatStore2, Tokenizer: "tokB", Dim: 64}},
		{"dim mismatch", "dim=32", FormatInfo{ID: FormatStore2, Tokenizer: "tokA", Dim: 32}},
		{"newer format", "newer build", FormatInfo{ID: "store/3", Tokenizer: "tokA", Dim: 64}},
		{"newer format with two digits", "newer build", FormatInfo{ID: "store/10", Tokenizer: "tokA", Dim: 64}},
	} {
		t.Run(c.name, func(t *testing.T) {
			err := FormatCheck("d", encode(t, c.found), nil, "", want)
			require.ErrorIs(t, err, ErrFormat)
			assert.Contains(t, err.Error(), c.frag)
		})
	}
	t.Run("junk", func(t *testing.T) {
		err := FormatCheck("d", []byte("junk"), nil, "", want)
		require.ErrorIs(t, err, ErrFormat)
		assert.Contains(t, err.Error(), "unreadable")
	})
	t.Run("read error", func(t *testing.T) {
		err := FormatCheck("d", encode(t, want), errors.New("disk gone"), "", want)
		require.ErrorIs(t, err, ErrFormat)
		assert.Contains(t, err.Error(), "disk gone")
	})
	t.Run("missing FORMAT in a non-legacy directory", func(t *testing.T) {
		assert.ErrorIs(t, FormatCheck("d", nil, nil, "", want), ErrFormat)
	})
}

func TestStoreExtra_MarshalJSON(t *testing.T) {
	t.Run("always writes the current version", func(t *testing.T) {
		b, err := StoreExtra{Ver: 0}.MarshalJSON()
		require.NoError(t, err)
		assert.Contains(t, string(b), `"ver":1`)
	})
}

func TestStoreExtra_Encode(t *testing.T) {
	t.Run("fixed field order", func(t *testing.T) {
		enc, err := StoreExtra{WAL: WALPos{Seg: 4, Off: 99}, TombstoneEpoch: 12, AffinityGen: 3, FillerCkpt: []byte("ckpt")}.Encode()
		require.NoError(t, err)
		require.Contains(t, string(enc), `{"ver":1,"wal":{"seg":4,"off":99},"tombstoneEpoch":12,"affinityGen":3,"fillerCkpt":`, "field order changed")
	})
	t.Run("golden bytes", func(t *testing.T) {
		x, err := StoreExtra{WAL: WALPos{Seg: 3, Off: 4096}, TombstoneEpoch: 6, AffinityGen: 2, FillerCkpt: []byte{9, 9}}.Encode()
		require.NoError(t, err)
		golden(t, "wal/manifest_extra", x)
	})
}

func TestDecodeStoreExtra(t *testing.T) {
	t.Run("round trip", func(t *testing.T) {
		x := StoreExtra{WAL: WALPos{Seg: 4, Off: 99}, TombstoneEpoch: 12, AffinityGen: 3, FillerCkpt: []byte("ckpt")}
		enc, err := x.Encode()
		require.NoError(t, err)
		y, err := DecodeStoreExtra(enc)
		require.NoError(t, err)
		x.Ver = ExtraVer
		assert.Equal(t, x, y)
	})
	t.Run("empty", func(t *testing.T) {
		z, err := DecodeStoreExtra(nil)
		require.NoError(t, err)
		assert.Equal(t, ExtraVer, z.Ver)
		assert.Equal(t, WALPos{}, z.WAL)
	})
	t.Run("appended fields of a newer writer are ignored", func(t *testing.T) {
		n, err := DecodeStoreExtra([]byte(`{"ver":2,"wal":{"seg":1,"off":2},"tombstoneEpoch":0,"affinityGen":0,"future":[1,2]}`))
		require.NoError(t, err)
		assert.Equal(t, uint64(2), n.WAL.Off)
		assert.Equal(t, 2, n.Ver)
	})
	t.Run("rejects", func(t *testing.T) {
		for _, bad := range []string{`{"wal":{}}`, `not json`} {
			_, err := DecodeStoreExtra([]byte(bad))
			assert.Error(t, err, bad)
		}
	})
}

func TestBadWord(t *testing.T) {
	t.Run("white space and control characters", func(t *testing.T) {
		for _, w := range []string{"a b", "a\n", "\t", "a\x00", "a\u00a0b"} {
			assert.True(t, badWord(w), "%q", w)
		}
		for _, w := range []string{"", "store/2", "grüße"} {
			assert.False(t, badWord(w), "%q", w)
		}
	})
}
