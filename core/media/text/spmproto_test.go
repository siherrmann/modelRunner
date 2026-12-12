package text

import (
	"os"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/encoding/protowire"
)

// SPM_FIXTURE_PATH is a real downloaded microsoft/deberta-v3-small spm.model
// in the module's .cache (not committed). Tests using it skip when absent.
const SPM_FIXTURE_PATH = charsmapFixtureDir + "/spm.model"

func loadSPMFixture(t *testing.T) *spmModel {
	t.Helper()
	data, err := os.ReadFile(SPM_FIXTURE_PATH)
	if err != nil {
		t.Skipf("skipping: no spm.model fixture at %s (%v)", SPM_FIXTURE_PATH, err)
	}
	m, err := parseSPMModel(data)
	require.NoError(t, err)
	return m
}

// truncatedField is a tag for field num of the given wire type with no payload bytes
// after a continuation byte, so consuming the value fails.
func truncatedField(num protowire.Number, typ protowire.Type) []byte {
	b := protowire.AppendTag(nil, num, typ)
	switch typ {
	case protowire.BytesType:
		return append(b, 0x05, 'x') // length 5 but only one byte
	case protowire.Fixed32Type:
		return append(b, 0x01, 0x02)
	default:
		return append(b, 0x80)
	}
}

func Test_parseSPMModel(t *testing.T) {
	t.Run("empty input is valid with defaults", func(t *testing.T) {
		m, err := parseSPMModel(nil)
		require.NoError(t, err)
		assert.Empty(t, m.Pieces)
		assert.EqualValues(t, 1, m.ModelType)
		assert.EqualValues(t, 0, m.UnkID)
		assert.EqualValues(t, 1, m.BosID)
		assert.EqualValues(t, 2, m.EosID)
		assert.EqualValues(t, -1, m.PadID)
		assert.False(t, m.ByteFallback)
		assert.True(t, m.AddDummyPrefix)
		assert.True(t, m.RemoveExtraWhitespaces)
		assert.True(t, m.EscapeWhitespaces)
		assert.Empty(t, m.PrecompiledCharsmap)
	})
	t.Run("rejects garbage", func(t *testing.T) {
		_, err := parseSPMModel([]byte{0xFF, 0xFF, 0xFF, 0xFF, 0xFF})
		assert.ErrorContains(t, err, "spm: bad top-level tag")
	})
	t.Run("parses pieces in order", func(t *testing.T) {
		pieces := []spmPiece{
			{Piece: "<unk>", Score: 0, Type: 2},
			{Piece: "▁hello", Score: -2.5, Type: 1},
			{Piece: "<0x41>", Score: 0, Type: 6},
		}
		m, err := parseSPMModel(buildSPM(pieces, nil, nil, nil))
		require.NoError(t, err)
		assert.Equal(t, pieces, m.Pieces)
	})
	t.Run("parses trainer spec", func(t *testing.T) {
		data := buildSPM(nil, map[protowire.Number]uint64{3: 2, 35: 1, 40: 5, 41: 6, 42: 7, 43: 8}, nil, nil)
		m, err := parseSPMModel(data)
		require.NoError(t, err)
		assert.EqualValues(t, 2, m.ModelType)
		assert.True(t, m.ByteFallback)
		assert.EqualValues(t, 5, m.UnkID)
		assert.EqualValues(t, 6, m.BosID)
		assert.EqualValues(t, 7, m.EosID)
		assert.EqualValues(t, 8, m.PadID)
	})
	t.Run("parses normalizer spec", func(t *testing.T) {
		data := buildSPM(nil, nil, map[protowire.Number]uint64{3: 0, 4: 0, 5: 0}, []byte{1, 2, 3})
		m, err := parseSPMModel(data)
		require.NoError(t, err)
		assert.Equal(t, []byte{1, 2, 3}, m.PrecompiledCharsmap)
		assert.False(t, m.AddDummyPrefix)
		assert.False(t, m.RemoveExtraWhitespaces)
		assert.False(t, m.EscapeWhitespaces)
	})
	t.Run("skips unknown top-level fields", func(t *testing.T) {
		var data []byte
		data = protowire.AppendTag(data, 9, protowire.VarintType)
		data = protowire.AppendVarint(data, 7)
		data = protowire.AppendTag(data, 10, protowire.BytesType)
		data = protowire.AppendString(data, "ignored")
		data = append(data, buildSPM([]spmPiece{{Piece: "a", Type: 1}}, nil, nil, nil)...)
		m, err := parseSPMModel(data)
		require.NoError(t, err)
		require.Len(t, m.Pieces, 1)
		assert.Equal(t, "a", m.Pieces[0].Piece)
	})
	t.Run("reports malformed sections", func(t *testing.T) {
		badPiece := protowire.AppendTag(nil, 1, protowire.BytesType)
		badPiece = protowire.AppendBytes(badPiece, truncatedField(2, protowire.Fixed32Type))
		badTrainer := protowire.AppendTag(nil, 2, protowire.BytesType)
		badTrainer = protowire.AppendBytes(badTrainer, truncatedField(3, protowire.VarintType))
		badNorm := protowire.AppendTag(nil, 3, protowire.BytesType)
		badNorm = protowire.AppendBytes(badNorm, truncatedField(3, protowire.VarintType))
		tests := []struct {
			name string
			data []byte
			msg  string
		}{
			{"truncated pieces entry", truncatedField(1, protowire.BytesType), "bad pieces entry"},
			{"truncated trainer spec", truncatedField(2, protowire.BytesType), "bad trainer_spec"},
			{"truncated normalizer spec", truncatedField(3, protowire.BytesType), "bad normalizer_spec"},
			{"truncated unknown field", truncatedField(9, protowire.VarintType), "bad top-level field 9"},
			{"malformed piece body", badPiece, "bad piece.score"},
			{"malformed trainer body", badTrainer, "bad trainer_spec.model_type"},
			{"malformed normalizer body", badNorm, "bad normalizer_spec.add_dummy_prefix"},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				m, err := parseSPMModel(tt.data)
				assert.ErrorContains(t, err, tt.msg)
				assert.Nil(t, m)
			})
		}
	})
	t.Run("matches the real sentencepiece library", func(t *testing.T) {
		m := loadSPMFixture(t)
		require.Len(t, m.Pieces, 128000)
		assert.EqualValues(t, 1, m.ModelType)
		assert.True(t, m.ByteFallback)
		assert.EqualValues(t, 3, m.UnkID)
		assert.EqualValues(t, 1, m.BosID)
		assert.EqualValues(t, 2, m.EosID)
		assert.EqualValues(t, 0, m.PadID)
		want := map[int]string{0: "[PAD]", 1: "[CLS]", 2: "[SEP]", 3: "[UNK]", 4: "<0x00>", 100: "<0x60>", 103: "<0x63>"}
		for id, piece := range want {
			assert.Equal(t, piece, m.Pieces[id].Piece, "piece %d", id)
		}
		require.NotEmpty(t, m.PrecompiledCharsmap)
		assert.True(t, m.AddDummyPrefix)
		assert.True(t, m.RemoveExtraWhitespaces)
		assert.True(t, m.EscapeWhitespaces)
	})
}

func Test_parseSPMPiece(t *testing.T) {
	t.Run("full piece", func(t *testing.T) {
		p, err := parseSPMPiece(spmPieceBytes(spmPiece{Piece: "ab", Score: -1.5, Type: 4}))
		require.NoError(t, err)
		assert.Equal(t, spmPiece{Piece: "ab", Score: -1.5, Type: 4}, p)
	})
	t.Run("empty input defaults to type normal", func(t *testing.T) {
		p, err := parseSPMPiece(nil)
		require.NoError(t, err)
		assert.Equal(t, spmPiece{Type: 1}, p)
	})
	t.Run("type defaults to normal when absent", func(t *testing.T) {
		b := protowire.AppendTag(nil, 1, protowire.BytesType)
		b = protowire.AppendString(b, "x")
		p, err := parseSPMPiece(b)
		require.NoError(t, err)
		assert.EqualValues(t, 1, p.Type)
		assert.Equal(t, "x", p.Piece)
	})
	t.Run("skips unknown fields", func(t *testing.T) {
		b := protowire.AppendTag(nil, 9, protowire.Fixed64Type)
		b = protowire.AppendFixed64(b, 1)
		b = append(b, spmPieceBytes(spmPiece{Piece: "z", Type: 3})...)
		p, err := parseSPMPiece(b)
		require.NoError(t, err)
		assert.Equal(t, "z", p.Piece)
		assert.EqualValues(t, 3, p.Type)
	})
	t.Run("errors", func(t *testing.T) {
		tests := []struct {
			name string
			data []byte
			msg  string
		}{
			{"bad tag", []byte{0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF}, "bad piece tag"},
			{"bad text", truncatedField(1, protowire.BytesType), "bad piece.piece"},
			{"bad score", truncatedField(2, protowire.Fixed32Type), "bad piece.score"},
			{"bad type", truncatedField(3, protowire.VarintType), "bad piece.type"},
			{"bad unknown field", truncatedField(9, protowire.VarintType), "bad piece field 9"},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				_, err := parseSPMPiece(tt.data)
				assert.ErrorContains(t, err, tt.msg)
			})
		}
	})
}

func Test_parseSPMTrainerSpec(t *testing.T) {
	t.Run("sets every known field", func(t *testing.T) {
		m := &spmModel{}
		data := appendSortedVarints(nil, map[protowire.Number]uint64{3: 3, 35: 1, 40: 10, 41: 11, 42: 12, 43: 13})
		require.NoError(t, parseSPMTrainerSpec(data, m))
		assert.EqualValues(t, 3, m.ModelType)
		assert.True(t, m.ByteFallback)
		assert.EqualValues(t, 10, m.UnkID)
		assert.EqualValues(t, 11, m.BosID)
		assert.EqualValues(t, 12, m.EosID)
		assert.EqualValues(t, 13, m.PadID)
	})
	t.Run("byte fallback zero is false", func(t *testing.T) {
		m := &spmModel{ByteFallback: true}
		require.NoError(t, parseSPMTrainerSpec(appendSortedVarints(nil, map[protowire.Number]uint64{35: 0}), m))
		assert.False(t, m.ByteFallback)
	})
	t.Run("empty input leaves the model untouched", func(t *testing.T) {
		m := &spmModel{ModelType: 1}
		require.NoError(t, parseSPMTrainerSpec(nil, m))
		assert.EqualValues(t, 1, m.ModelType)
	})
	t.Run("skips unknown fields", func(t *testing.T) {
		data := protowire.AppendTag(nil, 1, protowire.BytesType)
		data = protowire.AppendString(data, "a.txt")
		data = protowire.AppendTag(data, 12, protowire.VarintType)
		data = protowire.AppendVarint(data, 32000)
		data = appendSortedVarints(data, map[protowire.Number]uint64{40: 4})
		m := &spmModel{}
		require.NoError(t, parseSPMTrainerSpec(data, m))
		assert.EqualValues(t, 4, m.UnkID)
	})
	t.Run("errors name the field", func(t *testing.T) {
		tests := []struct {
			num protowire.Number
			msg string
		}{
			{3, "model_type"}, {35, "byte_fallback"}, {40, "unk_id"}, {41, "bos_id"}, {42, "eos_id"}, {43, "pad_id"},
		}
		for _, tt := range tests {
			t.Run(tt.msg, func(t *testing.T) {
				err := parseSPMTrainerSpec(truncatedField(tt.num, protowire.VarintType), &spmModel{})
				assert.ErrorContains(t, err, "trainer_spec."+tt.msg)
			})
		}
		t.Run("bad tag", func(t *testing.T) {
			err := parseSPMTrainerSpec([]byte{0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF}, &spmModel{})
			assert.ErrorContains(t, err, "bad trainer_spec tag")
		})
		t.Run("bad unknown field", func(t *testing.T) {
			err := parseSPMTrainerSpec(truncatedField(99, protowire.VarintType), &spmModel{})
			assert.ErrorContains(t, err, "bad trainer_spec field 99")
		})
	})
}

func Test_parseSPMNormalizerSpec(t *testing.T) {
	t.Run("sets every known field", func(t *testing.T) {
		m := &spmModel{AddDummyPrefix: true, RemoveExtraWhitespaces: true, EscapeWhitespaces: true}
		data := protowire.AppendTag(nil, 2, protowire.BytesType)
		data = protowire.AppendBytes(data, []byte{9, 8, 7})
		data = appendSortedVarints(data, map[protowire.Number]uint64{3: 0, 4: 0, 5: 0})
		require.NoError(t, parseSPMNormalizerSpec(data, m))
		assert.Equal(t, []byte{9, 8, 7}, m.PrecompiledCharsmap)
		assert.False(t, m.AddDummyPrefix)
		assert.False(t, m.RemoveExtraWhitespaces)
		assert.False(t, m.EscapeWhitespaces)
	})
	t.Run("nonzero values enable the flags", func(t *testing.T) {
		m := &spmModel{}
		require.NoError(t, parseSPMNormalizerSpec(appendSortedVarints(nil, map[protowire.Number]uint64{3: 1, 4: 1, 5: 1}), m))
		assert.True(t, m.AddDummyPrefix)
		assert.True(t, m.RemoveExtraWhitespaces)
		assert.True(t, m.EscapeWhitespaces)
	})
	t.Run("empty input leaves the model untouched", func(t *testing.T) {
		m := &spmModel{AddDummyPrefix: true}
		require.NoError(t, parseSPMNormalizerSpec(nil, m))
		assert.True(t, m.AddDummyPrefix)
	})
	t.Run("skips the name field", func(t *testing.T) {
		data := protowire.AppendTag(nil, 1, protowire.BytesType)
		data = protowire.AppendString(data, "nmt_nfkc")
		data = appendSortedVarints(data, map[protowire.Number]uint64{3: 1})
		m := &spmModel{}
		require.NoError(t, parseSPMNormalizerSpec(data, m))
		assert.True(t, m.AddDummyPrefix)
	})
	t.Run("errors", func(t *testing.T) {
		tests := []struct {
			name string
			data []byte
			msg  string
		}{
			{"charsmap", truncatedField(2, protowire.BytesType), "precompiled_charsmap"},
			{"dummy prefix", truncatedField(3, protowire.VarintType), "add_dummy_prefix"},
			{"extra whitespaces", truncatedField(4, protowire.VarintType), "remove_extra_whitespaces"},
			{"escape whitespaces", truncatedField(5, protowire.VarintType), "escape_whitespaces"},
			{"unknown field", truncatedField(99, protowire.VarintType), "normalizer_spec field 99"},
			{"bad tag", []byte{0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF}, "normalizer_spec tag"},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				err := parseSPMNormalizerSpec(tt.data, &spmModel{})
				assert.ErrorContains(t, err, tt.msg)
			})
		}
	})
}
