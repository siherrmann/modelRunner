package llm

import (
	"encoding/binary"
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
)

// qwen4RealHash is the hash of PLE layer 1 of Qwen/Qwen4-35B-A3B-FP8, as stored in its checkpoint.
func qwen4RealHash() *qwen4PLETable {
	return &qwen4PLETable{
		ngram: 3, headsPerNgram: 8, dim: 128, eos: 248044,
		mult: []int64{23703573157769, 20109073645365, 8052911324071},
		vocab: []int64{10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
			10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339},
		offs: []int64{0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
			80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747},
	}
}

// qwen4TinyPLE is a PLE layer of 2 hash heads (n-gram lengths 2 and 3, one head each) of 2 floats over a 10-row
// table split into two FP8 shards; row r holds (r, -r) * scale, which FP8 e4m3 stores exactly for r < 16.
func qwen4TinyPLE(t *testing.T, scaleBF16 uint16) (formats.ModelConfig, map[string]formats.TensorInfo) {
	t.Helper()
	cfg := formats.ModelConfig{Qwen4: &formats.Qwen4Config{NgramSize: 3, HeadsPerNgram: 1, PLEEmbedDim: 4, EOS: 9}}
	i64 := func(name string, v ...int64) formats.TensorInfo {
		b := make([]byte, 8*len(v))
		for i, x := range v {
			binary.LittleEndian.PutUint64(b[8*i:], uint64(x))
		}
		return formats.TensorInfo{Name: name, Type: safetensors.TYPE_I_64, Dims: []uint64{uint64(len(v))}, Data: b}
	}
	e4m3 := map[int]byte{0: 0x00, 1: 0x38, 2: 0x40, 3: 0x44, 4: 0x48, 5: 0x4A, 6: 0x4C, 7: 0x4E, 8: 0x50, 9: 0x51}
	shard := func(name string, from int) formats.TensorInfo {
		var b []byte
		for r := from; r < from+5; r++ {
			b = append(b, e4m3[r], e4m3[r]|0x80)
		}
		return formats.TensorInfo{Name: name, Type: safetensors.TYPE_F_8_E_4_M_3, Dims: []uint64{5, 2}, Data: b}
	}
	p := qwen4LayerName(1, "ple.ple_embedding.")
	sc := make([]byte, 2)
	binary.LittleEndian.PutUint16(sc, scaleBF16)
	return cfg, map[string]formats.TensorInfo{
		p + "layer_multipliers":              i64(p+"layer_multipliers", 3, 5, 7),
		p + "ngram_heads_vocab_sizes":        i64(p+"ngram_heads_vocab_sizes", 5, 5),
		p + "ngram_heads_offsets":            i64(p+"ngram_heads_offsets", 0, 5),
		p + "ngram_embedding.weight_scale":   {Name: p + "ngram_embedding.weight_scale", Type: safetensors.TYPE_BF_16, Dims: []uint64{1}, Data: sc},
		p + "ngram_embedding.shard_0.weight": shard(p+"ngram_embedding.shard_0.weight", 0),
		p + "ngram_embedding.shard_1.weight": shard(p+"ngram_embedding.shard_1.weight", 5),
	}
}

// qwen4TinyPLEQ8 is qwen4TinyPLE with 32-float rows stored as Q8_0, as the ternary GGUF stores its table: row r is
// one block of scale 0.5 holding r at even and -r at odd positions.
func qwen4TinyPLEQ8(t *testing.T) (formats.ModelConfig, map[string]formats.TensorInfo) {
	cfg, tensors := qwen4TinyPLE(t, 0x3F80) // 1
	cfg.Qwen4.PLEEmbedDim = 64
	p := qwen4LayerName(1, "ple.ple_embedding.")
	for i, from := range []int{0, 5} {
		var b []byte
		for r := from; r < from+5; r++ {
			blk := make([]byte, 34)
			binary.LittleEndian.PutUint16(blk, 0x3800)
			for j := 0; j < 32; j++ {
				blk[2+j] = byte(int8(r * (1 - 2*(j%2))))
			}
			b = append(b, blk...)
		}
		name := fmt.Sprintf("%sngram_embedding.shard_%d.weight", p, i)
		tensors[name] = formats.TensorInfo{Name: name, Type: 8, Dims: []uint64{5, 32}, Data: b}
	}
	return cfg, tensors
}

func TestNewQwen4PLETable(t *testing.T) {
	t.Run("reads the hash parameters, the scale and every shard", func(t *testing.T) {
		cfg, tensors := qwen4TinyPLE(t, 0x3F00) // 0.5
		tb, err := newQwen4PLETable(extractorMock(t, cfg, tensors), cfg, 1)
		require.NoError(t, err)
		assert.Equal(t, []int64{3, 5, 7}, tb.mult)
		assert.Equal(t, []int64{5, 5}, tb.vocab)
		assert.Equal(t, []int64{0, 5}, tb.offs)
		assert.Equal(t, float32(0.5), tb.scale)
		assert.Len(t, tb.shards, 2)
		assert.Equal(t, 5, tb.rowsPerShard)
		assert.Equal(t, 2, tb.dim)
	})
	t.Run("takes Q8_0 rows", func(t *testing.T) {
		cfg, tensors := qwen4TinyPLEQ8(t)
		tb, err := newQwen4PLETable(extractorMock(t, cfg, tensors), cfg, 1)
		require.NoError(t, err)
		assert.Equal(t, uint32(8), tb.typ)
		assert.Equal(t, 34, tb.rowBytes)
		assert.Equal(t, 32, tb.dim)
	})
	t.Run("refuses shards of mixed types", func(t *testing.T) {
		cfg, tensors := qwen4TinyPLEQ8(t)
		name := qwen4LayerName(1, "ple.ple_embedding.ngram_embedding.shard_1.weight")
		sh := tensors[name]
		sh.Type = safetensors.TYPE_F_8_E_4_M_3
		tensors[name] = sh
		_, err := newQwen4PLETable(extractorMock(t, cfg, tensors), cfg, 1)
		assert.ErrorContains(t, err, "shard 0 of type")
	})
	t.Run("refuses a table shorter than the hash heads address", func(t *testing.T) {
		cfg, tensors := qwen4TinyPLE(t, 0x3F00)
		delete(tensors, qwen4LayerName(1, "ple.ple_embedding.ngram_embedding.shard_1.weight"))
		_, err := newQwen4PLETable(extractorMock(t, cfg, tensors), cfg, 1)
		assert.ErrorContains(t, err, "the table has 5 rows, the hash heads address 10")
	})
	t.Run("refuses heads that do not split the embedding", func(t *testing.T) {
		cfg, tensors := qwen4TinyPLE(t, 0x3F00)
		cfg.Qwen4.PLEEmbedDim = 5
		_, err := newQwen4PLETable(extractorMock(t, cfg, tensors), cfg, 1)
		assert.ErrorContains(t, err, "do not split")
	})
}

func TestQwen4ReadInt64(t *testing.T) {
	cfg, tensors := qwen4TinyPLE(t, 0x3F00)
	ex := extractorMock(t, cfg, tensors)
	name := qwen4LayerName(1, "ple.ple_embedding.layer_multipliers")
	t.Run("reads little-endian int64 values", func(t *testing.T) {
		v, err := qwen4ReadInt64(ex, name, 3)
		require.NoError(t, err)
		assert.Equal(t, []int64{3, 5, 7}, v)
	})
	t.Run("refuses a count that does not match", func(t *testing.T) {
		_, err := qwen4ReadInt64(ex, name, 4)
		assert.ErrorContains(t, err, "want 4 int64 values")
	})
	t.Run("refuses a missing tensor", func(t *testing.T) {
		_, err := qwen4ReadInt64(ex, "nope", 1)
		assert.ErrorContains(t, err, "missing")
	})
}

func TestQwen4PLETable_ids(t *testing.T) {
	t.Run("matches the reference hash of the real checkpoint, EOS segments included", func(t *testing.T) {
		// Rows of Qwen4MoeTextNGramEmbedding (transformers) for this sequence, with the checkpoint's own buffers.
		seq := []int64{760, 6511, 248044, 9338, 369, 248319, 5}
		want := [][]int64{
			{5400450, 11138969, 20352362, 32606316, 47297707, 55376920, 60532479, 79412883, 80078243, 92417250, 108927314, 110928384, 124576503, 136425375, 142097157, 153104212},
			{7697438, 14119605, 27696167, 34006399, 41283357, 54373976, 68893441, 72125094, 84819127, 96399166, 109127716, 116033600, 120645850, 134740073, 148694853, 154663250},
			{2555063, 12522919, 27138712, 39335853, 49020120, 59076955, 68464835, 79277723, 84913050, 93193392, 103048372, 118005065, 127765554, 137888649, 148103139, 153838855},
			{6858750, 18291051, 28793229, 39892970, 43755053, 59540086, 62996946, 79716938, 87957924, 95921086, 108936446, 116316986, 123708813, 137584501, 146599096, 155534894},
			{5837027, 14227077, 21237745, 37866351, 45669552, 59942607, 61285309, 76842022, 80938176, 92290116, 104200665, 110789314, 124944181, 138410649, 149940645, 152423504},
			{6863949, 18855065, 26344443, 31470855, 44748048, 55245057, 61655364, 78467412, 80786810, 91967771, 100642513, 118578587, 122341955, 137518195, 144269727, 159279414},
			{8224372, 16872728, 24997464, 38840235, 45039124, 58836473, 63939584, 79805054, 89939966, 92729926, 102663294, 119829230, 124973861, 132889384, 149304230, 157460925},
		}
		tb := qwen4RealHash()
		h := newQwen4PLEHistory(1, 248044)
		ctx, got := make([]int64, 3), make([]int64, 16)
		for p, tok := range seq {
			h.record(0, int32(p), tok)
			require.NoError(t, h.context(0, int32(p), tok, ctx))
			tb.ids(ctx, got)
			assert.Equal(t, want[p], got, "position %d", p)
		}
	})
}

func TestQwen4PLETable_embed(t *testing.T) {
	t.Run("gathers each head's row across shards and scales it", func(t *testing.T) {
		cfg, tensors := qwen4TinyPLE(t, 0x3F00) // 0.5
		tb, err := newQwen4PLETable(extractorMock(t, cfg, tensors), cfg, 1)
		require.NoError(t, err)
		// head 0 (bigram): (2*3 ^ 1*5) mod 5 = 3; head 1 (trigram): (6 ^ 5 ^ 4*7) mod 5 + 5 = 31 mod 5 + 5 = 6
		dst := make([]float32, 4)
		require.NoError(t, tb.embed([]int64{2, 1, 4}, dst))
		assert.Equal(t, []float32{1.5, -1.5, 3, -3}, dst)
	})
	t.Run("decodes Q8_0 rows with their block scale", func(t *testing.T) {
		cfg, tensors := qwen4TinyPLEQ8(t)
		tb, err := newQwen4PLETable(extractorMock(t, cfg, tensors), cfg, 1)
		require.NoError(t, err)
		dst := make([]float32, 64)
		require.NoError(t, tb.embed([]int64{2, 1, 4}, dst)) // rows 3 and 6, as above
		assert.Equal(t, []float32{1.5, -1.5}, dst[:2])
		assert.Equal(t, []float32{3, -3}, dst[32:34])
	})
}

func TestQwen4PLETable_decode(t *testing.T) {
	t.Run("a row of a ggml type", func(t *testing.T) {
		row := make([]byte, 20) // Q4_1: scale 2, minimum -1, the codes 1 and 0 in turn
		binary.LittleEndian.PutUint16(row, 0x4000)
		binary.LittleEndian.PutUint16(row[2:], 0xBC00)
		for i := 4; i < 20; i += 2 {
			row[i] = 0x11
		}
		dst := make([]float32, 32)
		require.NoError(t, (&qwen4PLETable{typ: 3, scale: 0.5}).decode(row, dst))
		assert.Equal(t, []float32{0.5, -0.5, 0.5, -0.5}, dst[:4])
	})
	t.Run("a row of FP8 values", func(t *testing.T) {
		dst := make([]float32, 2)
		require.NoError(t, (&qwen4PLETable{typ: safetensors.TYPE_F_8_E_4_M_3, scale: 2}).decode([]byte{0x38, 0xB8}, dst))
		assert.Equal(t, []float32{2, -2}, dst)
	})
	t.Run("refuses a row of another size", func(t *testing.T) {
		assert.ErrorContains(t, (&qwen4PLETable{typ: safetensors.TYPE_F_8_E_4_M_3}).decode(make([]byte, 3), make([]float32, 2)), "3 bytes")
	})
}

func TestNewQwen4PLEHistory(t *testing.T) {
	t.Run("starts with an empty history per slot", func(t *testing.T) {
		h := newQwen4PLEHistory(3, 9)
		assert.Len(t, h.ring, 3)
		assert.Equal(t, int64(9), h.eos)
		assert.Error(t, h.context(2, 1, 4, make([]int64, 2)))
	})
}

func TestQwen4PLEHistory_record(t *testing.T) {
	t.Run("a later position in the same ring entry replaces the earlier one", func(t *testing.T) {
		h := newQwen4PLEHistory(1, 9)
		h.record(0, 1, 4)
		h.record(0, 1+qwen4HistLen, 5)
		ctx := make([]int64, 2)
		assert.Error(t, h.context(0, 2, 6, ctx))
		require.NoError(t, h.context(0, 2+qwen4HistLen, 6, ctx))
		assert.Equal(t, []int64{6, 5}, ctx)
	})
}

func TestQwen4PLEHistory_reset(t *testing.T) {
	t.Run("forgets the slot", func(t *testing.T) {
		h := newQwen4PLEHistory(1, 9)
		h.record(0, 0, 4)
		h.reset(0)
		assert.Error(t, h.context(0, 1, 5, make([]int64, 2)))
	})
}

func TestQwen4PLEHistory_swap(t *testing.T) {
	t.Run("exchanges two slots", func(t *testing.T) {
		h := newQwen4PLEHistory(2, 9)
		h.record(0, 0, 4)
		h.record(1, 0, 7)
		h.swap(0, 1)
		ctx := make([]int64, 2)
		require.NoError(t, h.context(0, 1, 1, ctx))
		assert.Equal(t, []int64{1, 7}, ctx)
	})
}

func TestQwen4PLEHistory_context(t *testing.T) {
	h := newQwen4PLEHistory(1, 9)
	for p, tok := range []int64{4, 9, 5, 6} {
		h.record(0, int32(p), tok)
	}
	ctx := make([]int64, 3)
	t.Run("positions before the sequence read as EOS", func(t *testing.T) {
		require.NoError(t, h.context(0, 0, 4, ctx))
		assert.Equal(t, []int64{4, 9, 9}, ctx)
	})
	t.Run("an EOS cuts off everything behind it", func(t *testing.T) {
		require.NoError(t, h.context(0, 2, 5, ctx))
		assert.Equal(t, []int64{5, 9, 9}, ctx)
	})
	t.Run("a full context inside one segment", func(t *testing.T) {
		require.NoError(t, h.context(0, 4, 8, ctx))
		assert.Equal(t, []int64{8, 6, 5}, ctx)
	})
	t.Run("a position never processed is an error", func(t *testing.T) {
		assert.ErrorContains(t, h.context(0, 7, 8, ctx), "never processed")
	})
}

func TestNewQwen4PLE(t *testing.T) {
	t.Run("sizes the context to the longest n-gram", func(t *testing.T) {
		p := newQwen4PLE([]*qwen4PLETable{qwen4RealHash()}, 2, 248044)
		assert.Len(t, p.ctx, 3)
		assert.Len(t, p.hist.ring, 2)
	})
}

func TestQwen4PLE_seed(t *testing.T) {
	t.Run("records the tokens just before the first processed position", func(t *testing.T) {
		p := newQwen4PLE([]*qwen4PLETable{qwen4RealHash()}, 1, 9)
		p.seed(0, []int32{1, 2, 3, 4, 5}, 3)
		ctx := make([]int64, 3)
		require.NoError(t, p.hist.context(0, 3, 4, ctx))
		assert.Equal(t, []int64{4, 3, 2}, ctx)
	})
}

func TestQwen4PLE_rows(t *testing.T) {
	cfg, tensors := qwen4TinyPLE(t, 0x3F80) // 1
	tb, err := newQwen4PLETable(extractorMock(t, cfg, tensors), cfg, 1)
	require.NoError(t, err)
	t.Run("embeds every row from the rows before it in its own slot and leaves padding zero", func(t *testing.T) {
		p := newQwen4PLE([]*qwen4PLETable{tb}, 3, 9)
		// slots 1 and 2 (lo 1), two rows each; slot 2's second row is padding
		got, err := p.rows(1, 2, []int32{0, 1, 0, -1}, []int32{2, 1, 4, 4})
		require.NoError(t, err)
		want := make([]float32, 16)
		ctx := make([]int64, 3)
		for i, c := range [][]int64{{2, 9, 9}, {1, 2, 9}, {4, 9, 9}} {
			copy(ctx, c)
			tb.embed(ctx, want[4*i:4*i+4])
		}
		assert.Equal(t, want, got)
	})
	t.Run("a tile longer than the history ring keeps the context of its first rows", func(t *testing.T) {
		p := newQwen4PLE([]*qwen4PLETable{tb}, 1, 9)
		const n = 3 * qwen4HistLen
		pos, tok := make([]int32, n), make([]int32, n)
		for i := range pos {
			pos[i], tok[i] = int32(i), int32(i%7)
		}
		got, err := p.rows(0, n, pos, tok)
		require.NoError(t, err)
		want := make([]float32, 4*n)
		ctx := make([]int64, 3)
		for i := range pos {
			ctx[0], ctx[1], ctx[2] = int64(tok[i]), 9, 9
			if i >= 1 {
				ctx[1] = int64(tok[i-1])
			}
			if i >= 2 {
				ctx[2] = int64(tok[i-2])
			}
			tb.embed(ctx, want[4*i:4*i+4])
		}
		assert.Equal(t, want, got)
	})
}
