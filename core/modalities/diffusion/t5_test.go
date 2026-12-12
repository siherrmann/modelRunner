package diffusion

import (
	"context"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

// tinyT5Encoder returns an encoder over a tiny checkpoint on the shared device.
func tinyT5Encoder(t *testing.T) (*T5TextEncoder, *t5Tiny, *graphTestEnv) {
	t.Helper()
	env := newGraphTestEnv(t)
	cfg := tinyT5Config()
	tt := newT5Tiny(t, cfg, 3, nil)
	enc, err := NewT5TextEncoder(env.bmr, tt.reader, cfg.SeqLen)
	require.NoError(t, err)
	enc.SetTokenizerFile(writeTinySPM(t))
	t.Cleanup(func() { _ = enc.Close() })
	return enc, tt, env
}

func Test_t5ConfigFromGGUF(t *testing.T) {
	cfg := tinyT5Config()

	t.Run("the shape is read from the t5encoder metadata", func(t *testing.T) {
		tt := newT5Tiny(t, cfg, 1, nil)
		got, err := t5ConfigFromGGUF(tt.reader, 20)
		require.NoError(t, err)
		assert.Equal(t, cfg, got)
	})

	t.Run("a sequence length of zero selects 256", func(t *testing.T) {
		tt := newT5Tiny(t, cfg, 1, nil)
		got, err := t5ConfigFromGGUF(tt.reader, 0)
		require.NoError(t, err)
		assert.Equal(t, 256, got.SeqLen)
	})

	t.Run("the epsilon defaults to 1e-6 when the metadata has none", func(t *testing.T) {
		var meta []tinyMeta
		for _, m := range t5TinyMeta(cfg) {
			if m.key != "t5encoder.attention.layer_norm_rms_epsilon" {
				meta = append(meta, m)
			}
		}
		r := parseTypedGGUF(t, meta, t5TinyTensors(cfg, 1))
		got, err := t5ConfigFromGGUF(r, 20)
		require.NoError(t, err)
		assert.Equal(t, float32(1e-6), got.Spec.Eps)
	})

	t.Run("no checkpoint is an error", func(t *testing.T) {
		_, err := t5ConfigFromGGUF(nil, 20)
		assert.ErrorContains(t, err, "no checkpoint")
	})

	t.Run("another architecture is an error", func(t *testing.T) {
		r := parseTypedGGUF(t, []tinyMeta{metaString("general.architecture", "llama")}, t5TinyTensors(cfg, 1))
		_, err := t5ConfigFromGGUF(r, 20)
		assert.ErrorContains(t, err, `"llama", want t5encoder`)
	})

	t.Run("a missing metadata key is named", func(t *testing.T) {
		var meta []tinyMeta
		for _, m := range t5TinyMeta(cfg) {
			if m.key != "t5encoder.feed_forward_length" {
				meta = append(meta, m)
			}
		}
		r := parseTypedGGUF(t, meta, t5TinyTensors(cfg, 1))
		_, err := t5ConfigFromGGUF(r, 20)
		assert.ErrorContains(t, err, "t5encoder.feed_forward_length")
	})

	t.Run("a checkpoint without the embedding table is an error", func(t *testing.T) {
		tt := newT5Tiny(t, cfg, 1, func(ts map[string]tinyTensor) { delete(ts, "token_embd.weight") })
		_, err := t5ConfigFromGGUF(tt.reader, 20)
		assert.ErrorContains(t, err, "token_embd.weight")
	})

	t.Run("an invalid shape is an error", func(t *testing.T) {
		meta := t5TinyMeta(cfg)
		for i := range meta {
			if meta[i].key == "t5encoder.attention.head_count" {
				meta[i] = metaU32(meta[i].key, 0)
			}
		}
		r := parseTypedGGUF(t, meta, t5TinyTensors(cfg, 1))
		_, err := t5ConfigFromGGUF(r, 20)
		assert.Error(t, err)
	})
}

func TestT5RelativeBucket(t *testing.T) {
	// the buckets of the 32-bucket, 128-distance bidirectional T5 encoder
	for _, tc := range []struct{ rel, want int }{
		{0, 0},
		{-1, 1}, {-3, 3}, {-7, 7},
		{-8, 8}, {-9, 8}, {-15, 9}, {-16, 10}, {-32, 12}, {-64, 14}, {-100, 15}, {-128, 15}, {-1000, 15},
		{1, 17}, {7, 23}, {8, 24}, {16, 26}, {64, 30}, {128, 31}, {1000, 31},
	} {
		assert.Equal(t, tc.want, T5RelativeBucket(tc.rel, 32, 128), "relative position %d", tc.rel)
	}

	t.Run("it agrees with the float reference for every distance and several bucket counts", func(t *testing.T) {
		for _, buckets := range []int{8, 16, 32} {
			for rel := -300; rel <= 300; rel++ {
				require.Equal(t, refT5Bucket(rel, buckets, 128), T5RelativeBucket(rel, buckets, 128), "buckets %d rel %d", buckets, rel)
			}
		}
	})

	t.Run("every bucket stays in range", func(t *testing.T) {
		for rel := -500; rel <= 500; rel++ {
			b := T5RelativeBucket(rel, 32, 128)
			require.GreaterOrEqual(t, b, 0)
			require.Less(t, b, 32)
		}
	})
}

func TestT5BiasTable(t *testing.T) {
	const buckets, heads, seq = 8, 3, 7
	table := make([]float32, buckets*heads)
	for i := range table {
		table[i] = float32(i)
	}
	got, err := T5BiasTable(table, buckets, heads, seq, 128)
	require.NoError(t, err)
	require.Len(t, got, heads*seq*seq)

	t.Run("entry (head, query, key) is the learned value of the bucket of key - query", func(t *testing.T) {
		for h := 0; h < heads; h++ {
			for q := 0; q < seq; q++ {
				for k := 0; k < seq; k++ {
					want := table[refT5Bucket(k-q, buckets, 128)*heads+h]
					require.Equal(t, want, got[(h*seq+q)*seq+k], "head %d query %d key %d", h, q, k)
				}
			}
		}
	})

	t.Run("a table of the wrong size is an error", func(t *testing.T) {
		_, err := T5BiasTable(table[:5], buckets, heads, seq, 128)
		assert.ErrorContains(t, err, "relative bias table has 5 values")
	})
}

func TestGgmlEmbedQuant(t *testing.T) {
	for _, tc := range []struct {
		typ  uint32
		want backend.QuantType
	}{
		{0, backend.QUANT_FP_32}, {1, backend.QUANT_FP_16}, {2, backend.QUANT_Q_4_0}, {8, backend.QUANT_Q_8_0},
		{12, backend.QUANT_Q_4_K}, {13, backend.QUANT_Q_5_K}, {14, backend.QUANT_Q_6_K}, {30, backend.QUANT_BF_16},
	} {
		got, err := ggmlEmbedQuant(tc.typ)
		require.NoError(t, err, "type %d", tc.typ)
		assert.Equal(t, tc.want, got, "type %d", tc.typ)
	}
	_, err := ggmlEmbedQuant(3)
	assert.ErrorContains(t, err, "Q4_1")
}

func TestNewT5TextEncoder(t *testing.T) {
	cfg := tinyT5Config()

	t.Run("a checkpoint and a CPU base wire the encoder", func(t *testing.T) {
		tt := newT5Tiny(t, cfg, 1, nil)
		enc, err := NewT5TextEncoder(newCPUBase(t), tt.reader, cfg.SeqLen)
		require.NoError(t, err)
		assert.NotNil(t, enc.Driver)
		assert.NotNil(t, enc.Engine)
		assert.Equal(t, cfg, enc.Config)
		assert.Same(t, tt.reader, enc.Reader)
	})

	t.Run("without a base the device handles stay empty", func(t *testing.T) {
		tt := newT5Tiny(t, cfg, 1, nil)
		enc, err := NewT5TextEncoder(nil, tt.reader, cfg.SeqLen)
		require.NoError(t, err)
		assert.Nil(t, enc.Driver)
	})

	t.Run("a checkpoint that is not a T5 encoder is rejected", func(t *testing.T) {
		_, err := NewT5TextEncoder(nil, nil, 0)
		assert.Error(t, err)
	})
}

func TestT5TextEncoder_SetTokenizerFile(t *testing.T) {
	enc, _, _ := tinyT5Encoder(t)
	_, err := enc.Tokenize("a b")
	require.NoError(t, err)
	require.NotNil(t, enc.tok)
	enc.SetTokenizerFile("elsewhere.model")
	assert.Equal(t, "elsewhere.model", enc.tokPath)
	assert.Nil(t, enc.tok, "a new file drops the loaded tokenizer")
}

func TestT5TextEncoder_tokenizer(t *testing.T) {
	t.Run("a tokenizer file is loaded once and cached", func(t *testing.T) {
		enc, _, _ := tinyT5Encoder(t)
		a, err := enc.tokenizer()
		require.NoError(t, err)
		b, err := enc.tokenizer()
		require.NoError(t, err)
		assert.Same(t, a, b)
	})

	t.Run("no tokenizer file is an error", func(t *testing.T) {
		enc, _, _ := tinyT5Encoder(t)
		enc.SetTokenizerFile("")
		_, err := enc.tokenizer()
		assert.ErrorContains(t, err, "no tokenizer model")
	})

	t.Run("an unreadable file is an error", func(t *testing.T) {
		enc, _, _ := tinyT5Encoder(t)
		enc.SetTokenizerFile(filepath.Join(t.TempDir(), "missing.model"))
		_, err := enc.tokenizer()
		assert.ErrorContains(t, err, "t5 tokenizer")
	})

	t.Run("a file that is not a sentencepiece model is an error", func(t *testing.T) {
		enc, _, _ := tinyT5Encoder(t)
		path := filepath.Join(t.TempDir(), "bad.model")
		require.NoError(t, os.WriteFile(path, []byte{0xff, 0xff, 0xff, 0xff}, 0o644))
		enc.SetTokenizerFile(path)
		_, err := enc.tokenizer()
		assert.Error(t, err)
	})

	t.Run("a vocabulary larger than the embedding table is an error", func(t *testing.T) {
		enc, _, _ := tinyT5Encoder(t)
		enc.Config.Vocab = 4
		_, err := enc.tokenizer()
		assert.ErrorContains(t, err, "embeds only 4")
	})
}

func TestT5TextEncoder_Tokenize(t *testing.T) {
	enc, _, _ := tinyT5Encoder(t)
	const seq = 20

	t.Run("the pieces, the end-of-sequence id, then padding", func(t *testing.T) {
		got, err := enc.Tokenize("a b")
		require.NoError(t, err)
		require.Len(t, got, seq)
		assert.Equal(t, []int32{3, 4, T5_EOS_ID}, got[:3], "the pieces of a b are the pieces a and b (with the dummy prefix)")
		for _, id := range got[3:] {
			assert.Equal(t, int32(T5_PAD_ID), id)
		}
	})

	t.Run("the best segmentation is chosen by score", func(t *testing.T) {
		got, err := enc.Tokenize("ab")
		require.NoError(t, err)
		assert.Equal(t, []int32{5, T5_EOS_ID}, got[:2], "the whole word piece beats its two halves")
	})

	t.Run("an empty prompt is just the end-of-sequence id", func(t *testing.T) {
		got, err := enc.Tokenize("")
		require.NoError(t, err)
		assert.Equal(t, int32(T5_EOS_ID), got[0])
		assert.Equal(t, int32(T5_PAD_ID), got[1])
	})

	t.Run("a prompt longer than the sequence is truncated and still ends with the end id", func(t *testing.T) {
		long := ""
		for i := 0; i < 60; i++ {
			long += "a "
		}
		got, err := enc.Tokenize(long)
		require.NoError(t, err)
		require.Len(t, got, seq)
		assert.Equal(t, int32(T5_EOS_ID), got[seq-1])
		assert.Equal(t, int32(3), got[seq-2])
	})

	t.Run("without a tokenizer file it is an error", func(t *testing.T) {
		e, _, _ := tinyT5Encoder(t)
		e.SetTokenizerFile("")
		_, err := e.Tokenize("a")
		assert.Error(t, err)
	})
}

func TestT5TextEncoder_resolve(t *testing.T) {
	cfg := tinyT5Config()

	t.Run("every layer is resolved with its encodings", func(t *testing.T) {
		tt := newT5Tiny(t, cfg, 1, nil)
		enc, err := NewT5TextEncoder(newCPUBase(t), tt.reader, cfg.SeqLen)
		require.NoError(t, err)
		w, gw, err := enc.resolve()
		require.NoError(t, err)
		require.NotNil(t, gw)
		require.Len(t, w.Layers, cfg.Spec.Layers)
		assert.Equal(t, int64(cfg.Spec.Dim*4), w.FinalNorm.Size())
		assert.Equal(t, int64(cfg.Spec.Dim*cfg.Spec.Inner()/32*34), w.Layers[0].V.W.W.Size(), "the attention values are Q8_0")
		assert.Equal(t, int64(cfg.Spec.Dim*cfg.Spec.Inner()/32*18), w.Layers[0].Q.W.W.Size(), "the other matrices are Q4_0")
		assert.Nil(t, w.Layers[0].Q.B, "T5 has no biases")
	})

	t.Run("missing tensors are reported by name", func(t *testing.T) {
		tt := newT5Tiny(t, cfg, 1, func(ts map[string]tinyTensor) {
			delete(ts, "enc.blk.1.ffn_gate.weight")
			delete(ts, "enc.output_norm.weight")
		})
		enc, err := NewT5TextEncoder(newCPUBase(t), tt.reader, cfg.SeqLen)
		require.NoError(t, err)
		_, _, err = enc.resolve()
		require.Error(t, err)
		assert.ErrorContains(t, err, "enc.blk.1.ffn_gate.weight")
		assert.ErrorContains(t, err, "enc.output_norm.weight")
	})

	t.Run("a matrix in an unsupported encoding is reported", func(t *testing.T) {
		tt := newT5Tiny(t, cfg, 1, func(ts map[string]tinyTensor) {
			n := cfg.Spec.Dim * cfg.Spec.Inner()
			ts["enc.blk.0.attn_q.weight"] = tinyTensor{name: "enc.blk.0.attn_q.weight", dims: []uint64{uint64(cfg.Spec.Dim), uint64(cfg.Spec.Inner())}, typ: 3, raw: make([]byte, n/32*20)}
		})
		enc, err := NewT5TextEncoder(newCPUBase(t), tt.reader, cfg.SeqLen)
		require.NoError(t, err)
		_, _, err = enc.resolve()
		require.Error(t, err)
		assert.ErrorContains(t, err, "Q4_1")
	})
}

func TestT5TextEncoder_build(t *testing.T) {
	t.Run("a graph is compiled with the weights packed", func(t *testing.T) {
		enc, _, _ := tinyT5Encoder(t)
		c, err := enc.build()
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		defer c.g.ReleasePools(enc.Driver)
		assert.NotNil(t, c.h)
		assert.NotNil(t, c.weights)
	})

	t.Run("an encoder without a device is rejected", func(t *testing.T) {
		tt := newT5Tiny(t, tinyT5Config(), 1, nil)
		enc, err := NewT5TextEncoder(nil, tt.reader, 20)
		require.NoError(t, err)
		_, err = enc.build()
		assert.ErrorContains(t, err, "GPU driver")
	})

	t.Run("a checkpoint without the relative position bias is an error", func(t *testing.T) {
		env := newGraphTestEnv(t)
		cfg := tinyT5Config()
		tt := newT5Tiny(t, cfg, 1, func(ts map[string]tinyTensor) { delete(ts, "enc.blk.0.attn_rel_b.weight") })
		enc, err := NewT5TextEncoder(env.bmr, tt.reader, cfg.SeqLen)
		require.NoError(t, err)
		_, err = enc.build()
		assert.Error(t, err)
	})
}

func TestT5TextEncoder_uploadTable(t *testing.T) {
	t.Run("the raw quantised table is uploaded once", func(t *testing.T) {
		enc, tt, env := tinyT5Encoder(t)
		require.NoError(t, enc.uploadTable())
		first := enc.dTable
		require.NotNil(t, first)
		assert.EqualValues(t, len(tt.ts["token_embd.weight"].raw), first.Size())
		got := make([]byte, first.Size())
		require.NoError(t, env.g.Driver.MemcpyD2H(got, first))
		assert.Equal(t, tt.ts["token_embd.weight"].raw, got)
		require.NoError(t, enc.uploadTable())
		assert.Equal(t, first, enc.dTable, "a second call keeps the table")
	})

	t.Run("a checkpoint without the table is an error", func(t *testing.T) {
		env := newGraphTestEnv(t)
		cfg := tinyT5Config()
		tt := newT5Tiny(t, cfg, 1, func(ts map[string]tinyTensor) { delete(ts, "token_embd.weight") })
		enc := &T5TextEncoder{Base: env.bmr, Reader: tt.reader, Config: cfg, Driver: env.g.Driver}
		assert.ErrorContains(t, enc.uploadTable(), "token_embd.weight")
	})
}

func TestT5TextEncoder_EncodePrompt(t *testing.T) {
	t.Run("a cancelled context is returned before any work", func(t *testing.T) {
		enc, _, _ := tinyT5Encoder(t)
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := enc.EncodePrompt(ctx, "a b")
		assert.ErrorIs(t, err, context.Canceled)
	})

	t.Run("without a tokenizer it is an error", func(t *testing.T) {
		enc, _, _ := tinyT5Encoder(t)
		enc.SetTokenizerFile("")
		_, err := enc.EncodePrompt(context.Background(), "a b")
		assert.ErrorContains(t, err, "no tokenizer model")
	})

	t.Run("the encoder output equals the float64 T5 reference for the tokenised prompt", func(t *testing.T) {
		enc, tt, env := tinyT5Encoder(t)
		ids, err := enc.Tokenize("a b ab")
		require.NoError(t, err)
		out, err := enc.EncodePrompt(context.Background(), "a b ab")
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		defer env.g.Driver.Free(out)
		got := env.download(t, out, tt.cfg.SeqLen*tt.cfg.Spec.Dim)
		require.True(t, allFinite(got))
		relClose(t, refT5Encode(tt, ids), got, 0.01, "t5 encoder")
	})
}

func TestT5TextEncoder_EncodeTokens(t *testing.T) {
	t.Run("a wrong number of ids is an error", func(t *testing.T) {
		enc, _, _ := tinyT5Encoder(t)
		_, err := enc.EncodeTokens([]int32{1, 2, 3})
		assert.ErrorContains(t, err, "3 token ids, the encoder runs on 20")
	})

	t.Run("an id outside the vocabulary is an error", func(t *testing.T) {
		enc, tt, _ := tinyT5Encoder(t)
		ids := make([]int32, tt.cfg.SeqLen)
		ids[4] = int32(tt.cfg.Vocab)
		_, err := enc.EncodeTokens(ids)
		skipIfNoCompiledPath(t, err)
		assert.ErrorContains(t, err, "outside the 40-entry vocabulary")
	})

	t.Run("an encoder without a device is an error", func(t *testing.T) {
		tt := newT5Tiny(t, tinyT5Config(), 1, nil)
		enc, err := NewT5TextEncoder(nil, tt.reader, 20)
		require.NoError(t, err)
		_, err = enc.EncodeTokens(make([]int32, 20))
		assert.ErrorContains(t, err, "GPU driver")
	})

	t.Run("the output matches the reference for arbitrary ids and the second call reuses the graph", func(t *testing.T) {
		enc, tt, env := tinyT5Encoder(t)
		ids := make([]int32, tt.cfg.SeqLen)
		for i := range ids {
			ids[i] = int32((i * 7) % tt.cfg.Vocab)
		}
		out, err := enc.EncodeTokens(ids)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		defer env.g.Driver.Free(out)
		relClose(t, refT5Encode(tt, ids), env.download(t, out, tt.cfg.SeqLen*tt.cfg.Spec.Dim), 0.02, "t5 encoder")

		first := enc.graph
		out2, err := enc.EncodeTokens(ids)
		require.NoError(t, err)
		defer env.g.Driver.Free(out2)
		assert.Same(t, first, enc.graph)
		assert.Equal(t, env.download(t, out, 64), env.download(t, out2, 64), "encoding is deterministic")
	})

	t.Run("padding changes the output (there is no attention mask)", func(t *testing.T) {
		enc, tt, env := tinyT5Encoder(t)
		a := make([]int32, tt.cfg.SeqLen)
		b := make([]int32, tt.cfg.SeqLen)
		a[0], a[1] = 3, T5_EOS_ID
		b[0], b[1], b[2] = 3, T5_EOS_ID, 5
		oa, err := enc.EncodeTokens(a)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		defer env.g.Driver.Free(oa)
		ob, err := enc.EncodeTokens(b)
		require.NoError(t, err)
		defer env.g.Driver.Free(ob)
		da := env.download(t, oa, 64)
		db := env.download(t, ob, 64)
		var diff float64
		for i := range da {
			diff += math.Abs(float64(da[i] - db[i]))
		}
		assert.Greater(t, diff, 1e-3, "every position attends to the padded sequence")
	})
}

func TestT5TextEncoder_Unload(t *testing.T) {
	enc, tt, env := tinyT5Encoder(t)
	ids := make([]int32, tt.cfg.SeqLen)
	out, err := enc.EncodeTokens(ids)
	skipIfNoCompiledPath(t, err)
	require.NoError(t, err)
	env.g.Driver.Free(out)
	require.NotNil(t, enc.graph)
	require.NotNil(t, enc.dTable)

	enc.Unload()
	assert.Nil(t, enc.graph)
	assert.Nil(t, enc.dTable)
	assert.NotPanics(t, enc.Unload, "unloading twice is harmless")

	out, err = enc.EncodeTokens(ids)
	require.NoError(t, err, "the next prompt rebuilds the encoder")
	env.g.Driver.Free(out)
}

func TestT5TextEncoder_Close(t *testing.T) {
	t.Run("it unloads and is repeatable", func(t *testing.T) {
		enc, _, _ := tinyT5Encoder(t)
		assert.NoError(t, enc.Close())
		assert.NoError(t, enc.Close())
	})

	t.Run("an empty encoder closes cleanly", func(t *testing.T) {
		assert.NoError(t, (&T5TextEncoder{}).Close())
	})
}
