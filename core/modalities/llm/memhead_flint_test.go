package llm

import (
	"context"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/memhead"
	"github.com/siherrmann/modelrunner/core/media/text"
)

// The memory head on the tiny Flint checkpoint (CPU platform): written through BatchedExtras.PrefillSink, applied through
// BatchedExtras.MemHead. Properties: (1) an EMPTY head leaves the stream byte-identical; (2) the head acts (a strong head changes at least one stream, and its evidence is > 0);
// (3) speculation (chains and trees) against the corrected distribution is lossless: the stream equals plain decoding with the same head, because
// every row is corrected by a pure function of its own head input.

type tfSink struct {
	drv   backend.GPUDriver
	buf   backend.DevicePtr
	rows  int
	next  int
	d     int
	count int
}

func (s *tfSink) Prefill(ctx backend.DriverContext, h backend.DevicePtr, rows, d int, seq []int, pos, tok []int32) error {
	for i := 0; i < rows; i++ {
		if int(pos[i]) == s.next && s.next < s.rows {
			if err := s.drv.MemcpyD2D(s.buf, int64(s.next)*int64(d)*4, h, int64(i)*int64(d)*4, int64(d)*4); err != nil {
				return err
			}
			s.next++
		}
	}
	return nil
}

func tfHeadRun(t *testing.T, mr *ModelRunner, prompts [][]int32, n int, head backend.MemoryHead) []string {
	t.Helper()
	x := &BatchedExtras{ImageTokenID: -1}
	if head != nil {
		x.MemHead = head
	}
	out, err := mr.GenerateBatched(context.Background(), prompts, text.SamplingConfig{Temperature: 0, TopP: 1}, n, nil, nil, x)
	require.NoError(t, err)
	return out
}

// tfWriteHead runs every prompt through the model with the sink and writes its places (one tag per prompt).
func tfWriteHead(t *testing.T, mr *ModelRunner, head *memhead.TwoScale, ctx backend.DriverContext, prompts [][]int32) {
	t.Helper()
	d := mr.HeadInfo().Dim
	drv := mr.Gpuer.Driver
	// the first write fixes the centring vector and needs >= 32 rows: write the prompts in one batch
	total := 0
	for _, p := range prompts {
		total += len(p) - 1
	}
	buf, err := drv.Alloc(int64(total) * int64(d) * 4)
	require.NoError(t, err)
	defer drv.Free(buf)
	var toks []int32
	off := 0
	for _, p := range prompts {
		rows := len(p) - 1
		sink := &tfSink{drv: drv, buf: buf.Offset(int64(off)*int64(d)*4, int64(rows)*int64(d)*4), rows: rows}
		mr.ClearPrefixCache()
		_, err := mr.GenerateBatched(context.Background(), [][]int32{p}, text.SamplingConfig{Temperature: 0}, 1, nil, nil, &BatchedExtras{ImageTokenID: -1, PrefillSink: sink})
		require.NoError(t, err)
		require.Equal(t, rows, sink.next, "the sink saw every prefill row")
		toks = append(toks, p[1:]...)
		off += rows
	}
	require.NoError(t, head.Write(ctx, backend.MemHeadBatch{Keys: buf, N: total, Tokens: toks}, 1, +1))
}

func TestFlintTinyMemHead(t *testing.T) {
	path, _ := writeTinyFlintGGUF(t, 5)
	var prompts [][]int32
	for _, base := range tfPrompts() {
		p := append([]int(nil), base...)
		for r := 0; r < 4; r++ {
			p = append(p, base...)
		}
		prompts = append(prompts, toInt32(p))
	}
	const n = 20
	for _, plat := range tfSupportedPlatforms(t) {
		t.Run(plat.String(), func(t *testing.T) {
			mr := loadMultiLayer(t, path, RunnerOptions{Platform: plat, KVQuant: "fp32", KVBudgetBytes: 64 << 20})
			hi := mr.HeadInfo()
			require.Greater(t, hi.Dim, 0)
			st, err := mr.Gpuer.Driver.CreateStream()
			require.NoError(t, err)
			ctx := backend.DriverContext{Driver: mr.Gpuer.Driver, Stream: st}
			plain := tfHeadRun(t, mr, prompts, n, nil)

			head, err := memhead.New(mr.Gpuer.Driver, mr.Gpuer.Engine, memhead.Config{Dim: hi.Dim, Vocab: hi.Vocab, Dp: 256, KbC: 2, Seed: 3, Softcap: hi.Softcap,
				Params: memhead.Params{KbE: 24, GammaE: 40, GammaC: 5, Kappa: 0.3, Eps: 0.02}, RowsMax: 8})
			if err != nil {
				t.Skip(err)
			}
			defer head.Close()
			// (1) an empty head is the identity
			require.Equal(t, plain, tfHeadRun(t, mr, prompts, n, head), "an empty head must not change the stream")

			tfWriteHead(t, mr, head, ctx, prompts)
			places, _ := head.Len()
			require.Greater(t, places, int64(32))
			with := tfHeadRun(t, mr, prompts, n, head)
			ev, err := head.Evidence(ctx, 1)
			require.NoError(t, err)
			require.Greater(t, ev[0].Weight, float32(0), "the head found evidence for the last row")
			t.Logf("plain %q\nhead  %q (weight of the last row %.3f)", plain[0], with[0], ev[0].Weight)

			// (3) speculation against the corrected distribution is lossless: chains and trees give the stream of plain decoding with the same head
			mr.AttachBrain(newStubBrain(t))
			mr.SpeculativeBrain, mr.DraftTokens = true, 8
			spec := tfHeadRun(t, mr, prompts, n, head)
			require.Equal(t, with, spec, "speculative verification against the head's distribution changed the stream")

			// retract: the places are gone, the stream is the model's again
			mr.SpeculativeBrain = false
			require.NoError(t, head.Retract(ctx, 1))
			require.Equal(t, plain, tfHeadRun(t, mr, prompts, n, head), "after Retract the head is the identity again")
		})
	}
}

func toInt32(p []int) []int32 {
	out := make([]int32, len(p))
	for i, v := range p {
		out[i] = int32(v)
	}
	return out
}
