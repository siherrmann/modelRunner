package extract

// PyTorch reference tests for the GLiNER / GLiREL path. Same infrastructure as gpuer/tests/shaders/torch*_test.go
// (gpuer/tests/torchref: Docker container via testcontainers, clean skip when unavailable -- no Python on the host). Every test
// runs the packed MathEngine operations (GemmBiasAct, DisentangledAttentionPacked, BiLSTMPacked, SpanHiddenPacked) on the CPU
// platform and, where present, on ROCm. The model tests need the gliner/glirel stack of tests/torchref/requirements-extract.txt
// (skip if missing).
//
//   cd modelrunner && go test -timeout 900s -run TestTorch ./modalities/extract

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/torchref"
)

// testPlatform is one platform under test: its driver context, engine, driver and a batch runtime on top.
type testPlatform struct {
	name string
	ctx  backend.DriverContext
	eng  backend.MathEngine
	drv  backend.GPUDriver
	rt   *batchRT
	f16  bool // GemmBiasAct computes with fp16 weights (looser tolerances)
}

// tol picks the tolerance: fp32 platforms get f32, fp16-weight platforms f16.
func (p testPlatform) tol(f32, f16 float64) float64 {
	if p.f16 {
		return f16
	}
	return f32
}

// forEachPlatform runs fn as a subtest on the CPU platform and on ROCm when available.
func forEachPlatform(t *testing.T, fn func(t *testing.T, p testPlatform)) {
	t.Helper()
	t.Run("cpu", func(t *testing.T) {
		ctx, eng, drv := newTestGPU(t)
		rt, err := newBatchRT(ctx, eng)
		require.NoError(t, err)
		fn(t, testPlatform{"cpu", ctx, eng, drv, rt, eng.GemmWeightType() == backend.QUANT_FP_16})
	})
	t.Run("rocm", func(t *testing.T) {
		g, err := gpuer.New(gpuer.PLATFORM_RO_CM)
		if err != nil || g == nil || g.Driver == nil {
			t.Skipf("ROCm backend unavailable: %v", err)
		}
		t.Cleanup(func() { _ = g.Close() })
		ctx := backend.DriverContext{Driver: g.Driver}
		rt, err := newBatchRT(ctx, g.Engine)
		require.NoError(t, err)
		fn(t, testPlatform{"rocm", ctx, g.Engine, g.Driver, rt, g.Engine.GemmWeightType() == backend.QUANT_FP_16})
	})
}

func randVec(r *rand.Rand, n int, std float64) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = float32(r.NormFloat64() * std)
	}
	return v
}

// closeTo compares got with the PyTorch reference want: tolerance relTol * max|want| + 1e-6 (NaN fails explicitly).
func closeTo(t *testing.T, got, want []float32, relTol float64, what string) {
	t.Helper()
	require.Equal(t, len(want), len(got), "%s: length", what)
	var maxAbs float64
	for i := range want {
		require.Falsef(t, math.IsNaN(float64(got[i])) || math.IsNaN(float64(want[i])), "%s: NaN at %d (got %v want %v)", what, i, got[i], want[i])
		maxAbs = math.Max(maxAbs, math.Abs(float64(want[i])))
	}
	tol := maxAbs*relTol + 1e-6
	worst, wi := 0.0, 0
	for i := range want {
		if d := math.Abs(float64(got[i]) - float64(want[i])); d > worst {
			worst, wi = d, i
		}
	}
	t.Logf("%s: max|want| %.3g, worst diff %.3g at %d (tol %.3g)", what, maxAbs, worst, wi, tol)
	require.LessOrEqualf(t, worst, tol, "%s: worst difference %.3e at %d (got %v want %v)", what, worst, wi, got[wi], want[wi])
}

// ---------------------------------------------------------------- GemmBiasAct (any k, bias, GELU / ReLU epilogue)
func TestTorchGemmBiasAct(t *testing.T) {
	env := torchref.Shared(t)
	forEachPlatform(t, func(t *testing.T, p testPlatform) {
		r := rand.New(rand.NewSource(1))
		type tc struct {
			m, k, n int
			act     backend.ActKind
			bias    bool
		}
		cases := []tc{
			{300, 768, 512, backend.ACT_NONE, false}, {17, 1024, 3072, backend.ACT_GELU, true}, {1000, 1024, 1024, backend.ACT_RELU, true},
			{45, 100, 37, backend.ACT_GELU, true}, // k % 32 != 0, n not a tile multiple
			{130, 96, 130, backend.ACT_NONE, true},
		}
		for _, c := range cases {
			a, w, b := randVec(r, c.m*c.k, 1), randVec(r, c.n*c.k, 0.05), randVec(r, c.n, 0.2)
			out := env.Run(t, `
import torch, protocol
t, p, _ = protocol.load()
y = torch.from_numpy(t["a"]) @ torch.from_numpy(t["w"]).T
if p["bias"]: y = y + torch.from_numpy(t["b"])
if p["act"] == 1: y = torch.nn.functional.gelu(y)
if p["act"] == 2: y = torch.relu(y)
protocol.save(y=y.numpy())
`, map[string]any{"bias": c.bias, "act": int(c.act)}, map[string]torchref.Tensor{"a": torchref.T(a, c.m, c.k), "w": torchref.T(w, c.n, c.k), "b": torchref.T(b, c.n)})
			da, _ := uploadFloat32(p.drv, a)
			dw, _ := uploadFloat32(p.drv, w)
			db, _ := uploadFloat32(p.drv, b)
			if !c.bias {
				db = nil
			}
			dc, err := p.drv.Alloc(int64(c.m*c.n) * 4)
			require.NoError(t, err)
			require.NoError(t, p.rt.gemmAct(da, dw, db, dc, c.m, c.k, c.n, c.act))
			require.NoError(t, p.rt.sync())
			got, _ := downloadFloat32(p.drv, dc, c.m*c.n)
			closeTo(t, got, out["y"].Data, p.tol(2e-5, 5e-3), fmt.Sprintf("%s GemmBiasAct m%d k%d n%d act%d bias%v vs torch fp32", p.name, c.m, c.k, c.n, c.act, c.bias))
			for _, d := range []backend.DevicePtr{da, dw, dc} {
				p.drv.Free(d)
			}
		}
	})
}

// ---------------------------------------------------------------- MLP (Linear-ReLU-Linear)
func TestTorchMLP(t *testing.T) {
	env := torchref.Shared(t)
	forEachPlatform(t, func(t *testing.T, p testPlatform) {
		r := rand.New(rand.NewSource(2))
		const rows, in, mid, outd = 37, 768, 3072, 768
		x := randVec(r, rows*in, 1)
		w1, b1 := randVec(r, mid*in, 0.04), randVec(r, mid, 0.1)
		w2, b2 := randVec(r, outd*mid, 0.02), randVec(r, outd, 0.1)
		res := env.Run(t, `
import torch, protocol
t, p, _ = protocol.load()
f = lambda k: torch.from_numpy(t[k])
y = torch.relu(f("x") @ f("w1").T + f("b1")) @ f("w2").T + f("b2")
protocol.save(y=y.numpy())
`, nil, map[string]torchref.Tensor{"x": torchref.T(x, rows, in), "w1": torchref.T(w1, mid, in), "b1": torchref.T(b1, mid),
			"w2": torchref.T(w2, outd, mid), "b2": torchref.T(b2, outd)})
		mlp, err := newGPUMLP(p.drv, w1, b1, w2, b2, in, mid, outd)
		require.NoError(t, err)
		dx, _ := uploadFloat32(p.drv, x)
		d2, err := p.rt.mlp(mlp, dx, rows)
		require.NoError(t, err)
		require.NoError(t, p.rt.sync())
		got, _ := downloadFloat32(p.drv, d2, rows*outd)
		closeTo(t, got, res["y"].Data, p.tol(2e-4, 8e-3), p.name+" MLP")
		p.rt.release()
	})
}

// ---------------------------------------------------------------- BiLSTMPacked vs torch.nn.LSTM(bidirectional)
func TestTorchBiLSTM(t *testing.T) {
	env := torchref.Shared(t)
	forEachPlatform(t, func(t *testing.T, p testPlatform) {
		for _, c := range []struct{ I, H int }{{96, 128}, {128, 256}, {192, 384}} { // 384 = GLiREL, 256 = GLiNER hidden of one direction
			t.Run(fmt.Sprintf("H%d", c.H), func(t *testing.T) { runBiLSTMCase(t, env, p, c.I, c.H) })
		}
	})
}

func runBiLSTMCase(t *testing.T, env *torchref.Env, p testPlatform, I, H int) {
	r := rand.New(rand.NewSource(3))
	lens := []int{5, 17, 40, 1, 23}
	W := 0
	for _, l := range lens {
		W += l
	}
	x := randVec(r, W*I, 1)
	ins := map[string]torchref.Tensor{"x": torchref.T(x, W, I)}
	var wts [2][4][]float32
	for d := 0; d < 2; d++ {
		wts[d] = [4][]float32{randVec(r, 4*H*I, 0.08), randVec(r, 4*H*H, 0.08), randVec(r, 4*H, 0.1), randVec(r, 4*H, 0.1)}
		for k, name := range []string{"wih", "whh", "bih", "bhh"} {
			shape := []int{4 * H, I}
			switch k {
			case 1:
				shape = []int{4 * H, H}
			case 2, 3:
				shape = []int{4 * H}
			}
			ins[name+string(rune('0'+d))] = torchref.T(wts[d][k], shape...)
		}
	}
	params := map[string]any{"lens": lens, "H": H, "I": I}
	res := env.Run(t, `
import torch, protocol
t, p, _ = protocol.load()
f = lambda k: torch.from_numpy(t[k])
H, I = p["H"], p["I"]
m = torch.nn.LSTM(I, H, batch_first=True, bidirectional=True)
with torch.no_grad():
    for d, sfx in ((0, ""), (1, "_reverse")):
        getattr(m, "weight_ih_l0" + sfx).copy_(f("wih%d" % d)); getattr(m, "weight_hh_l0" + sfx).copy_(f("whh%d" % d))
        getattr(m, "bias_ih_l0" + sfx).copy_(f("bih%d" % d)); getattr(m, "bias_hh_l0" + sfx).copy_(f("bhh%d" % d))
    outs, o = [], 0
    for L in p["lens"]:
        y, _ = m(f("x")[o:o + L].unsqueeze(0)); outs.append(y[0]); o += L
protocol.save(y=torch.cat(outs).numpy())
`, params, ins)
	want := res["y"].Data
	fw, err := newGPULSTMWeights(p.drv, wts[0][0], wts[0][1], wts[0][2], wts[0][3], H, I)
	require.NoError(t, err)
	bw, err := newGPULSTMWeights(p.drv, wts[1][0], wts[1][1], wts[1][2], wts[1][3], H, I)
	require.NoError(t, err)
	dx, _ := uploadFloat32(p.drv, x)
	fl, err := p.rt.newBatchLSTM(fw, bw)
	require.NoError(t, err)
	ws, wl := make([]int32, len(lens)), make([]int32, len(lens))
	o := 0
	for i, l := range lens {
		ws[i], wl[i] = int32(o), int32(l)
		o += l
	}
	dWS, _ := p.rt.upload32(ws)
	dWL, _ := p.rt.upload32(wl)
	dy, err := p.rt.lstm(fl, dx, W, len(lens), dWS, dWL)
	require.NoError(t, err)
	require.NoError(t, p.rt.sync())
	got, _ := downloadFloat32(p.drv, dy, W*2*H)
	closeTo(t, got, want, p.tol(2e-4, 8e-3), p.name+" BiLSTMPacked")
	p.rt.release()
}

// ---------------------------------------------------------------- DeBERTa disentangled attention vs transformers
func TestTorchDisentangledAttention(t *testing.T) {
	env := torchref.Shared(t)
	env.RequireModules(t, "transformers")
	forEachPlatform(t, func(t *testing.T, p testPlatform) {
		// the second case has a 420-token sequence: the tiled kernel's shared-memory budget is exceeded and the wave kernel runs
		for _, lens := range [][]int{{3, 11, 30, 1, 57}, {3, 420, 17}} {
			t.Run(fmt.Sprintf("maxlen%d", lens[1]), func(t *testing.T) { runAttnCase(t, env, p, lens) })
		}
	})
}

func runAttnCase(t *testing.T, env *torchref.Env, p testPlatform, lens []int) {
	const H, heads, hd, R, maxRel = 256, 4, 64, 32, 64
	W := 0
	for _, l := range lens {
		W += l
	}
	r := rand.New(rand.NewSource(4))
	x := randVec(r, W*H, 1)
	res := env.Run(t, `
import torch, protocol
from transformers import DebertaV2Config
from transformers.models.deberta_v2.modeling_deberta_v2 import DebertaV2Model
t, p, _ = protocol.load()
H, R = p["H"], p["R"]
torch.manual_seed(5)
cfg = DebertaV2Config(vocab_size=100, hidden_size=H, num_hidden_layers=1, num_attention_heads=p["heads"], intermediate_size=2 * H,
    max_position_embeddings=p["maxRel"], relative_attention=True, position_buckets=R, norm_rel_ebd="layer_norm", share_att_key=True,
    pos_att_type=["p2c", "c2p"], position_biased_input=False, type_vocab_size=0, layer_norm_eps=1e-7)
m = DebertaV2Model(cfg).eval()
with torch.no_grad():
    for n, q in m.named_parameters():
        if "rel_embeddings" in n or "proj" in n: q.normal_(0, 0.3 if "rel_emb" in n else 0.08)
sa = m.encoder.layer[0].attention.self
rel = m.encoder.get_rel_embedding()[: 2 * R]
x = torch.from_numpy(t["x"])
outs, qs, ks, vs, o = [], [], [], [], 0
with torch.no_grad():
    for L in p["lens"]:
        xs = x[o:o + L].unsqueeze(0)
        mask = torch.ones(1, 1, L, L, dtype=torch.long)
        rp = m.encoder.get_rel_pos(xs, None, None)
        r_ = sa(xs, mask, output_attentions=False, query_states=None, relative_pos=rp, rel_embeddings=rel)
        outs.append((r_[0] if isinstance(r_, tuple) else r_)[0])
        qs.append(sa.query_proj(xs)[0]); ks.append(sa.key_proj(xs)[0]); vs.append(sa.value_proj(xs)[0]); o += L
    pk = sa.key_proj(rel); pq = sa.query_proj(rel)
protocol.save(out=torch.cat(outs).numpy(), q=torch.cat(qs).numpy(), k=torch.cat(ks).numpy(), v=torch.cat(vs).numpy(), pk=pk.numpy(), pq=pq.numpy())
`, map[string]any{"H": H, "R": R, "heads": heads, "maxRel": maxRel, "lens": lens}, map[string]torchref.Tensor{"x": torchref.T(x, W, H)})
	up := func(n string) backend.DevicePtr { d, _ := uploadFloat32(p.drv, res[n].Data); return d }
	dq, dk, dv, dpk, dpq := up("q"), up("k"), up("v"), up("pk"), up("pq")
	do, err := p.drv.Alloc(int64(W*H) * 4)
	require.NoError(t, err)
	lay, err := p.rt.layout(lens)
	require.NoError(t, err)
	scale := float32(math.Sqrt(float64(hd) * 3))
	require.NoError(t, p.eng.DisentangledAttentionPacked(p.ctx, dq, dk, dv, dpk, dpq, do, lay, heads, hd, R, R, maxRel, scale, true, true))
	require.NoError(t, p.rt.sync())
	got, _ := downloadFloat32(p.drv, do, W*H)
	closeTo(t, got, res["out"].Data, 2e-4, p.name+" DisentangledAttentionPacked vs transformers DisentangledSelfAttention (fp32)")
	p.rt.release()
}

// ---------------------------------------------------------------- GLiNER span hidden gather-add
func TestTorchSpanHidden(t *testing.T) {
	env := torchref.Shared(t)
	forEachPlatform(t, func(t *testing.T, p testPlatform) {
		const MW, mid = 12, 512
		lens := []int{4, 15, 1, 9}
		W := 0
		wordEnd := []int32{}
		for _, l := range lens {
			for i := 0; i < l; i++ {
				wordEnd = append(wordEnd, int32(W+l))
			}
			W += l
		}
		r := rand.New(rand.NewSource(6))
		A, Bm, b1 := randVec(r, W*mid, 1), randVec(r, W*mid, 1), randVec(r, mid, 0.5)
		we := make([]float32, W)
		for i, e := range wordEnd {
			we[i] = float32(e)
		}
		res := env.Run(t, `
import torch, protocol
t, p, _ = protocol.load()
A, B, b1, we = (torch.from_numpy(t[k]) for k in ("A", "B", "b1", "we"))
MW = p["MW"]; W = A.shape[0]
out = torch.zeros(W * MW, A.shape[1])
for w in range(W):
    for width in range(MW):
        e = w + width
        if e >= int(we[w]): e = w
        out[w * MW + width] = torch.relu(A[w] + B[e] + b1)
protocol.save(out=out.numpy())
`, map[string]any{"MW": MW}, map[string]torchref.Tensor{"A": torchref.T(A, W, mid), "B": torchref.T(Bm, W, mid), "b1": torchref.T(b1, mid), "we": torchref.T(we, W)})
		dA, _ := uploadFloat32(p.drv, A)
		dB, _ := uploadFloat32(p.drv, Bm)
		db, _ := uploadFloat32(p.drv, b1)
		dwe, _ := p.rt.upload32(wordEnd)
		out, err := p.drv.Alloc(int64(W*MW*mid) * 4)
		require.NoError(t, err)
		require.NoError(t, p.eng.SpanHiddenPacked(p.ctx, dA, dB, db, out, dwe, W, MW, mid))
		require.NoError(t, p.rt.sync())
		got, _ := downloadFloat32(p.drv, out, W*MW*mid)
		closeTo(t, got, res["out"].Data, 1e-6, p.name+" SpanHiddenPacked")
		p.rt.release()
	})
}

// ---------------------------------------------------------------- end-to-end vs the Python gliner/glirel packages (live)
const extractRefScript = `
import json, numpy as np, protocol, extract_ref as R
t, p, _ = protocol.load()
texts = p["texts"]; ent_thr = p["ent_thr"]; min_score = p["min_score"]
gl = R.load_gliner("/work")  # the torchref container mounts its work folder here
rl = R.load_glirel(p["strategy"])
ents_out, rels_out = [], []
for ai, text in enumerate(texts):
    ws, ents = R.entities(gl, text, R.ENT_LABELS, ent_thr)
    for i, e in enumerate(ents):
        ents_out.append([ai, i, e["start"], e["end"], R.ENT_LABELS.index(e["label"]), e["score"]])
    for r in R.relations(rl, ws, ents, R.REL_LABELS, min_score):
        rels_out.append([ai, r["head"], r["tail"], R.REL_LABELS.index(r["label"]), r["score"], 0])
protocol.save(ents=np.array(ents_out, dtype="f4").reshape(-1, 6), rels=np.array(rels_out, dtype="f4").reshape(-1, 6))
`

func TestTorchExtractEndToEnd(t *testing.T) {
	env := torchref.Shared(t)
	env.RequireModules(t, "gliner", "glirel", "transformers", "safetensors", "sentencepiece")
	fx := loadGoldFixture(t)
	n := 12
	texts := make([]string, n)
	for i := range texts {
		texts[i] = fx.Atoms[i].Text
	}
	res := env.Run(t, extractRefScript, map[string]any{"texts": texts, "ent_thr": 0.3, "min_score": 0.05, "strategy": "both"}, nil)
	ref := pyResultFromTensors(res["ents"], res["rels"], n)
	for _, plat := range goldPlatforms(t) {
		p := newGoldPipeline(t, plat)
		got := runGoldPaths(t, p, texts, 0.3, 0.05)
		for _, path := range []string{"run", "many"} {
			compareToPython(t, plat.String()+"/"+path, got[path], ref, 0.03, 0.02)
		}
		p.Close()
	}
}
