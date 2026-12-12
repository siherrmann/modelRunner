package ops_test

import (
	"math/rand"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/internal/gradcheck"
	"github.com/siherrmann/modelrunner/core/training/internal/torchtest"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
)

func tt(t *tensor.T) torchtest.Tensor { return torchtest.Tensor{Shape: t.Shape, Data: t.Data} }

func TestTorchAttention(t *testing.T) {
	for _, c := range []struct {
		name          string
		T, nh, nkv, d int
		window        int
		softcap       float32
		scale         float32
		bidir         bool
	}{
		{"mha", 33, 4, 4, 64, 0, 0, 0, false},
		{"gqa_qwen35_shape", 40, 24, 4, 256, 0, 0, 0, false},
		{"gemma_global_hd512", 24, 8, 2, 512, 0, 0, 1, false},
		{"sliding_window", 50, 8, 2, 128, 16, 0, 1, false},
		{"softcap", 30, 4, 2, 64, 0, 20, 0, false},
		{"bidirectional", 21, 4, 1, 64, 0, 0, 0, true},
	} {
		t.Run(c.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(41))
			op := &ops.Attention{NHeads: c.nh, NKV: c.nkv, HeadDim: c.d, Window: c.window, Softcap: c.softcap, Scale: c.scale, Bidirectional: c.bidir}
			q, k, v := gradcheck.Randn(rng, 1, c.T, c.nh*c.d), gradcheck.Randn(rng, 1, c.T, c.nkv*c.d), gradcheck.Randn(rng, 1, c.T, c.nkv*c.d)
			dy := gradcheck.Randn(rng, 1, c.T, c.nh*c.d)
			o, g := run(op, []*tensor.T{q, k, v}, dy)
			scale := float64(c.scale)
			if c.scale == 0 {
				scale = 1 / sqrt(float64(c.d))
			}
			ref := torchtest.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
T, nH, nKV, D, W, cap, scale, bidir = int(p["T"]), int(p["nH"]), int(p["nKV"]), int(p["D"]), int(p["W"]), float(p["cap"]), float(p["scale"]), int(p["bidir"])
def P(n, *s): return torch.tensor(ins[n], dtype=torch.float64).reshape(*s).requires_grad_(True)
q, k, v = P("q", T, nH, D), P("k", T, nKV, D), P("v", T, nKV, D)
g = nH // nKV
kk, vv = k.repeat_interleave(g, dim=1), v.repeat_interleave(g, dim=1)      # query head h reads kv head h // g
s = torch.einsum('ihd,jhd->hij', q, kk) * scale
if cap > 0: s = cap * torch.tanh(s / cap)
i = torch.arange(T)[:, None]; j = torch.arange(T)[None, :]
vis = torch.ones(T, T, dtype=torch.bool) if bidir else (j <= i)
if W > 0 and not bidir: vis = vis & (j > i - W)
s = s.masked_fill(~vis, float('-inf'))
o = torch.einsum('hij,jhd->ihd', torch.softmax(s, dim=-1), vv)
dy = torch.tensor(ins["dy"], dtype=torch.float64).reshape(T, nH, D)
(o * dy).sum().backward()
protocol.save(o=o.detach(), dq=q.grad, dk=k.grad, dv=v.grad)
`, map[string]any{"T": c.T, "nH": c.nh, "nKV": c.nkv, "D": c.d, "W": c.window, "cap": float64(c.softcap), "scale": scale, "bidir": b2i(c.bidir)},
				map[string]torchtest.Tensor{"q": tt(q), "k": tt(k), "v": tt(v), "dy": tt(dy)})
			mustClose(t, "o", o.Data, ref["o"].Data, 2e-5)
			mustClose(t, "dq", g[0].Data, ref["dq"].Data, 5e-5)
			mustClose(t, "dk", g[1].Data, ref["dk"].Data, 5e-5)
			mustClose(t, "dv", g[2].Data, ref["dv"].Data, 5e-5)
		})
	}
}

func b2i(b bool) int {
	if b {
		return 1
	}
	return 0
}

func sqrt(x float64) float64 {
	// Newton iteration keeps this file free of a math import clash with helpers_test.go
	z := x
	for i := 0; i < 60; i++ {
		z = 0.5 * (z + x/z)
	}
	return z
}

func TestTorchRMSNorm(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	for _, c := range []struct {
		name        string
		dim, groups int
		offset      float32
		hasW        bool
	}{
		{"hidden_5120", 5120, 6, 0, true},
		{"gemma_offset", 640, 7, 1, true},
		{"per_head_256", 256, 24, 0, true},
		{"unscaled", 512, 5, 0, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			op := &ops.RMSNorm{Dim: c.dim, Eps: 1e-6, Offset: c.offset}
			var w *tensor.T
			if c.hasW {
				op.Weight = negParam(rng, "w", c.dim, -0.5, 0.5)
				w = op.Weight.W
			} else {
				w = tensor.New(c.dim)
			}
			x, dy := gradcheck.Randn(rng, 1, c.groups, c.dim), gradcheck.Randn(rng, 1, c.groups, c.dim)
			y, g := run(op, []*tensor.T{x}, dy)
			ref := torchtest.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
G, D, eps, off, hasW = int(p["G"]), int(p["D"]), float(p["eps"]), float(p["off"]), int(p["hasW"])
x = torch.tensor(ins["x"], dtype=torch.float64).reshape(G, D).requires_grad_(True)
w = torch.tensor(ins["w"], dtype=torch.float64).requires_grad_(True)
y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * ((w + off) if hasW else 1.0)
dy = torch.tensor(ins["dy"], dtype=torch.float64).reshape(G, D)
(y * dy).sum().backward()
protocol.save(y=y.detach(), dx=x.grad, dw=(w.grad if hasW else torch.zeros(D)))
`, map[string]any{"G": c.groups, "D": c.dim, "eps": 1e-6, "off": float64(c.offset), "hasW": b2i(c.hasW)},
				map[string]torchtest.Tensor{"x": tt(x), "w": tt(w), "dy": tt(dy)})
			mustClose(t, "y", y.Data, ref["y"].Data, 2e-5)
			mustClose(t, "dx", g[0].Data, ref["dx"].Data, 2e-5)
			if c.hasW {
				mustClose(t, "dw", op.Weight.G.Data, ref["dw"].Data, 2e-5)
			}
		})
	}
}

func TestTorchRoPE(t *testing.T) {
	rng := rand.New(rand.NewSource(43))
	for _, c := range []struct {
		name           string
		heads, hd, rot int
		theta          float64
		style          ops.RoPEStyle
		off            int
	}{
		{"neox", 4, 64, 64, 10000, ops.RoPENeoX, 0},
		{"interleaved", 4, 64, 64, 10000, ops.RoPEInterleaved, 0},
		{"qwen35_partial_rot64_of_256", 24, 256, 64, 1e7, ops.RoPENeoX, 0},
		{"gemma_global", 8, 512, 512, 1e6, ops.RoPENeoX, 0},
		{"offset", 2, 32, 32, 10000, ops.RoPENeoX, 17},
	} {
		t.Run(c.name, func(t *testing.T) {
			const T = 37
			op := &ops.RoPE{NHeads: c.heads, HeadDim: c.hd, RotaryDim: c.rot, Theta: c.theta, Style: c.style, PosOffset: c.off}
			x, dy := gradcheck.Randn(rng, 1, T, c.heads*c.hd), gradcheck.Randn(rng, 1, T, c.heads*c.hd)
			y, g := run(op, []*tensor.T{x}, dy)
			ref := torchtest.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
T, H, D, R, theta, style, off = int(p["T"]), int(p["H"]), int(p["D"]), int(p["R"]), float(p["theta"]), int(p["style"]), int(p["off"])
x = torch.tensor(ins["x"], dtype=torch.float64).reshape(T, H, D).requires_grad_(True)
pos = torch.arange(T, dtype=torch.float64) + off
inv = theta ** (-2.0 * torch.arange(R // 2, dtype=torch.float64) / R)
ang = pos[:, None] * inv[None, :]
c, s = torch.cos(ang)[:, None, :], torch.sin(ang)[:, None, :]
xr = x[..., :R]
if style == 0:   # NeoX: (i, i + R/2)
    a, b = xr[..., :R // 2], xr[..., R // 2:]
    y = torch.cat([a * c - b * s, a * s + b * c], dim=-1)
else:            # interleaved: (2i, 2i+1)
    a, b = xr[..., 0::2], xr[..., 1::2]
    y = torch.stack([a * c - b * s, a * s + b * c], dim=-1).reshape(T, H, R)
y = torch.cat([y, x[..., R:]], dim=-1)
dy = torch.tensor(ins["dy"], dtype=torch.float64).reshape(T, H, D)
(y * dy).sum().backward()
protocol.save(y=y.detach(), dx=x.grad)
`, map[string]any{"T": T, "H": c.heads, "D": c.hd, "R": c.rot, "theta": c.theta, "style": int(c.style), "off": c.off},
				map[string]torchtest.Tensor{"x": tt(x), "dy": tt(dy)})
			mustClose(t, "y", y.Data, ref["y"].Data, 1e-5)
			mustClose(t, "dx", g[0].Data, ref["dx"].Data, 1e-5)
		})
	}
}

func TestTorchGLUAndAct(t *testing.T) {
	rng := rand.New(rand.NewSource(44))
	for _, k := range []struct {
		kind  ops.ActKind
		torch string
	}{
		{ops.ActSiLU, "torch.nn.functional.silu(g)"},
		{ops.ActGELU, "torch.nn.functional.gelu(g)"},
		{ops.ActGELUTanh, "torch.nn.functional.gelu(g, approximate='tanh')"},
		{ops.ActSigmoid, "torch.sigmoid(g)"},
	} {
		t.Run(string(k.kind), func(t *testing.T) {
			op := &ops.GLU{Act: k.kind}
			gate, up, dy := gradcheck.Randn(rng, 2, 9, 129), gradcheck.Randn(rng, 1, 9, 129), gradcheck.Randn(rng, 1, 9, 129)
			y, g := run(op, []*tensor.T{gate, up}, dy)
			ref := torchtest.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
def P(n): return torch.tensor(ins[n], dtype=torch.float64).requires_grad_(True)
g, u = P("g"), P("u")
y = (`+k.torch+`) * u
y.backward(torch.tensor(ins["dy"], dtype=torch.float64))
protocol.save(y=y.detach(), dg=g.grad, du=u.grad)
`, nil, map[string]torchtest.Tensor{"g": tt(gate), "u": tt(up), "dy": tt(dy)})
			mustClose(t, "y", y.Data, ref["y"].Data, 2e-5)
			mustClose(t, "dgate", g[0].Data, ref["dg"].Data, 2e-5)
			mustClose(t, "dup", g[1].Data, ref["du"].Data, 2e-5)
		})
	}
}

func TestTorchHeadLoss(t *testing.T) {
	rng := rand.New(rand.NewSource(45))
	for _, c := range []struct {
		name  string
		cap   float32
		chunk int
	}{{"plain", 0, 0}, {"softcap_30", 30, 3}} {
		t.Run(c.name, func(t *testing.T) {
			const T, H, V = 9, 48, 211
			hp := param(rng, "head", 0.4, V, H)
			hp.Trainable = false
			op := &ops.HeadLoss{W: ops.NewDense(hp), Softcap: c.cap, Chunk: c.chunk}
			hidden := gradcheck.Randn(rng, 2, T, H)
			tg := &tensor.T{Shape: []int{T}, IDs: make([]int32, T), Data: make([]float32, T)}
			for i := range tg.IDs {
				tg.IDs[i] = int32(rng.Intn(V))
				tg.Data[i] = float32(rng.Intn(3)) * 0.5 // includes zeros: masked positions
			}
			ids := make([]float32, T)
			for i, v := range tg.IDs {
				ids[i] = float32(v)
			}
			dy := tensor.FromData([]float32{1}, 1)
			out, g := run(op, []*tensor.T{hidden, tg}, dy)
			ref := torchtest.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
T, H, V, cap = int(p["T"]), int(p["H"]), int(p["V"]), float(p["cap"])
h = torch.tensor(ins["h"], dtype=torch.float64).reshape(T, H).requires_grad_(True)
W = torch.tensor(ins["head"], dtype=torch.float64).reshape(V, H)
z = h @ W.t()
if cap > 0: z = cap * torch.tanh(z / cap)
w = torch.tensor(ins["wts"], dtype=torch.float64)
tgt = torch.tensor(ins["ids"], dtype=torch.float64).long()
loss = (w * torch.nn.functional.cross_entropy(z, tgt, reduction='none')).sum()
loss.backward()
acc = (w * (z.argmax(-1) == tgt).double()).sum()
protocol.save(loss=loss.detach().reshape(1), dh=h.grad, acc=acc.detach().reshape(1), wsum=w.sum().reshape(1))
`, map[string]any{"T": T, "H": H, "V": V, "cap": float64(c.cap)},
				map[string]torchtest.Tensor{"h": tt(hidden), "head": tt(hp.W), "wts": {Shape: []int{T}, Data: tg.Data}, "ids": {Shape: []int{T}, Data: ids}})
			mustClose(t, "loss", out.Data, ref["loss"].Data, 1e-5)
			mustClose(t, "dhidden", g[0].Data, ref["dh"].Data, 1e-5)
			if got, want := float32(op.LastCorrect), ref["acc"].Data[0]; got != want {
				t.Errorf("weighted correct = %v, torch %v", got, want)
			}
			if got, want := float32(op.LastWeight), ref["wsum"].Data[0]; got != want {
				t.Errorf("weight sum = %v, torch %v", got, want)
			}
		})
	}
}
