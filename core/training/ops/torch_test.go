package ops_test

import (
	"math/rand"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/internal/gradcheck"
	"github.com/siherrmann/modelrunner/core/training/internal/torchtest"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// The torch scripts below are the semantic authority: they are the models'
// reference forward written in float64 PyTorch, and the gradients come from
// autograd, not from this repo's derivation.

// run executes op forward and backward on host and returns output + input grads.
func run(op ops.Op, in []*tensor.T, dy *tensor.T) (*tensor.T, []*tensor.T) {
	out, saved := op.Forward(in)
	need := make([]bool, len(in))
	for i := range need {
		need[i] = in[i].IDs == nil
	}
	return out, op.Backward(&ops.BackCtx{In: in, Out: out, Saved: saved, NeedIn: need}, dy)
}

func mustClose(t *testing.T, what string, got, want []float32, tol float64) {
	t.Helper()
	if e := torchtest.RelRMS(got, want); e > tol {
		t.Errorf("%s: rel-RMS %.3e > %.0e vs torch", what, e, tol)
	}
}

const deltaScript = `
import torch, protocol
ins, p, blobs = protocol.load()
T, VH, KH, D = int(p["T"]), int(p["VH"]), int(p["KH"]), int(p["D"])
def P(name, *shape):
    return torch.tensor(ins[name], dtype=torch.float64).reshape(*shape).requires_grad_(True)
q, k, v = P("q", T, KH, D), P("k", T, KH, D), P("v", T, VH, D)
br, ar = P("br", T, VH), P("ar", T, VH)
dt, A = P("dt", VH), P("A", VH)
S = [torch.zeros(D, D, dtype=torch.float64) for _ in range(VH)]
outs = []
for t in range(T):
    row = []
    for vh in range(VH):
        kh = vh % KH                       # key heads are tiled over value heads
        qt, kt = q[t, kh], k[t, kh]
        beta  = torch.sigmoid(br[t, vh])
        decay = torch.exp(torch.nn.functional.softplus(ar[t, vh] + dt[vh]) * A[vh])
        Sd = S[vh] * decay
        kvm = (Sd * kt.unsqueeze(1)).sum(dim=0)
        delta = beta * (v[t, vh] - kvm)
        S[vh] = Sd + torch.outer(kt, delta)
        row.append((S[vh] * qt.unsqueeze(1)).sum(dim=0))
    outs.append(torch.stack(row))
o = torch.stack(outs)
dy = torch.tensor(ins["dy"], dtype=torch.float64).reshape(T, VH, D)
(o * dy).sum().backward()
protocol.save(o=o.detach(), dq=q.grad, dk=k.grad, dv=v.grad, dbr=br.grad, dar=ar.grad, dA=A.grad, ddt=dt.grad)
`

func TestTorchGatedDeltaRule(t *testing.T) {
	for _, c := range []struct {
		name         string
		T, nv, nk, d int
		every        int
	}{
		{"headDim64", 5, 4, 2, 64, 16},
		{"headDim128_tiled_chunked", 7, 6, 2, 128, 3},
		{"qwen35_ratio_3", 6, 6, 2, 128, 16}, // nv/nk = 3 as in the 27B model (48/16)
	} {
		t.Run(c.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(31))
			op := deltaOp(rng, c.nv, c.nk, c.d, c.every)
			in := deltaInputs(rng, c.T, c.nv, c.nk, c.d)
			dy := gradcheck.Randn(rng, 1, c.T, c.nv*c.d)
			o, g := run(op, in, dy)
			ref := torchtest.Run(t, deltaScript, map[string]any{"T": c.T, "VH": c.nv, "KH": c.nk, "D": c.d}, map[string]torchtest.Tensor{
				"q": {Shape: in[0].Shape, Data: in[0].Data}, "k": {Shape: in[1].Shape, Data: in[1].Data},
				"v": {Shape: in[2].Shape, Data: in[2].Data}, "br": {Shape: in[3].Shape, Data: in[3].Data},
				"ar": {Shape: in[4].Shape, Data: in[4].Data}, "dt": {Shape: []int{c.nv}, Data: op.DtBias.W.Data},
				"A": {Shape: []int{c.nv}, Data: op.A.W.Data}, "dy": {Shape: dy.Shape, Data: dy.Data},
			})
			mustClose(t, "output", o.Data, ref["o"].Data, 1e-4)
			for i, name := range []string{"dq", "dk", "dv", "dbr", "dar"} {
				mustClose(t, name, g[i].Data, ref[name].Data, 1e-4)
			}
			mustClose(t, "dA", op.A.G.Data, ref["dA"].Data, 1e-4)
			mustClose(t, "ddt", op.DtBias.G.Data, ref["ddt"].Data, 1e-4)
		})
	}
}

func TestTorchGatedRMSNorm(t *testing.T) {
	rng := rand.New(rand.NewSource(32))
	const G, D, T = 6, 128, 5
	op := &ops.GatedRMSNorm{D: D, Eps: 1e-6, Weight: negParam(rng, "w", D, 0.5, 1.5)}
	o, z := gradcheck.Randn(rng, 1, T, G*D), gradcheck.Randn(rng, 2, T, G*D)
	dy := gradcheck.Randn(rng, 1, T, G*D)
	y, g := run(op, []*tensor.T{o, z}, dy)
	ref := torchtest.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
T, G, D, eps = int(p["T"]), int(p["G"]), int(p["D"]), float(p["eps"])
def P(n, *s): return torch.tensor(ins[n], dtype=torch.float64).reshape(*s).requires_grad_(True)
o, z, w = P("o", T, G, D), P("z", T, G, D), P("w", D)
rms = torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + eps)
y = o * rms * w * torch.nn.functional.silu(z)
dy = torch.tensor(ins["dy"], dtype=torch.float64).reshape(T, G, D)
(y * dy).sum().backward()
protocol.save(y=y.detach(), do=o.grad, dz=z.grad, dw=w.grad)
`, map[string]any{"T": T, "G": G, "D": D, "eps": 1e-6}, map[string]torchtest.Tensor{
		"o": {Shape: o.Shape, Data: o.Data}, "z": {Shape: z.Shape, Data: z.Data},
		"w": {Shape: []int{D}, Data: op.Weight.W.Data}, "dy": {Shape: dy.Shape, Data: dy.Data},
	})
	mustClose(t, "y", y.Data, ref["y"].Data, 1e-5)
	mustClose(t, "do", g[0].Data, ref["do"].Data, 1e-5)
	mustClose(t, "dz", g[1].Data, ref["dz"].Data, 1e-5)
	mustClose(t, "dw", op.Weight.G.Data, ref["dw"].Data, 1e-5)
}

func TestTorchL2Norm(t *testing.T) {
	rng := rand.New(rand.NewSource(33))
	const H, D, T = 4, 128, 6
	op := &ops.L2Norm{Dim: D, Eps: 1e-6}
	x, dy := gradcheck.Randn(rng, 1, T, H*D), gradcheck.Randn(rng, 1, T, H*D)
	y, g := run(op, []*tensor.T{x}, dy)
	ref := torchtest.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
T, H, D, eps = int(p["T"]), int(p["H"]), int(p["D"]), float(p["eps"])
x = torch.tensor(ins["x"], dtype=torch.float64).reshape(T, H, D).requires_grad_(True)
y = x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)
dy = torch.tensor(ins["dy"], dtype=torch.float64).reshape(T, H, D)
(y * dy).sum().backward()
protocol.save(y=y.detach(), dx=x.grad)
`, map[string]any{"T": T, "H": H, "D": D, "eps": 1e-6}, map[string]torchtest.Tensor{
		"x": {Shape: x.Shape, Data: x.Data}, "dy": {Shape: dy.Shape, Data: dy.Data},
	})
	mustClose(t, "y", y.Data, ref["y"].Data, 1e-5)
	mustClose(t, "dx", g[0].Data, ref["dx"].Data, 1e-5)
}

func TestTorchCausalConv1D(t *testing.T) {
	rng := rand.New(rand.NewSource(34))
	for _, c := range []struct {
		name    string
		C, K, T int
		act     ops.ActKind
	}{
		{"qwen35_k4_silu", 192, 4, 9, ops.ActSiLU},
		{"k3_plain", 64, 3, 5, ""},
		{"k1", 33, 1, 4, ops.ActSiLU},
	} {
		t.Run(c.name, func(t *testing.T) {
			op := &ops.CausalConv1D{C: c.C, K: c.K, Weight: negParam(rng, "w", c.C*c.K, -1, 1), Act: c.act}
			x, dy := gradcheck.Randn(rng, 1, c.T, c.C), gradcheck.Randn(rng, 1, c.T, c.C)
			y, g := run(op, []*tensor.T{x}, dy)
			silu := "0"
			if c.act == ops.ActSiLU {
				silu = "1"
			}
			ref := torchtest.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
T, C, K = int(p["T"]), int(p["C"]), int(p["K"])
x = torch.tensor(ins["x"], dtype=torch.float64).reshape(T, C).t().unsqueeze(0).requires_grad_(True)  # [1,C,T]
w = torch.tensor(ins["w"], dtype=torch.float64).reshape(C, 1, K).requires_grad_(True)
y = torch.nn.functional.conv1d(torch.nn.functional.pad(x, (K - 1, 0)), w, groups=C)  # causal depthwise
if int(p["silu"]): y = torch.nn.functional.silu(y)
dy = torch.tensor(ins["dy"], dtype=torch.float64).reshape(T, C).t().unsqueeze(0)
(y * dy).sum().backward()
protocol.save(y=y.detach()[0].t(), dx=x.grad[0].t(), dw=w.grad.reshape(C, K))
`, map[string]any{"T": c.T, "C": c.C, "K": c.K, "silu": int(silu[0] - '0')}, map[string]torchtest.Tensor{
				"x": {Shape: x.Shape, Data: x.Data}, "w": {Shape: []int{c.C * c.K}, Data: op.Weight.W.Data}, "dy": {Shape: dy.Shape, Data: dy.Data},
			})
			mustClose(t, "y", y.Data, ref["y"].Data, 1e-5)
			mustClose(t, "dx", g[0].Data, ref["dx"].Data, 1e-5)
			mustClose(t, "dw", op.Weight.G.Data, ref["dw"].Data, 1e-5)
		})
	}
}

func TestTorchHadamard(t *testing.T) {
	rng := rand.New(rand.NewSource(35))
	for _, c := range []struct {
		name  string
		width int
		op    *ops.Hadamard
		perm  [3]int
	}{
		{"before", 64, &ops.Hadamard{Block: 16, Mode: ops.HadamardSignsBefore}, [3]int{}},
		{"after", 64, &ops.Hadamard{Block: 32, Mode: ops.HadamardSignsAfter}, [3]int{}},
		{"grouped_v", 96, &ops.Hadamard{Block: 32, Mode: ops.HadamardSignsBefore, Perm: 4 | 4<<12 | 6<<22}, [3]int{4, 4, 6}},
	} {
		t.Run(c.name, func(t *testing.T) {
			c.op.Signs = hadamardSigns(rng, c.width)
			x, dy := gradcheck.Randn(rng, 1, 3, c.width), gradcheck.Randn(rng, 1, 3, c.width)
			y, g := run(c.op, []*tensor.T{x}, dy)
			ref := torchtest.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
R, W, B, mode = int(p["R"]), int(p["W"]), int(p["B"]), int(p["mode"])
hd, nk, rep = int(p["hd"]), int(p["nk"]), int(p["rep"])
def sylvester(n):
    H = torch.ones(1, 1, dtype=torch.float64)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H
H = sylvester(B) / B ** 0.5
s = torch.tensor(ins["s"], dtype=torch.float64)
x = torch.tensor(ins["x"], dtype=torch.float64).reshape(R, W).requires_grad_(True)
idx = torch.arange(W)
if hd > 0:
    r2 = idx // hd
    idx = idx % hd + hd * (r2 // rep + nk * (r2 % rep))
v = x[:, idx]
if mode & 1: v = v * s
v = (v.reshape(R, W // B, B) @ H).reshape(R, W)
if mode & 2: v = v * s
dy = torch.tensor(ins["dy"], dtype=torch.float64).reshape(R, W)
(v * dy).sum().backward()
protocol.save(y=v.detach(), dx=x.grad)
`, map[string]any{"R": 3, "W": c.width, "B": c.op.Block, "mode": int(c.op.Mode), "hd": c.perm[0], "nk": c.perm[1], "rep": c.perm[2]},
				map[string]torchtest.Tensor{
					"x": {Shape: x.Shape, Data: x.Data}, "s": {Shape: []int{c.width}, Data: c.op.Signs}, "dy": {Shape: dy.Shape, Data: dy.Data},
				})
			mustClose(t, "y", y.Data, ref["y"].Data, 1e-5)
			mustClose(t, "dx", g[0].Data, ref["dx"].Data, 1e-5)
		})
	}
}
