"""Generates the PyTorch reference for modalities/llm's Qwen4-35B-A3B (model_type qwen4_moe) text decoder.

Run (torch >= 2.6 for float8_e4m3fn, safetensors, numpy; no transformers needed):
  python -I gen_qwen4_reference.py <checkpoint_dir> <ids.json> <out.npz> [--layers N] [--hidden] [--last N]

<ids.json> is a JSON list of token ids. The whole sequence goes through the model in one cache-free forward pass,
layer after layer, in float32 on CPU: one layer's weights are resident at a time, so the 35B model fits in a few GB.
Recorded in <out.npz>:
  - ids:       the input ids;
  - logits:    float32 [T, vocab], the logits of every position (of the last N with --last N);
  - final:     float32 [T, hidden], the row the LM head reads at every position;
  - hidden_L:  float32 [T, hc_count*hidden] after decoder layer L (only with --hidden).

Why not transformers: Qwen4 needs transformers >= 5.26 (qwen4_moe); its modeling file also routes the cache, the
compression mask and the attention through library internals that are not needed for one cache-free forward pass.
Every function below is the modeling file's own computation (Qwen4MoeText* in modeling_qwen4_moe.py, transformers
main, 2026-12) with the cache and padding plumbing removed and nothing else changed; the comments name the class each
one follows. QSA (the sparse full attention) is computed exactly, indexer included, so long sequences are covered.
"""
import argparse, json, math, os

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

torch.set_grad_enabled(False)

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("ids")
ap.add_argument("out")
ap.add_argument("--layers", type=int, default=0, help="run only the first N decoder layers (0 = all)")
ap.add_argument("--hidden", action="store_true", help="record the hidden state after every layer")
ap.add_argument("--last", type=int, default=0, help="record the logits of only the last N positions (0 = all)")
args = ap.parse_args()

cfg_all = json.load(open(os.path.join(args.ckpt, "config.json")))
cfg = cfg_all["text_config"]
H = cfg["hidden_size"]
HC = cfg["hc_count"]
EPS = cfg["rms_norm_eps"]
EOS = cfg["eos_token_id"][0] if isinstance(cfg["eos_token_id"], list) else cfg["eos_token_id"]

index = json.load(open(os.path.join(args.ckpt, "model.safetensors.index.json")))["weight_map"]
_handles = {}


def _file(name):
    fn = index[name]
    if fn not in _handles:
        _handles[fn] = safe_open(os.path.join(args.ckpt, fn), framework="pt")
    return _handles[fn]


def has(name):
    return name in index


def raw(name):
    return _file(name).get_tensor(name)


def W(name):
    """The float32 tensor `name`; block-FP8 weights are dequantized with their 128x128 weight_scale_inv."""
    t = raw(name)
    if t.dtype == torch.float8_e4m3fn:
        s = raw(name + "_scale_inv").float()
        bo, bi = 128, 128
        full = s.repeat_interleave(bo, 0)[: t.shape[0]].repeat_interleave(bi, 1)[:, : t.shape[1]]
        return t.float() * full
    return t.float()


# ---------------------------------------------------------------- norms (Qwen4MoeTextRMSNorm / RMSNormGated)


def rmsnorm(x, w, group=None):
    shape = x.shape
    if group is not None:
        x = x.reshape(*shape[:-1], -1, group)
    out = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    if group is not None:
        out = out.reshape(shape)
    return out * (1.0 + w)


def rmsnorm_gated(x, w, gate, act):
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    x = w * x
    return x * (torch.sigmoid(gate) if act == "sigmoid" else F.silu(gate))


# ---------------------------------------------------------------- RoPE (Qwen4MoeTextRotaryEmbedding)


def rope_cos_sin(T):
    rp = cfg["rope_parameters"]
    dim = int(cfg["head_dim"] * rp["partial_rotary_factor"])
    inv_freq = 1.0 / (rp["rope_theta"] ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    # Text positions are equal on the T/H/W grids, so the interleaved M-RoPE recomposition is the identity.
    freqs = torch.arange(T, dtype=torch.float)[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x, cos, sin):
    """x [..., T, heads, d] with cos/sin [T, rd]: rotate the first rd dims (apply_rotary_pos_emb)."""
    rd = cos.shape[-1]
    c, s = cos[:, None, :], sin[:, None, :]
    xr, xp = x[..., :rd], x[..., rd:]
    return torch.cat([xr * c + rotate_half(xr) * s, xp], dim=-1)


# ---------------------------------------------------------------- gated residual (Qwen4MoeTextGatedResidual)


def gated_residual(p, x, combine=True):
    xn = rmsnorm(x, W(p + ".hc_norm.weight"), group=H)
    mix = F.silu(xn @ W(p + ".input_mix_weight_down.weight").T / HC)
    mix = torch.sigmoid(mix @ W(p + ".input_mix_weight_up.weight").T)
    mixed = (mix.unflatten(-1, (HC, H)) * xn.unflatten(-1, (HC, H))).mean(dim=-2)
    if not combine:
        return mixed
    inj = 2 * torch.sigmoid(xn @ W(p + ".block_inject_weight.weight").T / HC)
    return mixed, x, inj


# ---------------------------------------------------------------- PLE (Qwen4MoeTextNGramEmbedding / PLELayer)

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(v):
    v = (v + _SPLITMIX_GAMMA) & _MASK64
    v = ((v ^ (v >> 30)) * _SPLITMIX_M1) & _MASK64
    v = ((v ^ (v >> 27)) * _SPLITMIX_M2) & _MASK64
    return (v ^ (v >> 31)) & _MASK64


def _layer_multipliers(ple_index, seed):
    multiplier_max = ((1 << 63) - 1) // max(cfg["vocab_size"], 1)
    half = max(1, multiplier_max // 2)
    base = seed + _PRIME_1 * ple_index
    return [2 * (_splitmix64((base + _SPLITMIX_GAMMA * (i + 1)) & _MASK64) % half) + 1 for i in range(cfg["ngram_size"])]


class NgramTable:
    """Row gather over the checkpoint's sharded n-gram embedding without materialising the 20B-weight table."""

    def __init__(self, p):
        self.p = p + ".ngram_embedding"
        self.shards = []
        n = 0
        while has(f"{self.p}.shard_{n}.weight"):
            sl = _file(f"{self.p}.shard_{n}.weight").get_slice(f"{self.p}.shard_{n}.weight")
            self.shards.append(sl)
            n += 1
        self.rows = [s.get_shape()[0] for s in self.shards]
        self.starts = np.cumsum([0] + self.rows[:-1]).tolist()
        self.scale = raw(self.p + ".weight_scale").float() if has(self.p + ".weight_scale") else None

    def gather(self, ids):
        out = []
        for r in ids.reshape(-1).tolist():
            k = int(np.searchsorted(self.starts, r, side="right") - 1)
            row = self.shards[k][r - self.starts[k] : r - self.starts[k] + 1].float()
            out.append(row[0])
        e = torch.stack(out).reshape(*ids.shape, -1)
        if self.scale is not None:
            e = e * (self.scale.reshape(-1)[0] if self.scale.numel() == 1 else self.scale)
        return e


def ngram_embedding(p, ids):
    ngram_size, hpn = cfg["ngram_size"], cfg["heads_per_ngram"]
    ctx = ngram_size - 1
    mult = raw(p + ".layer_multipliers").long()
    assert mult.tolist() == _layer_multipliers(0, cfg.get("seed", 1234)), "layer multipliers differ from the hash"
    sizes = raw(p + ".ngram_heads_vocab_sizes").long()
    offs = raw(p + ".ngram_heads_offsets").long()
    T = ids.shape[0]
    hist = torch.cat([torch.full((ctx,), EOS, dtype=torch.long), ids.long()])
    L = hist.shape[0]
    pos = torch.arange(L)
    eos_pos = torch.where(hist == EOS, pos, -1)
    prev_incl = torch.cummax(eos_pos, dim=0).values
    prev = torch.cat([torch.tensor([-1]), prev_incl[:-1]])
    seg_start = prev + 1
    pis = pos - seg_start

    def shift(s):
        if s == 0:
            return hist
        src = pos - s
        sh = hist[src.clamp_min(0)]
        valid = (pis >= s) & (src >= 0)
        return torch.where(valid, sh, torch.full_like(hist, EOS))

    shifted = [shift(s) for s in range(ngram_size)]
    blocks = []
    for n in range(2, ngram_size + 1):
        a, b = (n - 2) * hpn, (n - 1) * hpn
        mixed = shifted[0] * mult[0]
        for q in range(1, n):
            mixed = torch.bitwise_xor(mixed, shifted[q] * mult[q])
        blocks.append(torch.remainder(mixed[:, None], sizes[a:b][None, :]) + offs[a:b][None, :])
    rows = torch.cat(blocks, dim=-1)[-T:]
    return NgramTable(p).gather(rows).flatten(-2), rows


def ple_layer(p, x, ids):
    emb, _ = ngram_embedding(p + ".ple_embedding", ids)
    kn = rmsnorm(emb @ W(p + ".key_proj.weight").T, W(p + ".norm_key.weight"), group=H).unflatten(-1, (HC, H))
    v = emb @ W(p + ".value_proj.weight").T
    qn = rmsnorm(x, W(p + ".norm_query.weight"), group=H).unflatten(-1, (HC, H))
    g = (kn * qn).sum(-1, keepdim=True) / math.sqrt(H)
    g = g.abs().clamp_min(1e-6).sqrt() * g.sign()
    gv = torch.sigmoid(g) * v.unsqueeze(-2)
    gvn = rmsnorm(gv.flatten(-2), W(p + ".norm_conv.weight"), group=H)
    gv = gv.flatten(-2)
    k = cfg["ple_conv_kernel_size"]
    dil = cfg["ngram_size"]
    w = W(p + ".conv1d.weight")  # [C, 1, k]
    conv = F.conv1d(gvn.T[None], w, padding=(k - 1) * dil, groups=w.shape[0], dilation=dil)[0, :, : x.shape[0]]
    return gv + F.silu(conv).T


# ---------------------------------------------------------------- Gated DeltaNet (Qwen4MoeTextGatedDeltaNet)


def l2norm(x, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def gated_delta_rule(q, k, v, g, beta):
    """torch_recurrent_gated_delta_rule (the token-by-token form; equal to the chunked one up to rounding)."""
    nk, nv = k.shape[1], v.shape[1]
    if nk != nv:
        q = q.repeat_interleave(nv // nk, dim=1)
        k = k.repeat_interleave(nv // nk, dim=1)
    q, k = l2norm(q), l2norm(k)
    q = q / math.sqrt(q.shape[-1])
    T = q.shape[0]
    S = torch.zeros(nv, k.shape[-1], v.shape[-1])
    out = torch.zeros_like(v)
    for t in range(T):
        S = S * g[t].exp()[:, None, None]
        kv = (S * k[t][:, :, None]).sum(-2)
        delta = (v[t] - kv) * beta[t][:, None]
        S = S + k[t][:, :, None] * delta[:, None, :]
        out[t] = (S * q[t][:, :, None]).sum(-2)
    return out


def deltanet(p, x):
    T = x.shape[0]
    nk, nv = cfg["linear_num_key_heads"], cfg["linear_num_value_heads"]
    dk, dv = cfg["linear_key_head_dim"], cfg["linear_value_head_dim"]
    qkv = x @ W(p + ".in_proj_qkv.weight").T
    z = (x @ W(p + ".in_proj_z.weight").T).reshape(T, nv, dv)
    b = x @ W(p + ".in_proj_b.weight").T
    a = x @ W(p + ".in_proj_a.weight").T
    w = W(p + ".conv1d.weight")
    kc = w.shape[-1]
    qkv = F.silu(F.conv1d(qkv.T[None], w, padding=kc - 1, groups=w.shape[0])[0, :, :T]).T
    q, k, v = torch.split(qkv, [nk * dk, nk * dk, nv * dv], dim=-1)
    q, k, v = q.reshape(T, nk, dk), k.reshape(T, nk, dk), v.reshape(T, nv, dv)
    beta = torch.sigmoid(b)
    g = -W(p + ".A_log").exp() * F.softplus(a + W(p + ".dt_bias"))
    o = gated_delta_rule(q, k, v, g, beta)
    o = rmsnorm_gated(o, W(p + ".norm.weight"), z, cfg.get("output_gate_type") or cfg["hidden_act"])
    return o.reshape(T, -1) @ W(p + ".out_proj.weight").T


# ---------------------------------------------------------------- QSA (Qwen4MoeTextAttention / QSAIndexer)


def qsa_selection(p, x, cos, sin):
    """For every query position, the token indices it attends to (select_compression_indices, batch 1, no padding)."""
    T = x.shape[0]
    nh, nkv, d = cfg["indexer_n_heads"], cfg["indexer_kv_heads"], cfg["indexer_head_dim"]
    G = cfg["indexer_compress_ratio"]
    budget = cfg["indexer_budget"]
    qk = x @ W(p + ".index_qk_proj.weight").T
    q, k = torch.split(qk, [nh * d, nkv * d], dim=-1)
    q = apply_rope(rmsnorm(q.reshape(T, nh, d), W(p + ".q_layernorm.weight")), cos, sin)
    k = k.reshape(T, d)
    ng = T // G
    sel = []
    if ng > 0:
        kg = k[: ng * G].reshape(ng, G, d).mean(1)
        kg = rmsnorm(kg, W(p + ".k_layernorm.weight"))
        starts = torch.arange(ng) * G
        kg = apply_rope(kg[:, None, :], cos[starts], sin[starts])[:, 0]
        scores = (torch.einsum("thd,gd->thg", q, kg).relu().sum(1)) / math.sqrt(d)
    for t in range(T):
        complete = (t + 1) // G
        idx = []
        if complete > 0:
            sc = scores[t, :complete]
            kk = min(budget // G, complete)
            top = torch.topk(sc, kk).indices
            for gi in top.tolist():
                idx.extend(range(gi * G, gi * G + G))
        idx.extend(range(complete * G, t + 1))
        sel.append(sorted(idx))
    return sel


def qsa(p, x, cos, sin):
    T = x.shape[0]
    nh, nkv, d = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    qg = (x @ W(p + ".q_proj.weight").T).reshape(T, nh, 2 * d)
    q, gate = qg[..., :d], qg[..., d:].reshape(T, -1)
    q = apply_rope(rmsnorm(q, W(p + ".q_norm.weight")), cos, sin)
    k = apply_rope(rmsnorm((x @ W(p + ".k_proj.weight").T).reshape(T, nkv, d), W(p + ".k_norm.weight")), cos, sin)
    v = (x @ W(p + ".v_proj.weight").T).reshape(T, nkv, d)
    rep = nh // nkv
    k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
    sel = qsa_selection(p + ".indexer", x, cos, sin)
    out = torch.zeros(T, nh, d)
    for t in range(T):
        ix = torch.tensor(sel[t])
        s = torch.einsum("hd,jhd->hj", q[t], k[ix]) / math.sqrt(d)
        out[t] = torch.einsum("hj,jhd->hd", torch.softmax(s, -1), v[ix])
    out = out.reshape(T, -1) * torch.sigmoid(gate)
    return out @ W(p + ".o_proj.weight").T


# ---------------------------------------------------------------- MoE (Qwen4MoeTextSparseMoeBlock)


def moe(p, x):
    E, K = cfg["num_experts"], cfg["num_experts_per_tok"]
    logits = x @ W(p + ".gate.weight").T
    probs = torch.softmax(logits, -1)
    top, idx = torch.topk(probs, K, -1)
    if cfg.get("norm_topk_prob", True):
        top = top / top.sum(-1, keepdim=True)
    out = torch.zeros_like(x)
    for e in torch.unique(idx).tolist():
        rows, slot = torch.where(idx == e)
        xe = x[rows]
        pe = f"{p}.experts.{e}"
        h = F.silu(xe @ W(pe + ".gate_proj.weight").T) * (xe @ W(pe + ".up_proj.weight").T)
        out.index_add_(0, rows, (h @ W(pe + ".down_proj.weight").T) * top[rows, slot][:, None])
    sp = p + ".shared_expert"
    sh = (F.silu(x @ W(sp + ".gate_proj.weight").T) * (x @ W(sp + ".up_proj.weight").T)) @ W(sp + ".down_proj.weight").T
    return out + torch.sigmoid(x @ W(p + ".shared_expert_gate.weight").T) * sh


# ---------------------------------------------------------------- the model (Qwen4MoeTextModel)

ids = torch.tensor(json.load(open(args.ids)), dtype=torch.long)
T = ids.shape[0]
nl = args.layers or cfg["num_hidden_layers"]
P = "model.language_model"
out = {"ids": ids.numpy()}

h = W(P + ".embed_tokens.weight")[ids].repeat(1, HC)
cos, sin = rope_cos_sin(T)
for l in range(nl):
    lp = f"{P}.layers.{l}"
    if has(lp + ".ple.key_proj.weight"):
        h = h + ple_layer(lp + ".ple", h, ids)
    x, hyper, inj = gated_residual(lp + ".attn_hyper_connection", h)
    if cfg["layer_types"][l] == "linear_attention":
        y = deltanet(lp + ".linear_attn", x)
    else:
        y = qsa(lp + ".self_attn", x, cos, sin)
    h = hyper + (y.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
    x, hyper, inj = gated_residual(lp + ".mlp_hyper_connection", h)
    y = moe(lp + ".mlp", x)
    h = hyper + (y.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
    if args.hidden:
        out[f"hidden_{l}"] = h.numpy().astype(np.float32)
    print(f"layer {l} done", flush=True)

final = gated_residual(P + ".hyper_connection_mixer", h, combine=False)
out["final"] = final.numpy()
out["logits"] = (final[-args.last :] @ W("lm_head.weight").T).numpy()
np.savez(args.out, **out)
print("saved", args.out, "argmax", out["logits"].argmax(-1).tolist())
