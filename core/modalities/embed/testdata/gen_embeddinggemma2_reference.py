"""Generates embeddinggemma2_reference.json: the PyTorch (transformers>=5.18) reference
for modalities/embed's EmbeddingGemma 2 tests.

Run (venv with torch, torchvision, transformers==5.19.0, soundfile, pillow):
  python gen_embeddinggemma2_reference.py <checkpoint_dir> <image.jpg> <audio.wav> <out.json>
Everything runs in float32 on CPU. Each case records the token ids, the pooled+L2 embedding
(sentence-transformers' Transformer -> mean Pooling -> Normalize), and intermediate
activations the Go port is checked against layer by layer.
"""
import json, sys
import numpy as np, soundfile as sf, torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

ckpt, img_path, wav_path, out_path = sys.argv[1:5]
proc = AutoProcessor.from_pretrained(ckpt)
model = AutoModel.from_pretrained(ckpt, dtype=torch.float32).eval()
lm = model.language_model

def head(t, n=16):
    return [float(x) for x in t.flatten()[:n]]

def pool(last_hidden, mask):
    m = mask.unsqueeze(-1).to(last_hidden.dtype)
    p = (last_hidden * m).sum(1) / m.sum(1)
    return p, torch.nn.functional.normalize(p, dim=-1)

@torch.no_grad()
def run(name, **kw):
    out = model(**kw, output_hidden_states=True)
    last = out.last_hidden_state
    pooled, emb = pool(last, kw["attention_mask"])
    ids = kw["input_ids"][0]
    rec = {
        "name": name,
        "input_ids": [int(i) for i in ids],
        "embedding": [float(x) for x in emb[0]],
        "pooled_unnormalized": [float(x) for x in pooled[0]],
        "last_hidden_row1_head": head(last[0, 1]),
        "layer_row1_head": [head(h[0, 1], 8) for h in (out.hidden_states or [])],
    }
    if out.image_hidden_states is not None:
        f = out.image_hidden_states
        rec["image_soft_tokens"] = int(f.shape[0])
        rec["image_soft_head"] = [head(f[i], 16) for i in (0, 1, f.shape[0] // 2, f.shape[0] - 1)]
        rec["image_soft_sum"] = float(f.sum())
    if out.audio_hidden_states is not None:
        f = out.audio_hidden_states
        f = f.reshape(-1, f.shape[-1])
        rec["audio_soft_tokens"] = int(f.shape[0])
        rec["audio_soft_head"] = [head(f[i], 16) for i in (0, 1, f.shape[0] // 2, f.shape[0] - 1)]
        rec["audio_soft_sum"] = float(f.sum())
    return rec

def text_case(name, text):
    t = proc.tokenizer(text, return_tensors="pt")
    return run(name, input_ids=t["input_ids"], attention_mask=t["attention_mask"])

cases = [
    text_case("text_query", "task: search result | query: What is the capital of France?"),
    text_case("text_document", "title: none | text: Paris is the capital and most populous city of France."),
    text_case("code_query", "task: code retrieval | query: reverse a singly linked list"),
    text_case("code_document", "title: list.go | text: func reverse(h *Node) *Node {\n\tvar prev *Node\n\tfor h != nil {\n\t\th.next, prev, h = prev, h, h.next\n\t}\n\treturn prev\n}"),
]

img = Image.open(img_path).convert("RGB")
t = proc(text="<|image|>", images=[[img]], return_tensors="pt")
pv, pp = t["pixel_values"], t["image_position_ids"]
valid = (pp != -1).all(-1)[0]
ic = run("image", input_ids=t["input_ids"], attention_mask=t["attention_mask"], pixel_values=pv, image_position_ids=pp)
ic["image_size"] = [img.size[0], img.size[1]]
ic["num_valid_patches"] = int(valid.sum())
ic["pixel_head_rows"] = [head(pv[0, i], 24) for i in (0, 1, int(valid.sum()) - 1)]
ic["position_rows"] = [[int(v) for v in pp[0, i]] for i in (0, 1, 2, int(valid.sum()) - 1)]
cases.append(ic)

wav, sr = sf.read(wav_path)
assert sr == 16000
wav = wav[: 16000 * 5].astype(np.float32)
t = proc(text="<|audio|>", audio=[wav], return_tensors="pt")
feats = t["input_features"]
ac = run("audio", input_ids=t["input_ids"], attention_mask=t["attention_mask"], input_features=feats, input_features_mask=t["input_features_mask"])
ac["num_samples"] = int(wav.shape[0])
ac["mel_frames"] = int(t["input_features_mask"].sum())
ac["feature_head_rows"] = [head(feats[0, i], 16) for i in (0, 1, 100, int(t["input_features_mask"].sum()) - 1)]
cases.append(ac)

# interleaved text + image
t = proc(text="A photo of a mountain: <|image|>", images=[[img]], return_tensors="pt")
mc = run("mixed_text_image", input_ids=t["input_ids"], attention_mask=t["attention_mask"], pixel_values=t["pixel_values"], image_position_ids=t["image_position_ids"])
cases.append(mc)

json.dump({"cases": cases}, open(out_path, "w"))
print("wrote", out_path, [(c["name"], len(c["input_ids"])) for c in cases])
