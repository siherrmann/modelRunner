"""Generates blockdiffusion_reference.json: the PyTorch reference for modalities/llm's block-diffusion
decoding (BD3LM), checked against dllm-hub/Qwen3-0.6B-diffusion-bd3lm-v0.1.

Run (venv with torch and transformers==4.57.1, the version the checkpoint's modeling_qwen3.py targets):
  python gen_blockdiffusion_reference.py <checkpoint_dir> <out.json>
Everything runs in float32 on CPU. The checkpoint ships a modeling_qwen3.py whose only change to Qwen3 is that the
model takes the 4D attention mask it is given instead of building a causal one; stock Qwen3ForCausalLM does the same
when handed its per-layer-type mask mapping, so this script loads the weights into it and never runs the checkpoint's
code. The sampler is the model card's own generate() (low_confidence remasking, temperature 0), so the reference is
the checkpoint author's decoding, not a re-derivation of it; only its stop rule follows dLLM's library sampler (see
generate). Recorded:
  - the chat-templated prompt ids;
  - the logits of the first denoising pass (the first block all masked): per row, the top-5 ids and logits;
  - generated ids for several (steps, max_new_tokens) settings.
"""
import copy, json, math, sys

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

ckpt, out_path = sys.argv[1:3]
tok = AutoTokenizer.from_pretrained(ckpt)
model = Qwen3ForCausalLM.from_pretrained(ckpt, config=Qwen3Config.from_pretrained(ckpt), dtype=torch.float32).eval()
MASK, PAD, EOS, BLOCK = tok.mask_token_id, tok.pad_token_id, tok.eos_token_id, 32


def num_transfer_tokens(mask_index, steps):
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base, rem = mask_num // steps, mask_num % steps
    out = torch.zeros(mask_num.size(0), steps, dtype=torch.long) + base
    for i in range(mask_num.size(0)):
        out[i, : rem[i]] += 1
    return out


def staircase(x, block_size):
    B, T = x.shape
    valid = x != PAD
    pos_raw = torch.cumsum(valid.long(), dim=-1)
    position_ids = torch.where(valid, pos_raw - 1, torch.zeros_like(pos_raw)).long()
    block_ids = (torch.arange(T) // block_size).view(1, T).expand(B, T)
    block_ids = torch.where(valid, block_ids, torch.full_like(block_ids, -1))
    q, k = block_ids.view(B, 1, T, 1), block_ids.view(B, 1, 1, T)
    # A dict is taken as the prepared per-layer-type mask (every layer of this model is full attention).
    return {"full_attention": (k <= q) & (q >= 0) & (k >= 0)}, position_ids


def step_block(logits, x_block, mask_block, k):
    x0 = logits.argmax(dim=-1)
    conf = F.softmax(logits, dim=-1).gather(-1, x0.unsqueeze(-1)).squeeze(-1)
    x0 = torch.where(mask_block, x0, x_block)
    conf = torch.where(mask_block, conf, torch.full_like(conf, -float("inf")))
    out = x_block.clone()
    k = min(int(k), int((conf[0] > -float("inf")).sum()))
    if k > 0:
        _, idx = torch.topk(conf[0], k)
        out[0, idx] = x0[0, idx]
    return out


@torch.no_grad()
def generate(prompt, steps, max_new_tokens, first_logits=None):
    x = torch.tensor([prompt], dtype=torch.long)
    num_blocks = math.ceil(max_new_tokens / BLOCK)
    steps_per_block = math.ceil(steps / num_blocks)
    generated, finished = 0, False
    while generated < max_new_tokens and not finished:
        t_prefix = x.size(1)
        offset = t_prefix % BLOCK
        cur_len = min(BLOCK if offset == 0 else BLOCK - offset, max_new_tokens - generated)
        attn, pos = staircase(x, BLOCK)
        past = model(x, attention_mask=attn, position_ids=pos, use_cache=True).past_key_values
        x = torch.cat([x, torch.full((1, cur_len), MASK, dtype=torch.long)], dim=1)
        transfer = num_transfer_tokens(x[:, -cur_len:] == MASK, steps_per_block)
        full_attn, full_pos = staircase(x, BLOCK)
        attn_blk = {"full_attention": full_attn["full_attention"][:, :, t_prefix:]}
        pos_blk = full_pos[:, t_prefix:]
        for t in range(transfer.size(1)):
            x_blk = x[:, t_prefix:]
            logits = model(x_blk, attention_mask=attn_blk, position_ids=pos_blk,
                           past_key_values=copy.deepcopy(past), use_cache=False).logits
            if first_logits is not None and not first_logits:
                top = logits[0].topk(5, dim=-1)
                first_logits.extend({"ids": [int(i) for i in ids], "logits": [float(v) for v in vals]}
                                    for ids, vals in zip(top.indices, top.values))
            x_new = step_block(logits, x_blk, x_blk == MASK, transfer[0, t])
            x[:, t_prefix:] = x_new
        # Like modelrunner, an EOS ends the run after its block is denoised to the end (dLLM's library sampler; the
        # model card's stops at the first EOS fixed). No recorded case reaches an EOS, so they are the same here.
        finished = bool((x[:, t_prefix:] == EOS).any())
        generated += cur_len
    return [int(i) for i in x[0, len(prompt):]]


messages = [
    {"role": "system", "content": "You are a helpful AI assistant."},
    {"role": "user", "content": "Lily can run 12 kilometers per hour for 4 hours. After that, she runs 6 kilometers per hour. How many kilometers can she run in 10 hours?"},
]
prompt = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, enable_thinking=False)
first = []
cases = []
for steps, max_new in [(96, 96), (24, 96)]:
    ids = generate(prompt, steps, max_new, first if steps == 96 else None)
    cases.append({"steps": steps, "max_new_tokens": max_new, "ids": ids,
                  "text": tok.decode([i for i in ids if i != MASK], skip_special_tokens=False)})
    print(steps, max_new, repr(cases[-1]["text"]))
json.dump({"checkpoint": "dllm-hub/Qwen3-0.6B-diffusion-bd3lm-v0.1", "block_size": BLOCK, "mask_id": MASK,
           "eos_id": EOS, "prompt_ids": [int(i) for i in prompt], "first_pass_top5": first, "cases": cases},
          open(out_path, "w"), indent=1)
