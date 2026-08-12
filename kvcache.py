"""KV-cache decoding demo: same tokens, two ways.

    python kvcache.py --tokens 200

The naive loop re-runs the whole model over the entire context each step - every
attention layer recomputes q.k for every pair of positions, most of which were
already computed the step before. A KV cache instead stores each layer's K and V
and, on each new step, computes only the NEW token's q/k/v and attends against
the stored past. The math is identical; the work is O(T) instead of O(T^2) per
step. This script runs both, checks the tokens agree, and prints the speedup.

Also printed: the naive attention shape vs the cached decode shape, so the O(T^2)
-> O(T) change is visible on paper, not just in the stopwatch.
"""
import argparse
import time

import torch
import torch.nn.functional as F

from data import load_data
from model import GPT, apply_rope, rope_tables, build_gpt
from config import GPTConfig, TrainConfig


@torch.no_grad()
def naive_decode(model, idx, max_new_tokens):
    """Recompute the full forward over the whole (truncated) context each step."""
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.cfg.block_size:]
        logits, _ = model(idx_cond)
        nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)   # greedy, deterministic
        idx = torch.cat([idx, nxt], dim=1)
    return idx


@torch.no_grad()
def cached_decode(model, idx, max_new_tokens):
    """Prefill once, cache K/V per layer, then only compute the new token."""
    blocks = model.blocks
    cache = [[None, None] for _ in blocks]      # per block: [k, v], shape (B, nh, T, hs)

    # --- prefill: run the prompt through, caching each layer's K and V ---
    x = model.token_emb(idx)
    for i, blk in enumerate(blocks):
        xa = blk.ln1(x)
        B, T, C = xa.shape
        attn = blk.attn
        nh, hs = attn.n_head, attn.head_size
        q, k, v = attn.c_attn(xa).split(attn.n_embd, dim=2)
        q = q.view(B, T, nh, hs).transpose(1, 2)
        k = k.view(B, T, nh, hs).transpose(1, 2)
        v = v.view(B, T, nh, hs).transpose(1, 2)
        if T > attn.rope_cos.shape[0]:
            cos, sin = rope_tables(hs, T, attn.rope_theta)
            cos, sin = cos.to(x.device), sin.to(x.device)
        else:
            cos, sin = attn.rope_cos[:T], attn.rope_sin[:T]
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        att = q @ k.transpose(-2, -1) * hs ** -0.5
        if T > attn.tril.shape[0]:
            tril = torch.tril(torch.ones(T, T, device=x.device))
        else:
            tril = attn.tril[:T, :T]
        att = F.softmax(att.masked_fill(tril == 0, float("-inf")), dim=-1)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + attn.proj(y)                     # dropout is identity in eval()
        cache[i] = [k, v]                        # keep the rotated K and V
        x = x + blk.ffwd(blk.ln2(x))

    # --- the prefill already gave us the last position's representation, which
    #     predicts the FIRST new token. Then each decode step: pick the token,
    #     advance its single-token representation through the blocks against the
    #     cached past, and read the next prediction. ---
    logits = model.lm_head(model.ln_f(x))
    for _ in range(max_new_tokens):
        nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        idx = torch.cat([idx, nxt], dim=1)
        xt = model.token_emb(nxt)                # (B, 1, C)
        for i, blk in enumerate(blocks):
            xa = blk.ln1(xt)
            B, T, C = xa.shape
            attn = blk.attn
            nh, hs = attn.n_head, attn.head_size
            q, k, v = attn.c_attn(xa).split(attn.n_embd, dim=2)
            q = q.view(B, T, nh, hs).transpose(1, 2)
            k = k.view(B, T, nh, hs).transpose(1, 2)
            v = v.view(B, T, nh, hs).transpose(1, 2)
            pos = cache[i][0].shape[2]           # this token's absolute position
            cos, sin = rope_tables(hs, pos + 1, attn.rope_theta)
            q = apply_rope(q, cos[pos:pos + 1].to(x.device),
                              sin[pos:pos + 1].to(x.device))
            k = apply_rope(k, cos[pos:pos + 1].to(x.device),
                              sin[pos:pos + 1].to(x.device))
            k_c = torch.cat([cache[i][0], k], dim=2)   # append new K
            v_c = torch.cat([cache[i][1], v], dim=2)   # append new V
            cache[i] = [k_c, v_c]
            att = F.softmax(q @ k_c.transpose(-2, -1) * hs ** -0.5, dim=-1)
            y = att @ v_c
            y = y.transpose(1, 2).contiguous().view(B, T, C)
            xt = xt + attn.proj(y)
            xt = xt + blk.ffwd(blk.ln2(xt))
        logits = model.lm_head(model.ln_f(xt))
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=200, help="tokens to generate")
    ap.add_argument("--ckpt", default="ckpt_rope.pt", help="checkpoint to load")
    args = ap.parse_args()

    tcfg = TrainConfig()
    cfg, model = build_gpt(args.ckpt, tcfg.device)
    tok, _, _ = load_data("input.txt")

    # A real prompt so the generated tokens aren't all-newline degeneracy.
    with open("input.txt", "r", encoding="utf-8") as f:
        prompt = f.read()[50000:50080]
    idx = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=tcfg.device)
    print(f"prompt: {prompt!r}  ({idx.shape[1]} tokens)\n")

    B, nh, hs = 1, cfg.n_head, cfg.n_embd // cfg.n_head
    print("attention shapes per step:")
    print(f"  naive : q,k,v = (B,{nh},T,{hs})  ->  scores (B,{nh},T,T) = "
          f"(1,{nh},{cfg.block_size},{cfg.block_size})  recomputed EVERY step")
    print(f"  cached: q = (B,{nh},1,{hs})  ->  scores (B,{nh},1,T) = "
          f"(1,{nh},1,T)  against a K/V that only grows\n")

    t0 = time.perf_counter()
    out_naive = naive_decode(model, idx.clone(), args.tokens)
    t_naive = time.perf_counter() - t0

    t0 = time.perf_counter()
    out_cached = cached_decode(model, idx.clone(), args.tokens)
    t_cached = time.perf_counter() - t0

    # Greedy decode is deterministic, and both truncate/branch identically up to
    # block_size, so the first block_size tokens must match exactly.
    n = cfg.block_size
    match = torch.equal(out_naive[0, :n], out_cached[0, :n])
    print(f"generated {args.tokens} tokens (greedy)")
    print(f"naive  : {args.tokens / t_naive:7.1f} tok/s   ({t_naive:.3f}s)")
    print(f"cached : {args.tokens / t_cached:7.1f} tok/s   ({t_cached:.3f}s)")
    print(f"speedup: {t_naive / t_cached:5.2f}x")
    print(f"tokens identical through block_size={n}: {match}")
    print("\ncontinuation (cached):")
    print(tok.decode(out_cached[0].tolist()))


if __name__ == "__main__":
    main()
