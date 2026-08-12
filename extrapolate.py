"""Length-extrapolation test: feed a sequence LONGER than block_size and watch
what each position-encoding scheme does.

    python extrapolate.py --n 300

RoPE rotates q/k with tables computed on the fly for any length, so a block-128
model can keep attending past position 128 - the claim in RoPE.md that "context
length stops being a hard cap". A learned positional embedding has a pos_emb
table of exactly block_size rows, so the same prompt should CRASH with an
index-out-of-range. The two outcomes side by side are the experiment.
"""
import argparse

import torch
import torch.nn.functional as F

from data import load_data
from model import build_gpt
from config import TrainConfig


@torch.no_grad()
def run(model, tok, ids, n_tokens, device, temp=0.8, top_k=None):
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    for _ in range(n_tokens):
        logits, _ = model(idx)               # no truncation: full context
        logits = logits[:, -1, :] / temp
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("inf")
        probs = F.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, nxt], dim=1)
    return tok.decode(idx[0].tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300,
                    help="prompt length (must exceed the model's block_size)")
    ap.add_argument("--tokens", type=int, default=60, help="tokens to generate")
    ap.add_argument("--offset", type=int, default=50000,
                    help="where in the corpus to take the prompt")
    args = ap.parse_args()

    tcfg = TrainConfig()
    with open("input.txt", "r", encoding="utf-8") as f:
        text = f.read()
    prompt = text[args.offset:args.offset + args.n]
    print(f"prompt = {args.n} chars from input.txt offset {args.offset}\n")
    print("PROMPT TEXT:\n" + prompt + "\n" + "=" * 64)

    # --- RoPE: tables computed on the fly for any T, so this should just work ---
    tok, _, _ = load_data("input.txt")
    _, model = build_gpt("ckpt_rope.pt", tcfg.device)
    ids = tok.encode(prompt)
    print(f"\nRoPE model fed {len(ids)} tokens -> generating {args.tokens} more:")
    print(run(model, tok, ids, args.tokens, tcfg.device))

    # --- learned positional embedding: pos_emb has block_size rows only ---
    _, model2 = build_gpt("ckpt_norope.pt", tcfg.device)
    ids2 = tok.encode(prompt)
    print(f"\nLearned-pos model fed the same {len(ids2)} tokens:")
    try:
        _ = run(model2, tok, ids2, 1, tcfg.device)
        print("...did not crash (unexpected)")
    except IndexError as e:
        print(f"IndexError: {e}")
        print("pos_emb is a lookup table of block_size rows - position 128+ has "
              "no entry. That is the hard cap RoPE does not have.")


if __name__ == "__main__":
    main()
