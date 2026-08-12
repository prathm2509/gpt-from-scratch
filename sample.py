"""Generate text from a trained checkpoint:  python sample.py
Switch the model class to GPT once you've built and trained it."""
import argparse
import torch
from data import load_data
from model import BigramLanguageModel, GPT, build_gpt
from config import GPTConfig, TrainConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt_rope.pt", help="checkpoint to load")
    args = ap.parse_args()

    tcfg = TrainConfig()
    tok, _, _ = load_data("input.txt")
    cfg, model = build_gpt(args.ckpt, tcfg.device)
    model.eval()

    ctx = torch.zeros((1, 1), dtype=torch.long, device=tcfg.device)
    out = model.generate(ctx, max_new_tokens=500)[0].tolist()
    print(tok.decode(out))


if __name__ == "__main__":
    main()
