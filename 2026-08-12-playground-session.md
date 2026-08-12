# 2026-08-12 — Playground Session (RoPE extrapolation + KV cache)

One-hour play session after a run of paper reading. Everything here was tried,
measured, and then **reverted** — all code changes were undone with `git checkout`
and the two new scripts deleted, so the working tree is back at HEAD and the
config is back at the 10.7M scale. This file is the record of what was done so
the results aren't lost with the code.

## Why the session started with a bug

The first thing hit was a silent mismatch: `config.py` defaults were the 10.7M
recipe (6 layers / 384 dim / block 256), but every checkpoint on disk is the
~0.9M recipe (4 layers / 128 dim). `prompt.py`, `sample.py`, and `viz.py` all
build the model from the config and then load a checkpoint, so they crashed with
a `state_dict` size mismatch. Nothing interactive worked until the config was
reverted to match the checkpoints (and a `--ckpt` / `--rope` flag was added so
checkpoints could be selected explicitly). This is worth remembering: the 10.7M
config is a Colab/GPU config, and no local checkpoint matches it.

### Checkpoint inventory (as measured, 2026-08-12)

| file | params | n_layer | n_embd | block | rope | val |
|---|---|---|---|---|---|---|
| `ckpt.pt` | 0.83M | 4 | 128 | 64 | no | — (old format) |
| `ckpt_bs128_val1.593.pt` | 0.89M | 4 | 128 | 128 | no | 1.593 |
| `ckpt_bs64_val1.58.pt` | 0.83M | 4 | 128 | 64 | no | — |
| `ckpt_norope.pt` | 0.89M | 4 | 128 | 128 | no | 1.664 |
| `ckpt_rope.pt` | 0.91M | 4 | 128 | 128 | **yes** | 1.554 |

**The 10.7M model's checkpoint is not on this machine.** The runs are documented
in `README.md` / `EXPERIMENTS.md` (val 1.475 @ iter 2250 on 1 MB, 1.364 on 5.6 MB,
etc.), but the weights were never pulled back from Colab. `*.pt` is gitignored so
nothing is in git history either. Almost certainly still in Google Drive if the
Colab save used `--out /content/drive/MyDrive/...`, or lost if it went to the
ephemeral VM disk. **Open question: locate and download the 10.7M checkpoint.**

## Experiment 1 — Generation playground

Fixed the loading bug, then played with `prompt.py` on `ckpt_rope.pt`:

- **Temperature sweep (0.4 → 1.4):** at 0.4 the model is confidently repetitive
  ("the man of the house of the charge"); at 1.4 it degrades into fragment
  gibberish but still invents *real* speaker tags ("FRIAR LAURENCE:"). The tags
  being robust to high temperature suggests speaker structure is strongly learned.
- **Famous-line completion:** "To be or not to be" → "To be or not to be so in
  the house of the eyes." It does not reproduce the actual line — the 800K model
  is not memorization-heavy at val 1.55 — but it is fluent pseudo-Shakespeare.
- **RoPE vs learned-pos side by side (same prompt):** `ckpt_norope.pt`
  independently emitted "KING EDWARD IV:" and "WARWICK:" — real memorized
  character names from Henry VI/Richard III. Purely anecdotal, but it is the
  0.097 val gap made visible as text.

Takeaway: the numbers and the text agree, but the text makes it visceral in a
way the loss table doesn't.

## Experiment 2 — RoPE length extrapolation

The claim in `RoPE.md`: relative position falls out of geometry, so "context
length stops being a hard cap." Tested it against the block-128 model.

**Code changed (in `model.py`, since reverted):**
- `rope_tables` are normally precomputed for `block_size` positions and stored as
  buffers. Added a fallback: when `T > block_size`, compute cos/sin tables on the
  fly for `T` (same formula, so positions 0–127 are identical to training).
- The causal `tril` mask is also precomputed at `block_size`; added the same
  on-the-fly fallback.
- `GPT.generate` gained a `truncate=False` path so a prompt longer than
  `block_size` could be fed whole.

**New script (`extrapolate.py`, since deleted):** feed a 300-char passage from
`input.txt` (in-distribution, valid vocab) to the block-128 model; generate with
full context; then feed the same prompt to the learned-pos model.

**Result:**

- **RoPE runs past position 128.** It keeps generating — degraded but structured
  (real words, speaker-like rhythm). E.g. continuation past 128: "Firstaster,
  hand the spile thou consell't;" — plausible-*shaped* but drifting from fluent.
- **Learned-pos crashes at position 128+** with `IndexError` — `pos_emb` is a
  lookup table of exactly `block_size` rows. That is the hard cap, demonstrated
  mechanically, not asserted.

Interpretation: the "no hard cap" claim holds in the strong sense (it runs, where
learned-pos cannot) and fails in the weak sense (quality still degrades — RoPE
extrapolates gracefully but not for free). This matches what the RoPE/RoFormer
literature reports qualitatively for small models: extrapolation degrades without
long-context tricks like NTK / YaRN.

## Experiment 3 — KV-cache decoding

**New script (`kvcache.py`, since deleted):** same tokens generated two ways.
Naive recomputes the full forward (all attention scores) every step; cached does
a one-time prefill that stores each layer's K/V, then per step computes only the
new token's q/k/v and attends against the growing cache.

**A real bug found and fixed along the way:** an off-by-one in the first version
of the decode loop. The prefill gives the last prompt position's representation,
which predicts the *first* new token — but the initial loop re-embedded the
prompt's last token *as* the new token and never read that first prediction, so
every token was shifted one step. The fix: read the first token from the prefill
output before entering the loop. Symptom of the bug: outputs diverged from naive
at the very first generated token. This is a good example of why the correctness
check (compare cached vs naive greedy outputs) matters — the bug was silent in
speed terms.

**Measured (CPU, 0.91M model, greedy, 200 tokens, 80-token prompt):**

```
naive  :  65.9 tok/s   (3.035s)
cached : 167.7 tok/s   (1.192s)
speedup: 2.55x
tokens identical through block_size=128: True
```

**Honest caveats:** 2.55x is modest and expected here. The model is tiny and
FFN-dominated, and CPU kernel-launch overhead dominates at this size (already
noted in the README). The O(T²)→O(T) win grows with context length and with
model scale — the real payoff is at the sizes where the T×T scores matrix stops
fitting in cache/memory, which is precisely the FlashAttention/GQA framing in the
Week 4 reading.

Also printed (the shapes, which is the actual Week 4 deliverable):
naive recomputes `(1, 4, 128, 128)` scores every step; cached computes
`(1, 4, 1, T)` against a K/V that only grows.

## Follow-ups / open questions

1. **Locate the 10.7M checkpoint** (Google Drive most likely). Not on this
   machine; the config scale and the checkpoints are out of sync because of it.
2. **Code duplication:** `extrapolate.py` and `kvcache.py` both re-implement the
   attention math from `model.py` (plus the on-the-fly RoPE/mask fallbacks). That
   duplication drifts if kept. If either is folded into the project proper, it
   belongs *inside* `model.py` as a method, not as a parallel reimplementation.
3. **KV cache is the Week 4 deliverable** ("naive attention shapes vs cached
   decoding shapes, printed"). The shapes printout above is the prototype of it.
4. **RoPE extrapolation degrades** — if this becomes an experiment, the honest
   follow-up is measuring *how much* it degrades (per-character loss past
   position 128, or a coherence proxy), not just "it runs."

## Status (updated)

The code was briefly reverted (a `git checkout` + deleting `extrapolate.py` /
`kvcache.py`) when only the config was meant to change, then **restored**. Current
state:

- `config.py` is back at the **10.7M scale** (6 layers / 384 dim / block 256) —
  that was the intended change.
- `model.py`, `prompt.py`, `sample.py`, `viz.py`, `extrapolate.py`, `kvcache.py`
  are all back, and `extrapolate.py` / `kvcache.py` are re-verified (RoPE runs
  past 128, learned-pos still `IndexError`s, KV cache 2.99x, tokens identical).
- New in the restored version: a `build_gpt(path, device)` helper in `model.py`
  that reads the architecture from a checkpoint (n_embd, n_layer, block_size,
  RoPE-vs-learned, n_head from the RoPE head size) instead of from `config.py`.
  This is why the interactive scripts now work with the 10.7M config even when
  loading the small local checkpoints. One caveat: `build_gpt` assumes 4 heads
  for learned-pos checkpoints (true for all local ones).

Nothing has been committed.
