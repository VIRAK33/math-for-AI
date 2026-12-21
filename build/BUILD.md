# BUILD: Implementation Guide for *Math for AI*

The lesson sheets teach the arithmetic; this directory provides executable checks and implementation guidance. Every lesson 01–31 ends with an
**Implementation task (30 min)** block: one file to write, the number that says it is right, and the symptom
that means it is wrong. This document is the index for those 31 blocks, plus the five checkpoints,
the applied reference project and the optional capstone.

Before Lesson 01, read **Orientation 00** (`lessons/lesson-00.tex`, `lesson-00.pdf`). Its two pages
map every box on a sheet, show how to read a formula, give a quick notation key and state what
“done” means. Then consult the **Notation Reference** (`lessons/notation.tex`, `notation.pdf`),
placed immediately after Orientation 00: its seven pages catalogue every sign used in Lessons
01–31 with a reading, meaning, and lesson/page source (`L06 p2` means Lesson 06, page 2). Neither
front-matter document has a build check or an entry in `run_all.py`; the 31 checks begin with S01.

Rule of the course: **a lesson is not finished until its check is green.** Reading is not finishing.

---

## Directory Layout

```
build/
  run_all.py            run every check, or a subset: python run_all.py 01 14
  Makefile              make check / make 01 / make clean
  checks/
    common.py           close(), close_vec(), num_grad()
    s01.py … s31.py     one check per sheet; each exposes NAME and run()
                          (s19 exposes run_all, to avoid clashing with run(lr))
  tiny_transformer/     reference project imported by s27-s31 — see §4
  capstone/             created at sheet 26 — see §5
```

Each check is plain Python with asserts, no test framework. It passes or it raises. Dependencies:
`numpy` always; `torch` for S06, S20 and S27-S31. S06 and S20 skip themselves gracefully if torch
is absent, while the applied checks require it.

```bash
python run_all.py            # all 31
python run_all.py 06 14 24   # a few
make check
```

Current state: **31/31 passing** on Python 3.14, numpy 2.4 / torch 2.10 (CPU).

---

## 1. Five Checkpoints

Run the checkpoint before moving to the next part. If any sheet in it is red, stop — the next part
assumes it.

| Checkpoint | Sheets | Command | You have proved |
|---|---|---|---|
| **I. Shapes and attention** | 01–06 | `python run_all.py 01 02 03 04 05 06` | You can move a tensor through a transformer block by hand and match PyTorch |
| **II. Your own autodiff** | 07–11 | `python run_all.py 07 08 09 10 11` | You can write backward passes that survive a gradient check |
| **III. The objective** | 12–18 | `python run_all.py 12 13 14 15 16 17 18` | Probability → loss, computed two ways that agree |
| **IV. Training** | 19–26 | `python run_all.py 19 20 21 22 23 24 25 26` | Optimisers, stability, metrics, and the capstone contract |
| **V. Applied** | 27–31 | `python run_all.py 27 28 29 30 31` | Tokenise a stream, mask the future, train a tiny model, decode with a KV cache and evaluate held-out NLL |

---

## 2. Build Steps and Checks

| # | File you write | Check (the number that matters) |
|---|---|---|
| 01 | `shape.py` — `linear(x, W)` with an assert | `(8,20,512)@(512,64)→(8,20,64)`, 32,832 parameters |
| 02 | `act.py` — apply a matrix to the unit square | area 1 stays 1; `diag(2,3)` gives 6 = det |
| 03 | `rules.py` — add / matmul / broadcast | 20 assertions, incl. `(3,1)⊙(3,4)→(3,4)` |
| 04 | `power.py` — power iteration | λ→3, v→(1,1)/√2 within 1e-3 in 20 steps |
| 05 | `lora.py` — ΔW = BA | random full-rank factors: rank 4, 512 params vs 4096; `B=0`: rank 0, output unchanged at step 0 |
| 06 | `attention.py` — scaled dot product | matches `F.scaled_dot_product_attention` to 1e-6 |
| 07 | `chain.py` — (3x+1)² at x=2 | 42, numeric agrees to 1e-6 |
| 08 | `value.py` — Value with + × exp log tanh | d/dx log(2eˣ) = 1 |
| 09 | `one_weight.py` — one gradient step | grad −2, w 3 → 3.2, loss 0.5 → 0.18 |
| 10 | `mlp_bp.py` — two layers, all grads | every gradient checked to 1e-5 |
| 11 | `layers_bp.py` — softmax / CE / layernorm | ∇logits = p−y, sum = 1e-12 |
| 12 | `counts.py` — token frequencies | sum = 1 within 1e-12 |
| 13 | `dists.py` — Bernoulli, Poisson, Gaussian | mean = var = 4 for Poisson, within 2% |
| 14 | `joint.py` — the 4×4 grid | c = 1/48, P(X+Y=3) = 0.25, P(X+Y≤2) = 1/6 |
| 15 | `bayes.py` — naive Bayes | posteriors sum to 1; one hand case exact |
| 16 | `sample.py` — sampling with temperature | T=1→2: ordered-label mean 0.42479→0.67984, variance 0.42440→0.59030 (×1.391) |
| 17 | `ce.py` — counting vs gradient descent | two losses agree to 4 decimals; ln 65 = 4.174 |
| 18 | `kl.py` — entropy, KL, perplexity | KL(p‖p) = 0, KL ≥ 0, asymmetric |
| 19 | `gd.py` — lr sweep | 0.1 converges, 1.0 oscillates, 1.1 diverges |
| 20 | `adam.py` — your Adam vs torch | match to 1e-6 over three steps |
| 21 | `landscape.py` — Hessian at a saddle | min eig < 0 < max eig |
| 22 | `reg.py` — decay + dropout | ‖W‖ falls, val-train gap shrinks |
| 23 | `stable.py` — softmax and logsumexp | naive → nan, stable → [0.269, 0.731] |
| 24 | `metrics.py` — 40/10/20/930 | .97 / .80 / .667 / .727 |
| 25 | `train.py` — count params and FLOPs | within 5% of the hand count |
| 26 | `capstone/` — two levels, scorer, panel | ρ ≥ 0.7 vs humans, panel ≥ 70% |
| 27 | `tiny_transformer/tokenizer.py`, `data.py` — byte ids, split, shifted batch | `cat` → `[99,97,116]`, `café` → 5 bytes; targets are the one-token shift |
| 28 | `tiny_transformer/model.py` — causal attention and pre-norm block stack | 135,808 default parameters; changing a future token never changes an earlier logit |
| 29 | `tiny_transformer/train.py` — masked next-token loss, clipped AdamW step, fit loop | loss falls by >1 nat in 30 fixed-seed steps; the same seed reproduces every loss |
| 30 | `tiny_transformer/generate.py` — sampler and KV-cached decoding | cached next-token logits match a full forward pass to 1e-5; greedy output matches token for token |
| 31 | `tiny_transformer/evaluate.py` — mean NLL, perplexity, baseline, bootstrap interval | `[0.5,0.25,0.8,0.4]` → 0.8047 and √5; uniform 256-way → ln 256 and 256 |

---

## 3. Design Rationale for the Checks

Each check fails loudly on the *specific* mistake the sheet is about, not on "something went wrong".
That is the point: S09 asserts the gradient is **negative**, so a sign flip cannot hide behind a
decreasing loss. S14 asserts `c = 1/48`, not just that probabilities sum to one, so normalising over
cells instead of over weights is caught. S20 compares against `torch.optim.Adam` rather than against
your own earlier code, so a wrong bias correction cannot agree with itself.

When you extend a sheet, extend its check the same way: pick the wrong answer a reasonable person
would get, and assert against it.

---

## 4. Applied Track: A Tiny Transformer (Sheets 27–31)

This is the reference implementation behind the Part VII lessons. It is a byte-level, decoder-only
transformer in pure PyTorch, small enough for a CPU smoke run and small enough to count by hand.
The default config is vocabulary 256, context 64, embedding width 64, four heads and two blocks:
**135,808 trainable parameters**. Its modules map one-to-one onto the five checks:

| Sheet | Module | What the check proves |
|---|---|---|
| 27 | `tiny_transformer/tokenizer.py`, `data.py` | bytes round-trip; `x` and `y` are shifted by one; the train/validation split is a prefix/suffix made before windowing |
| 28 | `tiny_transformer/model.py` | causal future-token invariance and the exact hand parameter count |
| 29 | `tiny_transformer/train.py` | padding is ignored; AdamW lowers the loss; the same seed reproduces the loss list |
| 30 | `tiny_transformer/generate.py` | cached logits match uncached logits; greedy cached and uncached outputs match; sampling is seedable |
| 31 | `tiny_transformer/evaluate.py` | NLL → perplexity happens in the right order; baseline and bootstrap interval behave |

From `build/`:

```bash
python3 run_all.py 27 28 29 30 31
python3 -m tiny_transformer.train --steps 200
python3 -m tiny_transformer.generate --prompt "The lamp" --max-new-tokens 48
python3 -m tiny_transformer.evaluate
```

The bundled original story `tiny_transformer/data/tiny_story.txt` is only a smoke-run corpus. The
default seed-0, 200-step run takes validation NLL from about 5.56 to about 2.02 (perplexity about
7.6). Generated text is rough by design and is not a quality claim. For commands, scope and limits,
see `tiny_transformer/README.md`.

These checks exercise the provided reference modules. A separate learner-code harness that imports
stub implementations and hides the reference checks is still a follow-up.

---

## 5. Capstone Proposal (Sheet 26)

The capstone is an optional sheet-26 proposal and is not a prerequisite for Part VII.

**A controlled-quality listing-copy generator — Khmer + English.** Two quality levels, an automatic
scorer, a demo, and a blind panel.

Why this one: the sheets are for building AI, your thesis is about AIGC, and this is the one artefact
that is both. The generated copy at a *known* quality level becomes the stimulus set for the
consumer experiment; the scorer becomes the manipulation check. One effort, two outputs.

Milestones, each with a pass number:

1. **Prompt-only baseline.** 100 listings, blind rubric (fluency, naturalness, persuasiveness),
   inter-rater κ ≥ 0.6. If raters disagree, fix the rubric before anything else.
2. **LoRA fine-tune.** 1–2k Khmer/English pairs, single 24 GB GPU. Pass: held-out rubric beats the
   baseline by ≥ 0.4, and an ablation shows the data (not decoding) caused it.
3. **Scorer.** Embedding similarity + rubric head. Pass: Spearman ρ ≥ 0.7 on 200 held-out items.
4. **The generator app.** Attributes in, three variants at two levels out, with a disclosure label.
   Pass: a 20-person blind panel ranks good above degraded in ≥ 70% of pairs.

The current `checks/s26.py` only tests a six-value toy contract. It does not test a real scorer or
panel; treat it as a placeholder for the proposed measurement, not evidence that the capstone works.

**Data is the bottleneck, not the model.** 1–2k Khmer listing pairs do not exist as a clean dataset.
Log provenance for every row; a reviewer will ask.

**Khmer tokenisation is the trap.** No spaces between words, far worse token efficiency than English,
so the same copy costs several times the tokens and truncation corrupts output silently. Measure
tokens-per-character in week one; it drives context length and cost.

---

## 6. Minimum Starting Point

Write `checks/s09.py` and `checks/s14.py` by hand, from the sheets, before running mine. If your
version of the gradient or the constant comes out wrong, you have found the exact place where reading
felt like understanding and was not.
