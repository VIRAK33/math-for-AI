"""Train the tiny transformer and print the numbers that show it learned."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import load_ids, next_token_batch, split_ids
from .evaluate import evaluate_nll
from .model import (
    TinyGPT,
    TinyGPTConfig,
    count_parameters,
    save_checkpoint,
)
from .tokenizer import ByteTokenizer


def language_model_loss(
    logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = -100
) -> torch.Tensor:
    """Mean next-token cross-entropy, ignoring padding targets."""
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        ignore_index=ignore_index,
    )


def train_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
    grad_clip: float | None = 1.0,
    ignore_index: int = -100,
) -> float:
    """One forward/backward/update step; returns the pre-update loss."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits, _ = model(x)
    loss = language_model_loss(logits, y, ignore_index=ignore_index)
    loss.backward()
    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return float(loss.detach())


def fit(
    model: torch.nn.Module,
    train_ids: torch.Tensor,
    *,
    steps: int = 100,
    batch_size: int = 16,
    lr: float = 3e-3,
    seed: int = 0,
    grad_clip: float | None = 1.0,
    val_ids: torch.Tensor | None = None,
) -> dict[str, list]:
    """Run AdamW for a fixed number of steps and return step losses.

    Seeding before optimizer creation makes batch order deterministic. With
    dropout=0 the returned losses are reproducible run to run.
    """
    if steps < 1 or batch_size < 1:
        raise ValueError("steps and batch_size must be positive")
    torch.manual_seed(seed)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    history: dict[str, list] = {"loss": [], "val": []}

    if val_ids is not None:
        result = evaluate_nll(model, val_ids)
        history["val"].append(
            {
                "step": 0,
                "nll": result["nll"],
                "perplexity": result["perplexity"],
                "tokens": result["tokens"],
            }
        )

    block_size = model.config.block_size
    for _ in range(steps):
        x, y = next_token_batch(train_ids, batch_size, block_size, generator)
        history["loss"].append(
            train_step(model, optimizer, x, y, grad_clip=grad_clip)
        )

    if val_ids is not None:
        result = evaluate_nll(model, val_ids)
        history["val"].append(
            {
                "step": steps,
                "nll": result["nll"],
                "perplexity": result["perplexity"],
                "tokens": result["tokens"],
            }
        )
    history["tokens_seen"] = steps * batch_size * block_size
    return history


def main(argv: list[str] | None = None) -> None:
    default_data = Path(__file__).with_name("data") / "tiny_story.txt"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=default_data)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("runs/tiny.pt"))
    args = parser.parse_args(argv)

    tokenizer = ByteTokenizer()
    if args.data.exists():
        ids = load_ids(args.data, tokenizer)
    else:
        raise SystemExit(f"data file not found: {args.data}")
    train_ids, val_ids = split_ids(ids, 0.1)
    if train_ids.numel() <= 64 or val_ids.numel() <= 64:
        raise SystemExit("corpus is too small for the default block_size=64")

    torch.manual_seed(args.seed)
    model = TinyGPT(TinyGPTConfig())
    before = evaluate_nll(model, val_ids)
    print(f"parameters: {count_parameters(model):,}")
    print(f"tokens: train={train_ids.numel():,} val={val_ids.numel():,}")
    print(f"before: val nll={before['nll']:.3f} ppl={before['perplexity']:.2f}")

    history = fit(
        model,
        train_ids,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        val_ids=val_ids,
    )
    after = history["val"][-1]
    print(
        f"step {args.steps:4d}: train loss={history['loss'][-1]:.3f}  "
        f"val nll={after['nll']:.3f} ppl={after['perplexity']:.2f}"
    )
    save_checkpoint(args.out, model)
    print(f"saved checkpoint: {args.out}")


if __name__ == "__main__":
    main()

