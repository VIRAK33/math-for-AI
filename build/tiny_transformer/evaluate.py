"""Held-out loss, perplexity, a baseline, and a resampling interval."""
from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
import torch
import torch.nn.functional as F


def nll_from_probs(probs: Iterable[float]) -> float:
    """Mean negative log-likelihood from the probabilities assigned to targets."""
    p = np.asarray(list(probs), dtype=float)
    if p.ndim != 1 or p.size == 0 or np.any((p <= 0) | (p > 1)):
        raise ValueError("probs must be a non-empty sequence of values in (0, 1]")
    return float(-np.log(p).mean())


def perplexity_from_nll(nll: float) -> float:
    """Perplexity is exp(mean NLL), not the mean of per-token perplexities."""
    return float(math.exp(nll))


def uniform_baseline(vocab_size: int) -> dict[str, float]:
    if vocab_size < 2:
        raise ValueError("vocab_size must be at least 2")
    return {
        "nll": float(math.log(vocab_size)),
        "perplexity": float(vocab_size),
    }


def bootstrap_ci(
    nlls: Iterable[float],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """Percentile bootstrap interval for the mean NLL.

    This resamples individual tokens, which treats correlated tokens as
    independent. For real text, resample whole documents or blocks instead.
    """
    values = np.asarray(list(nlls), dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("nlls must be a non-empty 1-D sequence of finite numbers")
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between 0 and 1")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values.size, size=(n_boot, values.size))
    means = values[indices].mean(axis=1)
    low, high = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(values.mean()), "low": float(low), "high": float(high)}


@torch.no_grad()
def evaluate_nll(
    model: torch.nn.Module,
    ids: torch.Tensor,
    block_size: int | None = None,
) -> dict[str, object]:
    """Evaluate mean NLL and perplexity on a 1-D stream of token ids.

    Consecutive chunks overlap by one token because that token is the next
    target for the previous chunk. Every predicted token is counted once.
    """
    if ids.ndim != 1 or ids.numel() < 2:
        raise ValueError("ids must contain at least two tokens")
    size = model.config.block_size if block_size is None else int(block_size)
    if size < 1 or size > model.config.block_size:
        raise ValueError("block_size must lie in [1, model.config.block_size]")

    was_training = model.training
    model.eval()
    losses: list[np.ndarray] = []
    try:
        for start in range(0, ids.numel() - 1, size):
            chunk = ids[start : start + size + 1]
            x = chunk[:-1].unsqueeze(0)
            y = chunk[1:].unsqueeze(0)
            logits, _ = model(x)
            flat_logits = logits.reshape(-1, logits.shape[-1])
            flat_y = y.reshape(-1)
            chunk_losses = F.cross_entropy(
                flat_logits, flat_y, reduction="none"
            )
            losses.append(chunk_losses.float().cpu().numpy())
    finally:
        model.train(was_training)

    token_nlls = np.concatenate(losses)
    nll = float(token_nlls.mean())
    return {
        "tokens": int(token_nlls.size),
        "nll": nll,
        "perplexity": perplexity_from_nll(nll),
        "token_nlls": token_nlls,
    }


def main(argv: list[str] | None = None) -> None:
    import argparse
    import json
    from pathlib import Path

    from .data import load_ids, split_ids
    from .model import load_checkpoint
    from .tokenizer import ByteTokenizer

    default_data = Path(__file__).with_name("data") / "tiny_story.txt"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="runs/tiny.pt")
    parser.add_argument("--data", type=Path, default=default_data)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    model, _ = load_checkpoint(args.checkpoint)
    ids = load_ids(args.data, ByteTokenizer())
    _, val_ids = split_ids(ids, 0.1)
    result = evaluate_nll(model, val_ids)
    ci = bootstrap_ci(
        result["token_nlls"], n_boot=args.n_boot, seed=args.seed
    )
    report = {
        "tokens": result["tokens"],
        "nll": result["nll"],
        "perplexity": result["perplexity"],
        "nll_95ci": [ci["low"], ci["high"]],
        "perplexity_95ci": [
            perplexity_from_nll(ci["low"]),
            perplexity_from_nll(ci["high"]),
        ],
        "uniform_baseline": uniform_baseline(model.config.vocab_size),
        "note": "naive token bootstrap; correlated tokens make this interval optimistic",
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

