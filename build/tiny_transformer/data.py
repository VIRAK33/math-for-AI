"""Load text, make a held-out split, and sample next-token examples."""
from __future__ import annotations

from pathlib import Path

import torch

from .tokenizer import ByteTokenizer


def load_ids(path: str | Path, tokenizer: ByteTokenizer | None = None) -> torch.Tensor:
    """Read a UTF-8 file and return its byte ids as a 1-D tensor."""
    tok = tokenizer or ByteTokenizer()
    text = Path(path).read_text(encoding="utf-8")
    return torch.tensor(tok.encode(text), dtype=torch.long)


def split_ids(
    ids: torch.Tensor, val_fraction: float = 0.1
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return contiguous train and validation prefixes/suffixes.

    Splitting before windows are drawn keeps every validation window disjoint
    from every training window.
    """
    if ids.ndim != 1 or ids.numel() < 2:
        raise ValueError("ids must be a 1-D tensor with at least two tokens")
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must lie strictly between 0 and 1")
    n_val = max(1, min(ids.numel() - 1, int(round(ids.numel() * val_fraction))))
    return ids[:-n_val], ids[-n_val:]


def next_token_batch(
    ids: torch.Tensor,
    batch_size: int,
    block_size: int,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample ``batch_size`` contexts and their one-byte-shifted targets.

    For a start index s, x = ids[s:s+T] and y = ids[s+1:s+T+1]. The model
    therefore predicts y[:, t] from x[:, :t+1], never from its own target.
    """
    if ids.ndim != 1:
        raise ValueError("ids must be a 1-D tensor")
    if batch_size < 1 or block_size < 1:
        raise ValueError("batch_size and block_size must be positive")
    if ids.numel() <= block_size:
        raise ValueError("need at least block_size + 1 tokens")

    starts = torch.randint(
        0,
        ids.numel() - block_size,
        (batch_size,),
        generator=generator,
        device=ids.device,
    )
    x = torch.stack([ids[s : s + block_size] for s in starts])
    y = torch.stack([ids[s + 1 : s + block_size + 1] for s in starts])
    return x, y

