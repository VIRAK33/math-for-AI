"""A compact decoder-only transformer with an optional KV cache."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TinyGPTConfig:
    vocab_size: int = 256
    block_size: int = 64
    n_layer: int = 2
    n_head: int = 4
    n_embd: int = 64
    dropout: float = 0.0


class CausalSelfAttention(nn.Module):
    def __init__(self, config: TinyGPTConfig):
        super().__init__()
        if config.n_embd % config.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.q_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.k_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.v_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.o_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.attn_drop = nn.Dropout(config.dropout)
        self.resid_drop = nn.Dropout(config.dropout)
        self.scale = self.head_dim**-0.5

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        batch, seq_len, n_embd = x.shape

        def split_heads(t: torch.Tensor) -> torch.Tensor:
            return t.view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)

        q = split_heads(self.q_proj(x))
        k = split_heads(self.k_proj(x))
        v = split_heads(self.v_proj(x))

        past_len = 0
        if kv_cache is not None:
            past_k, past_v = kv_cache
            if past_k.size(0) != batch or past_k.size(1) != self.n_head:
                raise ValueError("cache batch/head dimensions do not match the model")
            past_len = past_k.size(2)
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)

        scores = (q @ k.transpose(-2, -1)) * self.scale
        query_positions = torch.arange(
            past_len, past_len + seq_len, device=x.device
        )
        key_positions = torch.arange(past_len + seq_len, device=x.device)
        allowed = key_positions[None, :] <= query_positions[:, None]
        scores = scores.masked_fill(~allowed, float("-inf"))
        weights = self.attn_drop(F.softmax(scores, dim=-1))
        out = weights @ v
        out = out.transpose(1, 2).contiguous().view(batch, seq_len, n_embd)
        out = self.resid_drop(self.o_proj(out))
        present = (k, v) if use_cache else None
        return out, present


class MLP(nn.Module):
    def __init__(self, config: TinyGPTConfig):
        super().__init__()
        self.fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    def __init__(self, config: TinyGPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        attn_out, present = self.attn(self.ln_1(x), kv_cache, use_cache)
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x, present


class TinyGPT(nn.Module):
    """Pre-norm decoder-only transformer with untied input/output embeddings.

    All linear layers omit biases. That keeps the parameter-count formula in
    lesson 28 exact and makes the model easier to inspect.
    """

    def __init__(self, config: TinyGPTConfig | None = None):
        super().__init__()
        self.config = config or TinyGPTConfig()
        if self.config.n_embd % self.config.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        self.token_embedding = nn.Embedding(self.config.vocab_size, self.config.n_embd)
        self.position_embedding = nn.Embedding(
            self.config.block_size, self.config.n_embd
        )
        self.drop = nn.Dropout(self.config.dropout)
        self.blocks = nn.ModuleList(
            [Block(self.config) for _ in range(self.config.n_layer)]
        )
        self.ln_f = nn.LayerNorm(self.config.n_embd)
        self.head = nn.Linear(self.config.n_embd, self.config.vocab_size, bias=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(
        self,
        idx: torch.Tensor,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]] | None]:
        if idx.ndim != 2:
            raise ValueError("idx must have shape (batch, sequence)")
        batch, seq_len = idx.shape
        if seq_len < 1:
            raise ValueError("idx must contain at least one token")
        if past_key_values is not None and len(past_key_values) != len(self.blocks):
            raise ValueError("cache must contain one entry per transformer block")

        past_len = 0 if past_key_values is None else past_key_values[0][0].size(2)
        if past_len + seq_len > self.config.block_size:
            raise ValueError("sequence plus cached tokens exceeds block_size")

        positions = torch.arange(past_len, past_len + seq_len, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)[None, :, :]
        x = self.drop(x)
        presents: list[tuple[torch.Tensor, torch.Tensor]] | None = [] if use_cache else None
        for layer, block in enumerate(self.blocks):
            past = None if past_key_values is None else past_key_values[layer]
            x, present = block(x, past, use_cache)
            if presents is not None:
                presents.append(present)  # type: ignore[arg-type]
        logits = self.head(self.ln_f(x))
        return logits, presents


def count_parameters(model: nn.Module) -> int:
    """Count trainable scalar parameters; the model has no tied parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(path: str | Path, model: TinyGPT) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"config": asdict(model.config), "state_dict": model.state_dict()},
        destination,
    )


def load_checkpoint(path: str | Path) -> tuple[TinyGPT, TinyGPTConfig]:
    blob = torch.load(path, map_location="cpu", weights_only=True)
    config = TinyGPTConfig(**blob["config"])
    model = TinyGPT(config)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model, config

