"""Autoregressive decoding, with an exact KV-cache path."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def sample_next(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    generator: torch.Generator | None = None,
) -> int:
    """Choose one token id from a 1-D logits vector."""
    if logits.ndim != 1:
        raise ValueError("logits must be a 1-D tensor")
    if temperature < 0:
        raise ValueError("temperature must be non-negative")
    if temperature == 0:
        return int(torch.argmax(logits))
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be at least 1")
    if top_p is not None and not 0 < top_p <= 1:
        raise ValueError("top_p must lie in (0, 1]")

    scores = logits / temperature
    if top_k is not None:
        k = min(int(top_k), scores.numel())
        threshold = torch.topk(scores, k).values[-1]
        scores = scores.masked_fill(scores < threshold, float("-inf"))

    if top_p is not None:
        sorted_scores, sorted_ids = torch.sort(scores, descending=True)
        sorted_probs = F.softmax(sorted_scores, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        keep = (cumulative - sorted_probs) <= top_p
        filtered = torch.full_like(sorted_scores, float("-inf"))
        filtered[keep] = sorted_scores[keep]
        choice = torch.multinomial(
            F.softmax(filtered, dim=-1), 1, generator=generator
        )
        return int(sorted_ids[choice])

    probs = F.softmax(scores, dim=-1)
    choice = torch.multinomial(probs, 1, generator=generator)
    return int(choice)


@torch.no_grad()
def generate(
    model: torch.nn.Module,
    idx: torch.Tensor,
    max_new_tokens: int,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    use_cache: bool = True,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Append at most ``max_new_tokens`` sampled tokens to a batch of size one."""
    if idx.ndim != 2 or idx.size(0) != 1 or idx.size(1) < 1:
        raise ValueError("idx must have shape (1, sequence) with sequence >= 1")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")
    if max_new_tokens == 0:
        return idx.clone()

    block_size = model.config.block_size
    if use_cache and idx.size(1) + max_new_tokens > block_size:
        raise ValueError(
            "cached generation must fit inside block_size; "
            "shorten the prompt or pass use_cache=False"
        )

    was_training = model.training
    model.eval()
    try:
        if use_cache:
            logits, past = model(idx, use_cache=True)
            for step in range(max_new_tokens):
                next_id = sample_next(
                    logits[0, -1],
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    generator=generator,
                )
                next_tensor = torch.tensor(
                    [[next_id]], dtype=torch.long, device=idx.device
                )
                idx = torch.cat((idx, next_tensor), dim=1)
                if step + 1 < max_new_tokens:
                    logits, past = model(
                        next_tensor, past_key_values=past, use_cache=True
                    )
        else:
            for _ in range(max_new_tokens):
                context = idx[:, -block_size:]
                logits, _ = model(context)
                next_id = sample_next(
                    logits[0, -1],
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    generator=generator,
                )
                next_tensor = torch.tensor(
                    [[next_id]], dtype=torch.long, device=idx.device
                )
                idx = torch.cat((idx, next_tensor), dim=1)
    finally:
        model.train(was_training)
    return idx


def main(argv: list[str] | None = None) -> None:
    import argparse

    from .model import load_checkpoint
    from .tokenizer import ByteTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="runs/tiny.pt")
    parser.add_argument("--prompt", default="The lamp")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args(argv)

    model, _ = load_checkpoint(args.checkpoint)
    tokenizer = ByteTokenizer()
    prompt_ids = tokenizer.encode(args.prompt)
    if not prompt_ids:
        raise SystemExit("prompt must not be empty")
    prompt = torch.tensor([prompt_ids], dtype=torch.long)
    use_cache = (
        not args.no_cache
        and prompt.size(1) + args.max_new_tokens <= model.config.block_size
    )
    generator = torch.Generator().manual_seed(args.seed)
    output = generate(
        model,
        prompt,
        args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        use_cache=use_cache,
        generator=generator,
    )
    print(tokenizer.decode(output[0].tolist(), errors="replace"))


if __name__ == "__main__":
    main()

