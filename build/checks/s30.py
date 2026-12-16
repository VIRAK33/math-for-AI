import torch

from tiny_transformer.generate import generate, sample_next
from tiny_transformer.model import TinyGPT, TinyGPTConfig

NAME = "S30  generation: cached logits and greedy continuations match uncached"


def run():
    torch.manual_seed(1)
    cfg = TinyGPTConfig(
        vocab_size=32,
        block_size=12,
        n_layer=2,
        n_head=2,
        n_embd=16,
        dropout=0.0,
    )
    model = TinyGPT(cfg)
    model.eval()
    prompt = torch.tensor([[1, 2, 3, 4, 5]])

    with torch.no_grad():
        full_logits, _ = model(prompt)
        cached_logits, past = model(prompt, use_cache=True)
        assert torch.allclose(full_logits, cached_logits, atol=1e-6)

        next_token = torch.tensor([[7]])
        one_step, _ = model(next_token, past_key_values=past, use_cache=True)
        full_two, _ = model(torch.cat((prompt, next_token), dim=1))
        assert torch.allclose(one_step[:, -1], full_two[:, -1], atol=1e-5)

    cached = generate(
        model, prompt, max_new_tokens=6, temperature=0.0, use_cache=True
    )
    uncached = generate(
        model, prompt, max_new_tokens=6, temperature=0.0, use_cache=False
    )
    assert torch.equal(cached, uncached)
    assert tuple(cached.shape) == (1, 11)

    scores = torch.tensor([0.1, 2.0, 0.5, -1.0])
    assert sample_next(scores, temperature=0.0) == 1
    assert (
        sample_next(
            scores,
            temperature=1.0,
            top_k=1,
            generator=torch.Generator().manual_seed(0),
        )
        == 1
    )
    assert (
        sample_next(
            scores,
            temperature=1.0,
            top_p=0.01,
            generator=torch.Generator().manual_seed(0),
        )
        == 1
    )

    sampled_a = generate(
        model,
        prompt,
        max_new_tokens=4,
        temperature=1.2,
        top_k=8,
        use_cache=False,
        generator=torch.Generator().manual_seed(5),
    )
    sampled_b = generate(
        model,
        prompt,
        max_new_tokens=4,
        temperature=1.2,
        top_k=8,
        use_cache=False,
        generator=torch.Generator().manual_seed(5),
    )
    assert torch.equal(sampled_a, sampled_b)

