import torch

from tiny_transformer.model import TinyGPT, TinyGPTConfig, count_parameters

NAME = "S28  causal transformer block: future tokens cannot change earlier logits"


def run():
    torch.manual_seed(0)
    model = TinyGPT(TinyGPTConfig())
    model.eval()
    assert count_parameters(model) == 135_808, count_parameters(model)
    # Parameter-count sensitivities stated in Lesson 28.
    assert 135_808 - 256 * 64 == 119_424          # tied output head
    assert 135_808 + 2 * 9 * 64 + 256 == 137_216  # biases on six block linear maps + head
    assert 135_808 - 5 * 64 == 135_488            # omit the five LayerNorm biases

    idx = torch.tensor([[0, 1, 2, 3, 4, 5]])
    changed = torch.tensor([[0, 1, 2, 9, 4, 5]])
    with torch.no_grad():
        logits, _ = model(idx)
        changed_logits, _ = model(changed)
    assert tuple(logits.shape) == (1, 6, 256)
    assert torch.allclose(logits[:, :3], changed_logits[:, :3], atol=1e-6), (
        "a future token changed an earlier logit"
    )
    assert not torch.allclose(logits[:, 3:], changed_logits[:, 3:], atol=1e-7)

    try:
        TinyGPT(TinyGPTConfig(n_embd=30, n_head=4))
    except ValueError:
        pass
    else:
        raise AssertionError("n_head must divide n_embd")
