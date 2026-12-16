import math

import torch

from checks.common import close
from tiny_transformer.model import TinyGPT, TinyGPTConfig
from tiny_transformer.train import fit, language_model_loss

NAME = "S29  training: padding ignored, seeds reproduce, loss actually falls"


def run():
    logits = torch.zeros(1, 2, 4)
    targets = torch.tensor([[1, -100]])
    loss = language_model_loss(logits, targets)
    assert close(float(loss), math.log(4), tol=1e-6), float(loss)

    cfg = TinyGPTConfig(
        vocab_size=16,
        block_size=8,
        n_layer=1,
        n_head=2,
        n_embd=16,
        dropout=0.0,
    )
    ids = torch.tensor([i % 16 for i in range(128)], dtype=torch.long)

    def run_once(seed):
        torch.manual_seed(seed)
        model = TinyGPT(cfg)
        return fit(
            model,
            ids,
            steps=30,
            batch_size=8,
            lr=5e-3,
            seed=seed,
        )

    first_run = run_once(3)
    second_run = run_once(3)
    first_loss, last_loss = first_run["loss"][0], first_run["loss"][-1]
    assert math.isfinite(first_loss) and math.isfinite(last_loss)
    assert last_loss < first_loss - 1.0, (first_loss, last_loss)
    assert all(
        abs(a - b) < 1e-7
        for a, b in zip(first_run["loss"], second_run["loss"], strict=True)
    )
    assert first_run["tokens_seen"] == 30 * 8 * 8

