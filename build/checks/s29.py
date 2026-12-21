import math

import torch

from checks.common import close
from tiny_transformer.model import TinyGPT, TinyGPTConfig
from tiny_transformer.train import fit, language_model_loss

NAME = "S29  training: zero-logit baseline, gradient rows, valid count, seeds reproduce, loss falls"


def diagnose_curves(train_early, train_late, val_early, val_late, test_late):
    """Read held-out curves the way Lesson 29 Section 2 does.

    Training falling while validation rises is overfitting or a train/validation
    mismatch, not leakage. Leakage reports validation close to training and far below
    a fresh test stream.
    """
    overfitting_or_mismatch = train_late < train_early and val_late > val_early
    leakage = val_late < train_late + 0.05 and test_late > val_late + 0.25
    return overfitting_or_mismatch, leakage


def run():
    # Zero logits give exactly ln V, the uniform gradient p - e_y, and no padding gradient.
    zero_logits = torch.zeros(1, 2, 4, requires_grad=True)
    targets = torch.tensor([[1, -100]])
    loss = language_model_loss(zero_logits, targets)
    assert close(float(loss.detach()), math.log(4), tol=1e-6), float(loss.detach())
    loss.backward()
    assert torch.allclose(
        zero_logits.grad[0, 0], torch.tensor([0.25, -0.75, 0.25, 0.25]), atol=1e-6
    )
    assert torch.equal(zero_logits.grad[0, 1], torch.zeros(4))

    # Byte vocabulary baseline: NLL = ln 256 at zero logits.
    zero256 = torch.zeros(1, 1, 256, requires_grad=True)
    loss256 = language_model_loss(zero256, torch.tensor([[97]]))
    assert close(float(loss256.detach()), math.log(256), tol=1e-6), float(loss256.detach())
    loss256.backward()
    uniform_grad = torch.full((256,), 1 / 256)
    uniform_grad[97] -= 1.0
    assert torch.allclose(zero256.grad[0, 0], uniform_grad, atol=1e-6)

    # Shifting every logit by a constant leaves the stable loss unchanged.
    shifted = torch.full((1, 2, 4), 800.0)
    assert close(float(language_model_loss(shifted, targets)), math.log(4), tol=1e-6)

    # Worked example (Lesson 29, Steps 1-2): full softmax rows give p - e_y.
    z_rows = torch.tensor(
        [
            [0.0, math.log(8.0), 0.0],
            [math.log(7.0), 0.0, math.log(2.0)],
        ]
    )
    logits = z_rows[None, :, :].clone().requires_grad_(True)
    targets = torch.tensor([[1, 0]])
    loss = language_model_loss(logits, targets)
    assert close(float(loss.detach()), 0.289909, tol=1e-5), float(loss.detach())
    loss.backward()
    rows = logits.grad[0] * 2  # undo the mean over N_M = 2
    assert torch.allclose(
        rows[0], torch.tensor([0.1, -0.2, 0.1]), atol=1e-6
    ), rows[0]
    assert torch.allclose(
        rows[1], torch.tensor([-0.3, 0.1, 0.2]), atol=1e-6
    ), rows[1]
    assert torch.allclose(rows.sum(dim=1), torch.zeros(2), atol=1e-6)

    # Valid-target count and denominator: 2 valid targets out of B*T = 3 slots.
    padded_logits = torch.cat(
        [z_rows, torch.tensor([[5.0, -3.0, 2.0]])], dim=0
    )[None, :, :]
    padded_targets = torch.tensor([[1, 0, -100]])
    assert int(padded_targets.numel()) == 3
    assert int((padded_targets != -100).sum()) == 2
    padded_loss = language_model_loss(padded_logits, padded_targets)
    assert close(float(padded_loss), 0.289909, tol=1e-5), float(padded_loss)
    wrong_denominator = (math.log(1 / 0.8) + math.log(1 / 0.7)) / 3
    assert float(padded_loss) - wrong_denominator > 0.09

    # Verified synthetic-run diagnostics: rising validation is overfitting/mismatch;
    # the leaky split's reported validation is far below a fresh test stream.
    clean = diagnose_curves(0.471944, 0.384813, 0.934207, 1.149157, 1.070553)
    assert clean == (True, False), clean
    assert abs(1.070553 - 1.149157) < 0.1
    leaked = diagnose_curves(2.802, 0.451677, 2.802, 0.476217, 1.028336)
    assert leaked == (False, True), leaked
    assert abs(0.476217 - 0.451677) < 0.05
    assert 1.028336 - 0.476217 > 0.5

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
