import math

import torch

from checks.common import close
from tiny_transformer.evaluate import (
    bootstrap_ci,
    evaluate_nll,
    nll_from_probs,
    perplexity_from_nll,
    uniform_baseline,
)
from tiny_transformer.model import TinyGPTConfig

NAME = "S31  evaluation: NLL -> perplexity, uniform baseline, resampling interval"


class UniformModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = TinyGPTConfig(
            vocab_size=4, block_size=4, n_layer=1, n_head=1, n_embd=4
        )

    def forward(self, x, past_key_values=None, use_cache=False):
        batch, seq_len = x.shape
        return torch.zeros(batch, seq_len, 4), None


def run():
    nll = nll_from_probs([0.5, 0.25, 0.8, 0.4])
    assert close(nll, 0.804718956, tol=1e-6), nll
    assert close(perplexity_from_nll(nll), math.sqrt(5), tol=1e-6)

    baseline = uniform_baseline(256)
    assert close(baseline["nll"], math.log(256), tol=1e-9)
    assert close(baseline["perplexity"], 256.0, tol=1e-12)

    interval = bootstrap_ci([0.5] * 10, n_boot=100, seed=0)
    assert close(interval["low"], 0.5, tol=1e-12)
    assert close(interval["high"], 0.5, tol=1e-12)

    result = evaluate_nll(UniformModel(), torch.tensor([0, 1, 2, 3, 0]))
    assert result["tokens"] == 4, result["tokens"]
    assert close(result["nll"], math.log(4), tol=1e-6)
    assert close(result["perplexity"], 4.0, tol=1e-6)

