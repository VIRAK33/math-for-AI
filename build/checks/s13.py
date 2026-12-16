import numpy as np
from .common import close
NAME = "S13  three distributions, mean and variance"

def run():
    rng = np.random.default_rng(0)
    b = rng.binomial(1, 0.3, size=100_000)
    assert close(b.mean(), 0.3, tol=0.005)
    assert close(b.var(), 0.21, tol=0.01)
    p = rng.poisson(4.0, size=100_000)
    assert close(p.mean(), 4.0, tol=0.05)
    assert close(p.var(), 4.0, tol=0.12)
    g = rng.normal(0.0, 2.0, size=100_000)
    assert close(g.var(), 4.0, tol=0.1)
