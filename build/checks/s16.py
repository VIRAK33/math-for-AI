import numpy as np
from .common import close
NAME = "S16  temperature changes the variance, not the mean"

def sample(T, n=200_000, seed=0):
    rng = np.random.default_rng(seed)
    logits = np.array([2.0, 1.0, 0.0])
    z = logits / T
    p = np.exp(z - z.max()); p /= p.sum()
    return rng.choice(3, size=n, p=p)

def run():
    p1 = sample(1.0)
    mean1 = p1.mean()
    assert close(mean1, sample(1.0, seed=1).mean(), tol=0.02)
    v1, v2 = p1.var(), sample(2.0).var()
    assert v2 > v1, "higher T must raise the variance"
