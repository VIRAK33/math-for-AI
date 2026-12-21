import numpy as np
from .common import close
NAME = "S16  temperature changes the variance and the mean"

def sample(T, n=200_000, seed=0):
    rng = np.random.default_rng(seed)
    logits = np.array([2.0, 1.0, 0.0])
    z = logits / T
    p = np.exp(z - z.max()); p /= p.sum()
    return rng.choice(3, size=n, p=p)

def moments(T):
    logits = np.array([2.0, 1.0, 0.0])
    z = logits / T
    p = np.exp(z - z.max()); p /= p.sum()
    k = np.arange(3)
    mean = float(np.dot(k, p))
    var = float(np.dot(k * k, p) - mean * mean)
    return p, mean, var

def run():
    p1 = sample(1.0)
    p2 = sample(2.0)
    mean1, mean2 = p1.mean(), p2.mean()
    assert close(mean1, sample(1.0, seed=1).mean(), tol=0.02)
    v1, v2 = p1.var(), p2.var()
    assert v2 > v1, "higher T must raise the variance"

    # Analytic moments for the asymmetric ordered labels 0, 1, 2.
    p_t1, m1, a1 = moments(1.0)
    p_t2, m2, a2 = moments(2.0)
    assert np.allclose(p_t1, [0.66524096, 0.24472847, 0.09003057], atol=1e-8)
    assert np.allclose(p_t2, [0.50648039, 0.30719589, 0.18632372], atol=1e-8)
    assert close(m1, 0.42478961739555854, tol=1e-10)
    assert close(m2, 0.6798433321701935, tol=1e-10)
    assert close(a1, 0.4244045446892545, tol=1e-10)
    assert close(a2, 0.5903038223256165, tol=1e-10)
    assert close(a2 / a1, 1.3908989187611838, tol=1e-10)
    assert close(mean1, m1, tol=0.01)
    assert close(mean2, m2, tol=0.01)
    assert close(v1, a1, tol=0.01)
    assert close(v2, a2, tol=0.01)
    assert close(v2 / v1, a2 / a1, tol=0.02)
    assert mean2 > mean1 + 0.2, "ordered-label mean changes with T"
