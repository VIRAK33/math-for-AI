import numpy as np
from .common import close
NAME = "S04  power iteration on [[2,1],[1,2]]"

def power(A, iters=20, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=A.shape[0])
    for _ in range(iters):
        v = A @ v
        v /= np.linalg.norm(v)
    lam = float(v @ A @ v)
    return lam, v

def run():
    A = np.array([[2., 1.], [1., 2.]])
    lam, v = power(A)
    assert close(lam, 3.0, tol=1e-3), lam
    target = np.array([1, 1]) / np.sqrt(2)
    assert min(np.linalg.norm(v - target), np.linalg.norm(v + target)) < 1e-3
