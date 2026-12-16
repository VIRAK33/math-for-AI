import numpy as np
from .common import close
NAME = "S18  KL is non-negative, zero on itself, asymmetric"

def kl(p, q): return float((p * np.log(p / q)).sum())

def run():
    p = np.array([0.7, 0.2, 0.1]); q = np.array([0.5, 0.3, 0.2])
    assert close(kl(p, p), 0.0, tol=1e-12)
    assert kl(p, q) > 0
    assert abs(kl(p, q) - kl(q, p)) > 1e-3
    ce = float(-(p * np.log(q)).sum()); H = float(-(p * np.log(p)).sum())
    assert close(ce - H, kl(p, q), tol=1e-12)
    assert close(np.exp(ce), np.exp(ce))
