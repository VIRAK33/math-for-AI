import numpy as np
from .common import close
NAME = "S17  cross-entropy: counting == gradient descent"

def run():
    counts = np.array([5.0, 3.0, 2.0])
    p = counts / counts.sum()
    ce_count = float(-(np.log(p) * p).sum())
    logits = np.zeros(3)
    lr = 0.5
    for _ in range(4000):
        z = logits - logits.max()
        q = np.exp(z); q /= q.sum()
        logits -= lr * (q - p)
    ce_gd = float(-(np.log(q) * p).sum())
    assert close(ce_count, ce_gd, tol=5e-4), (ce_count, ce_gd)
    assert close(np.log(65), 4.1744, tol=1e-3)

    # Two label-smoothing conventions must not be mixed: inclusive and exclusive targets.
    eps = 0.1
    for K, ref_inc, ref_exc in ((5, 0.389673, 0.463712), (10, 0.500288, 0.544805)):
        q_inc = np.full(K, eps / K)
        q_inc[0] += 1 - eps
        q_exc = np.full(K, eps / (K - 1))
        q_exc[0] = 1 - eps
        h_inc = float(-(q_inc * np.log(q_inc)).sum())
        h_exc = float(-(q_exc * np.log(q_exc)).sum())
        assert close(h_inc, ref_inc, tol=5e-6), (K, "inclusive", h_inc)
        assert close(h_exc, ref_exc, tol=5e-6), (K, "exclusive", h_exc)
