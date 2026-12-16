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
