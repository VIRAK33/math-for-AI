import numpy as np
from .common import close_vec
NAME = "S23  softmax: naive nan, stable finite"

def naive(z):
    with np.errstate(over="ignore", invalid="ignore"):
        e = np.exp(z); return e / e.sum()

def stable(z):
    z = z - z.max(); e = np.exp(z); return e / e.sum()

def run():
    z = np.array([1000.0, 1001.0])
    assert np.isnan(naive(z)).any()
    out = stable(z)
    assert close_vec(out, [0.2689, 0.7311], tol=1e-3)
