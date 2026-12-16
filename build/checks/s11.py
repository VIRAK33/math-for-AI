import numpy as np
from .common import close
NAME = "S11  softmax + cross-entropy: grad = p - y"

def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()

def run():
    z = np.array([2.0, 1.0, 0.1]); y = 0
    p = softmax(z)
    g = p.copy(); g[y] -= 1
    assert close(g.sum(), 0.0, tol=1e-12)
    eps = 1e-6
    def L(zz): return -np.log(softmax(zz)[y])
    num = np.array([(L(z + eps * e) - L(z - eps * e)) / (2 * eps)
                    for e in np.eye(3)])
    assert np.abs(g - num).max() < 1e-6
