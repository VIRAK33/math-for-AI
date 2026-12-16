import numpy as np
from .common import close_vec
NAME = "S10  backprop through two layers, gradcheck all"

rng = np.random.default_rng(0)
X = rng.normal(size=(4, 3)); Y = rng.normal(size=(4, 2))
W1 = rng.normal(size=(3, 5)) * 0.3; W2 = rng.normal(size=(5, 2)) * 0.3

def fwd(W1, W2):
    h = np.maximum(X @ W1, 0)
    out = h @ W2
    return out, h

def loss(W1, W2):
    out, _ = fwd(W1, W2)
    return float(((out - Y) ** 2).mean())

def grads(W1, W2):
    out, h = fwd(W1, W2)
    dout = 2 * (out - Y) / out.size
    gW2 = h.T @ dout
    dh = dout @ W2.T
    dh[h <= 0] = 0
    gW1 = X.T @ dh
    return gW1, gW2

def run():
    gW1, gW2 = grads(W1, W2)
    eps = 1e-6
    for W, g in ((W1, gW1), (W2, gW2)):
        num = np.zeros_like(W)
        for idx in np.ndindex(W.shape):
            old = W[idx]
            W[idx] = old + eps; a = loss(W1, W2)
            W[idx] = old - eps; b = loss(W1, W2)
            W[idx] = old
            num[idx] = (a - b) / (2 * eps)
        assert close_vec(g, num, tol=1e-5), np.abs(g - num).max()
