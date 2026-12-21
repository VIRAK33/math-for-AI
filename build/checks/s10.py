import numpy as np
from .common import close, close_vec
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

def step(W1, W2, x, y):
    h = W1 @ x
    a = np.maximum(h, 0.0)
    yhat = float(W2 @ a)
    L = 0.5 * (yhat - y) ** 2
    d2 = yhat - y
    gW2 = d2 * a
    dh = (W2 * d2) * (h > 0)
    gW1 = np.outer(dh, x)
    return h, a, yhat, L, gW1, gW2

def run():
    # Worked example: x=(1,1), y=5, eta=0.01, then the eta=1 exercise.
    W1e = np.array([[2.0, -1.0], [1.0, 1.0]])
    W2e = np.array([1.0, 1.0])
    xe = np.array([1.0, 1.0])
    h, a, yhat, L, gW1e, gW2e = step(W1e, W2e, xe, 5.0)
    assert close_vec(h, [1.0, 2.0]) and close_vec(a, [1.0, 2.0])
    assert close(yhat, 3.0) and close(L, 2.0)
    assert close_vec(gW2e, [-2.0, -4.0])
    assert close_vec(gW1e, [[-2.0, -2.0], [-2.0, -2.0]])
    W1p = W1e - 0.01 * gW1e
    W2p = W2e - 0.01 * gW2e
    assert close_vec(W1p, [[2.02, -0.98], [1.02, 1.02]])
    assert close_vec(W2p, [1.02, 1.04])
    hp = W1p @ xe
    assert close_vec(hp, [1.04, 2.04])
    yhatp = float(W2p @ np.maximum(hp, 0.0))
    assert close(yhatp, 3.1824)
    assert close(0.5 * (yhatp - 5.0) ** 2, 1.65183488)

    W1x = W1e - 1.0 * gW1e
    W2x = W2e - 1.0 * gW2e
    assert close_vec(W1x, [[4.0, 1.0], [3.0, 3.0]])
    assert close_vec(W2x, [3.0, 5.0])
    hx = W1x @ xe
    assert close_vec(hx, [5.0, 6.0])
    yhatx = float(W2x @ np.maximum(hx, 0.0))
    assert close(yhatx, 45.0)
    assert close(0.5 * (yhatx - 5.0) ** 2, 800.0)

    # Exercise 1: W1=diag(1,2), x=(3,1), W2=(1,1), y=0.
    _, _, y1, _, gW1_1, gW2_1 = step(
        np.array([[1.0, 0.0], [0.0, 2.0]]), np.array([1.0, 1.0]),
        np.array([3.0, 1.0]), 0.0)
    assert close(y1, 5.0)
    assert close_vec(gW2_1, [15.0, 10.0])
    assert close_vec(gW1_1, [[15.0, 5.0], [15.0, 5.0]])

    # Softmax VJP: p * (delta - (delta . p) 1), checked against finite differences.
    z = np.array([0.7, -0.2, 1.1, 0.3])
    delta = np.array([0.4, -1.3, 0.8, 0.2])
    def softmax(v):
        e = np.exp(v - v.max())
        return e / e.sum()
    p = softmax(z)
    vjp = p * (delta - (delta @ p) * np.ones_like(p))
    eps = 1e-6
    num = np.zeros_like(z)
    for i in range(z.size):
        dz = np.zeros_like(z); dz[i] = eps
        num[i] = (delta @ softmax(z + dz) - delta @ softmax(z - dz)) / (2 * eps)
    assert close_vec(vjp, num, tol=1e-5)

    # Initialisation scale: variance and standard-deviation factors over ten layers.
    n = 512
    f_hi = n * 0.1 ** 2
    f_lo = n * 0.01 ** 2
    assert close(f_hi, 5.12) and close(f_lo, 0.0512)
    assert close(f_hi ** 10, 1.24e7, tol=3e-3, rel=True)
    assert close(np.sqrt(f_hi ** 10), 3518.0, tol=1.0)
    assert close(f_lo ** 10, 1.24e-13, tol=3e-3, rel=True)
    assert close(np.sqrt(f_lo ** 10), 3.52e-7, tol=2e-3, rel=True)
    assert close(f_hi / 2, 2.56) and close(f_lo / 2, 0.0256)
    assert close(np.sqrt(2.0 / n), 0.0625)
    assert close(0.5 - 1.0 / (2.0 * np.pi), 0.341, tol=1e-3)

    # General gradient check on a random batch.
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
