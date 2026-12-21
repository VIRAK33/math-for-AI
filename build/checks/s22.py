import numpy as np
from .common import close, close_vec

NAME = "S22  regularisation: spectral stopping, decay, L1/L2 sparsity, dropout, bias-variance"


def run():
    # Original check preserved: decay shrinks a seeded weight matrix; mask shape is unchanged.
    rng = np.random.default_rng(0)
    W = rng.normal(size=(10, 10))
    n0 = np.linalg.norm(W)
    for _ in range(20):
        W = W - 0.1 * 0.01 * W
    assert np.linalg.norm(W) < n0
    assert close(np.linalg.norm(W) / n0, 0.999 ** 20, tol=1e-12)
    mask = rng.random(W.shape) > 0.5
    assert mask.shape == W.shape

    # (1) Early stopping is a spectral filter, not exact ridge or a shrinking ball.
    s = np.array([9.0, 4.0, 1.0])
    eta, t = 0.05, 20
    f = 1.0 - (1.0 - eta * s) ** t
    assert close_vec(f, [0.99999358, 0.98847078, 0.64151408], tol=1e-8)
    assert close_vec(s / (s + 1.0), [0.9, 0.8, 0.5], tol=1e-12)
    implied = s * (1.0 - f) / f
    assert implied.max() / implied.min() > 1e3        # no single ridge lambda fits
    s_eq = np.full(3, 9.0)
    f_eq = 1.0 - (1.0 - eta * s_eq) ** t
    lam = s_eq[0] * (1.0 - f_eq[0]) / f_eq[0]
    assert close_vec(s_eq / (s_eq + lam), f_eq, tol=1e-12)  # exact if nonzero s_i equal
    w_hat = np.array([1.0, 2.0, 1.0])
    norms = [np.linalg.norm((1.0 - (1.0 - eta * s) ** k) * w_hat) for k in (1, 5, 20)]
    assert norms[0] < norms[1] < norms[2]             # iterates grow, never shrink to a ball

    # (2) Weight-decay convention: (lambda/2)w^2 vs lambda w^2; matching SGD is equivalent.
    w, g_data, lam, lr = 1.0, 2.0, 0.1, 0.1
    g_half = g_data + lam * w
    assert close(g_half, 2.1) and close(g_half / g_data, 1.05)
    assert close(w - lr * g_half, 0.79)
    assert close(w * (1.0 - lr * lam) - lr * g_data, 0.79)   # coupled = decoupled
    g_full = g_data + 2.0 * lam * w
    assert close(g_full, 2.2) and close(g_full / g_data, 1.1)
    assert close(w - lr * g_full, 0.78)
    assert close(w - lr * g_data - lr * 2.0 * lam * w, 0.78)

    # (3) L1: threshold lambda/2 for the unhalved objective, in an orthonormal/scalar design.
    b = np.array([2.0, -0.3, 0.3])
    lam = 0.8
    w_half = np.sign(b) * np.maximum(np.abs(b) - lam / 2.0, 0.0)
    w_lam = np.sign(b) * np.maximum(np.abs(b) - lam, 0.0)
    assert close_vec(w_half, [1.6, 0.0, 0.0], tol=1e-12)
    assert close_vec(w_lam, [1.2, 0.0, 0.0], tol=1e-12)
    J_unhalved = lambda v: np.sum((v - b) ** 2) + lam * np.sum(np.abs(v))
    J_halved = lambda v: 0.5 * np.sum((v - b) ** 2) + lam * np.sum(np.abs(v))
    assert J_unhalved(w_half) < J_unhalved(w_lam)
    assert J_halved(w_lam) < J_halved(w_half)
    assert close(J_unhalved(w_half), 1.62) and close(J_halved(w_lam), 1.37)

    # (4) L2 has no generic sparsity but can hit an exact zero in an orthogonal design.
    S = np.diag([9.0, 4.0, 1.0])
    b = np.array([2.0, 0.0, 0.3])
    w_l2 = np.linalg.solve(S + lam * np.eye(3), b)
    assert close_vec(w_l2, [2.0 / 9.8, 0.0, 0.3 / 1.8], tol=1e-12)
    assert w_l2[1] == 0.0                  # data gradient vanishes at that coordinate
    b = np.array([2.0, -0.3, 0.3])
    w_l2 = np.linalg.solve(S + lam * np.eye(3), b)
    assert np.all(w_l2 != 0.0)              # generic orthogonal signal: no sparsity

    # (5a) Ridge as lambda -> 0+ gives the minimum-norm pseudo-inverse: a tie-breaking prior.
    X = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    y = np.array([1.0, 1.0])
    w_pinv = np.linalg.pinv(X) @ y
    w_ridge = np.linalg.solve(X.T @ X + 1e-9 * np.eye(3), X.T @ y)
    assert close_vec(w_pinv, [0.5, 0.5, 1.0], tol=1e-10)
    assert close_vec(w_ridge, w_pinv, tol=1e-6)
    other = np.array([1.0, 0.0, 1.0])
    assert close_vec(X @ other, y, tol=1e-12)
    assert np.linalg.norm(w_pinv) < np.linalg.norm(other)

    # (5b) Dropout scaling preserves the first moment, not a nonlinear ensemble average.
    p = 0.5
    a = np.array([2.0, 3.0])
    masks = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]])
    assert close_vec((1.0 / (1.0 - p)) * masks.mean(axis=0) * a, a, tol=1e-12)
    h = np.tanh(0.4 + 0.35 * np.arange(8))
    v = 2.0 * np.ones(8)
    bits = ((np.arange(2 ** 8)[:, None] >> np.arange(8)) & 1).astype(float)
    kept = bits.sum(axis=1)
    probs = (1.0 - p) ** kept * p ** (8 - kept)
    vals = np.tanh(bits @ (h * v) / ((1.0 - p) * 8.0))
    exact = float(probs @ vals)
    full = float(np.tanh(h @ v / 8.0))
    assert close(full, 0.929243, tol=1e-6)
    assert close(exact, 0.876915, tol=1e-6)
    assert full - exact > 0.05

    # (5c) Bias-variance is exact for squared loss at fixed x, not for 0-1 loss.
    q, p_hat = 0.7, 0.6                    # independent Bernoulli y and randomized prediction F
    noise, bias2, var = q * (1.0 - q), (p_hat - q) ** 2, p_hat * (1.0 - p_hat)
    mse = q + p_hat - 2.0 * q * p_hat      # E[(y - F)^2]
    assert close(mse, noise + bias2 + var, tol=1e-12)
    miss = p_hat * (1.0 - q) + (1.0 - p_hat) * q   # E[1{y != F}]
    assert close(miss, 0.46, tol=1e-12)
    assert abs(miss - (min(q, 1.0 - q) + bias2 + var)) > 0.05
