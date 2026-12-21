import numpy as np

NAME = "S06  scaled dot-product attention vs torch"


def attention(q, k, v, mask=None):
    d = q.shape[-1]
    s = q @ np.swapaxes(k, -1, -2) / np.sqrt(d)
    s = s - s.max(axis=-1, keepdims=True)
    e = np.exp(s)
    p = e / e.sum(axis=-1, keepdims=True)
    return p @ v


def _softmax(x):
    x = np.asarray(x, dtype=float)
    e = np.exp(x - x.max())
    return e / e.sum()


def run():
    # 1. Attention matches torch (when available) and the 1/sqrt(d) scaling gives unit spread.
    rng = np.random.default_rng(0)
    q, k, v = (rng.normal(size=(2, 4, 8, 16)) for _ in range(3))
    ours = attention(q, k, v)
    try:
        import torch
        import torch.nn.functional as F
        ref = F.scaled_dot_product_attention(
            *[torch.tensor(t, dtype=torch.float64) for t in (q, k, v)]).numpy()
    except ImportError:
        ref = None
    if ref is not None:
        assert np.abs(ours - ref).max() < 1e-6, np.abs(ours - ref).max()
    scaled = q @ np.swapaxes(k, -1, -2) / np.sqrt(16)
    unscaled = q @ np.swapaxes(k, -1, -2)
    assert unscaled.var() > 10 * scaled.var()

    # i.i.d. zero-mean unit-variance coordinates: Var(q.k) = d, Var(q.k/sqrt(d)) = 1.
    draw_rng = np.random.default_rng(6)
    d = 16
    a = draw_rng.normal(size=(200_000, d))
    b = draw_rng.normal(size=(200_000, d))
    dots = (a * b).sum(axis=1)
    assert abs(dots.var() - d) < 0.15, dots.var()
    assert abs((dots / np.sqrt(d)).var() - 1.0) < 0.01, (dots / np.sqrt(d)).var()

    # 2. Contrastive worked example at tau = 0.1 with positives c_+ = 0.8 and 0.5.
    tau = 0.1
    p_easy = _softmax(np.array([0.8, 0.3, -0.2]) / tau)
    p_hard = _softmax(np.array([0.5, 0.3, -0.2]) / tau)
    loss_easy = -np.log(p_easy[0])
    loss_hard = -np.log(p_hard[0])
    assert abs(p_easy[0] - 0.993262) < 1e-6, p_easy[0]
    assert abs(loss_easy - 0.006760) < 1e-6, loss_easy
    assert abs(p_hard[0] - 0.880090) < 1e-6, p_hard[0]
    assert abs(loss_hard - 0.127731) < 1e-6, loss_hard
    assert abs(loss_hard / loss_easy - 18.894) < 0.01, loss_hard / loss_easy
    grad_easy = (p_easy[0] - 1.0) / tau
    grad_hard = (p_hard[0] - 1.0) / tau
    assert abs(abs(grad_easy) - 0.067376) < 1e-6, grad_easy
    assert abs(abs(grad_hard) - 1.199098) < 1e-6, grad_hard
    assert abs(abs(grad_hard / grad_easy) - 17.797) < 0.01, grad_hard / grad_easy
    # dL/dc_i = (p_i - y_i)/tau sums to zero for one-hot y = (1, 0, 0).
    for p in (p_easy, p_hard):
        assert abs(((p - np.array([1.0, 0.0, 0.0])) / tau).sum()) < 1e-12

    # 3. Multi-head parameter convention: 4 d^2 weights, plus 4 d biases when all four maps have biases.
    d, h, t = 512, 8, 128
    dh = d // h
    assert h * dh == d
    assert 2 * h * t * t * dh == 16_777_216
    assert 4 * d * d == 1_048_576
    assert 4 * d * d + 4 * d == 1_050_624
