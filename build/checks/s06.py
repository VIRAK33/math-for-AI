import numpy as np
NAME = "S06  scaled dot-product attention vs torch"

def attention(q, k, v, mask=None):
    d = q.shape[-1]
    s = q @ np.swapaxes(k, -1, -2) / np.sqrt(d)
    s = s - s.max(axis=-1, keepdims=True)
    e = np.exp(s); p = e / e.sum(axis=-1, keepdims=True)
    return p @ v

def run():
    rng = np.random.default_rng(0)
    q, k, v = (rng.normal(size=(2, 4, 8, 16)) for _ in range(3))
    ours = attention(q, k, v)
    try:
        import torch, torch.nn.functional as F
        ref = F.scaled_dot_product_attention(
            *[torch.tensor(t, dtype=torch.float64) for t in (q, k, v)]).numpy()
    except ImportError:
        ref = None
    if ref is not None:
        assert np.abs(ours - ref).max() < 1e-6, np.abs(ours - ref).max()
    scaled = q @ np.swapaxes(k, -1, -2) / np.sqrt(16)
    unscaled = q @ np.swapaxes(k, -1, -2)
    assert unscaled.var() > 10 * scaled.var()
