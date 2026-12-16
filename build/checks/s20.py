import numpy as np
NAME = "S20  your Adam matches torch.optim.Adam"

def my_adam(w, grads, lr=1e-2, b1=0.9, b2=0.999, eps=1e-8):
    m = np.zeros_like(w); v = np.zeros_like(w); out = []
    for t, g in enumerate(grads, start=1):
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        mh = m / (1 - b1 ** t); vh = v / (1 - b2 ** t)
        w = w - lr * mh / (np.sqrt(vh) + eps)
        out.append(w.copy())
    return out

def run():
    g = [np.array([1.0]), np.array([0.5]), np.array([2.0])]
    mine = my_adam(np.array([0.0]), g)
    import torch
    p = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([p], lr=1e-2)
    ref = []
    for gg in g:
        p.grad = torch.tensor(gg, dtype=torch.float64)
        opt.step(); opt.zero_grad()
        ref.append(p.detach().numpy().copy())
    for a, b in zip(mine, ref):
        assert np.allclose(a, b, atol=1e-6), (a, b)
    single = my_adam(np.array([0.0]), [np.array([1.0])], lr=1.0)
    assert abs(single[0][0] - (-1.0)) < 1e-3, single
