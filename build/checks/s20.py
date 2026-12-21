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

    # Epsilon is outside the root: the first step is eta*|g|/(|g|+eps), not exactly eta.
    assert np.isclose(single[0][0], -1.0 / (1.0 + 1e-8), rtol=1e-12), single
    assert single[0][0] > -1.0, single
    one_step = my_adam(np.array([0.0]), [np.array([2.0])], lr=0.1, eps=1e-8)
    assert np.isclose(-one_step[0][0], 0.1 * 2.0 / (2.0 + 1e-8), atol=1e-15)
    assert -one_step[0][0] < 0.1

    # A large eps and a drifting gradient make epsilon placement and bias correction observable
    # against PyTorch in the same three-step comparison.
    drift = [np.array([1.0]), np.array([0.5]), np.array([2.0]), np.array([0.0])]
    mine_eps = my_adam(np.array([0.0]), drift, lr=0.1, eps=0.1)
    p = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([p], lr=0.1, eps=0.1)
    ref_eps = []
    for gg in drift:
        p.grad = torch.tensor(gg, dtype=torch.float64)
        opt.step(); opt.zero_grad()
        ref_eps.append(p.detach().numpy().copy())
    for a, b in zip(mine_eps, ref_eps):
        assert np.allclose(a, b, atol=1e-8), (a, b)

    # Bias correction: for a constant gradient the uncorrected ratio is
    # (1 - b1^t)/sqrt(1 - b2^t); it is 3.162 at t=1 and peaks at 6.569 at t=12.
    b1, b2 = 0.9, 0.999
    ts = np.arange(1, 50)
    uncorrected = (1 - b1 ** ts) / np.sqrt(1 - b2 ** ts)
    assert np.isclose(uncorrected[0], 3.1622776601683795, atol=1e-10), uncorrected[0]
    assert np.isclose(uncorrected[1], 4.249591688004579, atol=1e-10), uncorrected[1]
    assert ts[np.argmax(uncorrected)] == 12, ts[np.argmax(uncorrected)]
    assert np.isclose(uncorrected.max(), 6.56852025246924, atol=1e-9), uncorrected.max()
    m = v = 0.0
    for t in ts:
        m = b1 * m + (1 - b1) * 1.0
        v = b2 * v + (1 - b2) * 1.0
        mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)
        assert np.isclose(mh / np.sqrt(vh), 1.0, atol=1e-12)

    # A 0.1*eta first step arises only from correcting v but not m; correcting neither gives
    # 3.162*eta, so missing bias correction makes early steps too large, not too small.
    m_raw, v_raw = 0.1 * 2.0, 0.001 * 4.0
    v_hat = v_raw / (1 - b2)
    assert np.isclose(m_raw / np.sqrt(v_hat), 0.1, atol=1e-12)
    assert np.isclose(m_raw / np.sqrt(v_raw), 3.1622776601683795, atol=1e-10)
    assert np.isclose(
        -my_adam(np.array([0.0]), [np.array([2.0])], lr=0.1, eps=0.0)[0][0],
        0.1, atol=1e-12)

    # For a time-varying gradient the correction is normalisation, not exact debiasing:
    # gradients 1, 3 give a corrected t=2 ratio of 0.918, not sign(g)=1.
    m2 = b1 * 0.1 + 0.1 * 3.0
    v2 = b2 * 0.001 + 0.001 * 9.0
    ratio_tv = (m2 / (1 - b1 ** 2)) / np.sqrt(v2 / (1 - b2 ** 2))
    assert np.isclose(ratio_tv, 0.9177811189802988, atol=1e-10), ratio_tv
    assert abs(ratio_tv - 1.0) > 1e-2

    # 7B memory ledger in decimal GB: one bf16 tensor is 14 GB, one fp32 tensor 28 GB.
    bf16 = 7e9 * 2 / 1e9
    fp32 = 7e9 * 4 / 1e9
    assert np.isclose(bf16, 14.0) and np.isclose(fp32, 28.0)
    assert np.isclose(2 * bf16, 28.0)              # m + v (optimiser state)
    assert np.isclose(3 * bf16, 42.0)              # gradient + m + v, or params + m + v
    assert np.isclose(4 * bf16, 56.0)              # params + grads + m + v
    assert np.isclose(2 * bf16 + 3 * fp32, 112.0)  # bf16 params/grads + fp32 master/moments

    # AdamW decoupled decay at eta*lambda = 0.001: half-life 692.8 steps.
    eta_lam = 0.1 * 0.01
    assert np.isclose(eta_lam, 0.001)
    assert np.isclose(np.log(2) / (-np.log(1 - eta_lam)), 692.8005491785002, atol=1e-6)
    assert np.isclose((1 - eta_lam) ** 100000, 3.5385276883431275e-44, rtol=1e-6)
