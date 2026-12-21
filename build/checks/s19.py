import math

NAME = "S19  gradient descent: converge, oscillate, diverge"


def run(lr, steps=60, w=2.0):
    for _ in range(steps):
        g = 2 * w
        w = w - lr * g
        if abs(w) > 1e12:
            return float("inf")
    return abs(w)


def shifted_error(lr, k):
    """Signed error w_k - 3 for f(w)=(w-3)^2, w_0=0."""
    return -3.0 * (1.0 - 2.0 * lr) ** k


def first_below(lr, tol):
    k = 0
    while abs(shifted_error(lr, k)) >= tol:
        k += 1
    return k


def iterates(lr, steps):
    w = 0.0
    out = [w]
    for _ in range(steps):
        w = w - lr * 2.0 * (w - 3.0)
        out.append(w)
    return out


def noise_stats(lr, mu, sigma2=1.0, batch=1):
    """Stationary variance and expected excess loss for SGD on mu*w^2/2."""
    sigma2_b = sigma2 / batch
    v = lr * sigma2_b / (mu * (2.0 - lr * mu))
    return v, 0.5 * mu * v


def local_change(lr, g, q):
    """Change in the local quadratic model, where q = g^T H g."""
    return -lr * g * g + 0.5 * lr * lr * q


def run_all():
    # Original S19 check, starting at w=2 for f(w)=w^2, g=2w.
    assert run(0.1) < 1e-3, run(0.1)
    assert run(1.0) > 1e-2, "eta=1 must not converge"
    assert run(1.1, steps=120) > 1e4, "eta=1.1 must diverge"

    # Stopping counts for f(w)=(w-3)^2, eta=0.1.
    e9, e10 = shifted_error(0.1, 9), shifted_error(0.1, 10)
    e20, e21 = shifted_error(0.1, 20), shifted_error(0.1, 21)
    assert abs(e9) > 0.4 > abs(e10)
    assert abs(e20) > 0.03 > abs(e21)
    assert first_below(0.1, 0.4) == 10
    assert first_below(0.1, 0.03) == 21
    assert math.isclose(abs(e9), 0.402653, abs_tol=5e-7)
    assert math.isclose(abs(e20), 0.034588, abs_tol=5e-7)

    # Divergence at eta=1.1: correct alternating iterates, finite w_50,
    # and binary64 overflow only near step 3888.
    ws = iterates(1.1, 50)
    expected = (0.0, 6.6, -1.32, 8.184, -3.2208, 10.46496, -5.957952)
    for k, value in enumerate(expected):
        assert math.isclose(ws[k], value, abs_tol=1e-10), (k, ws[k], value)
        assert math.isclose(
            ws[k] - 3.0, -3.0 * (-1.2) ** k, abs_tol=1e-10
        ), (k, ws[k])
    assert math.isclose(ws[50], -27298.3144500064, abs_tol=1e-6), ws[50]
    assert math.isfinite(ws[50])

    w, overflow_step = 0.0, None
    for k in range(1, 5000):
        w = 6.6 - 1.2 * w
        if not math.isfinite(w):
            overflow_step = k
            break
    assert overflow_step == 3888, overflow_step
    assert overflow_step > 50

    # Exact AR(1) stationary noise floor and its 1/B batch dependence.
    v1, loss1 = noise_stats(0.1, mu=1.0)
    assert math.isclose(v1, 1.0 / 19.0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(loss1, 1.0 / 38.0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(loss1, 0.1 / 4.0, rel_tol=0.0, abs_tol=2e-3)
    for lr, mu, sigma2, batch in [
        (0.1, 1.0, 1.0, 1),
        (0.25, 2.0, 3.0, 4),
        (0.05, 10.0, 2.0, 8),
    ]:
        v, loss = noise_stats(lr, mu, sigma2, batch)
        a = 1.0 - lr * mu
        sigma2_b = sigma2 / batch
        assert math.isclose(v, a * a * v + lr * lr * sigma2_b, abs_tol=1e-13)
        assert math.isclose(loss, 0.5 * mu * v, abs_tol=1e-13)
        assert not math.isclose(
            loss, lr * lr * sigma2_b / (2.0 * mu), rel_tol=1e-3
        )
    v8, loss8 = noise_stats(0.1, mu=1.0, batch=8)
    assert math.isclose(v1, 8.0 * v8, rel_tol=1e-12)
    assert math.isclose(loss1, 8.0 * loss8, rel_tol=1e-12)
    assert not math.isclose(math.sqrt(v1), 0.1, rel_tol=1e-3)

    # Quadratic stability interval 0 < eta < 2/L.
    L = 2.0
    for lr in (0.05, 0.2, 0.9):
        assert abs(1.0 - lr * L) < 1.0
    assert math.isclose(abs(1.0 - (2.0 / L) * L), 1.0, abs_tol=1e-12)
    assert abs(1.0 - 1.01 * (2.0 / L) * L) > 1.0

    # Local quadratic condition: q=g^T H g > 0 gives eta < 2||g||^2/q;
    # q <= 0 makes the model decrease for every eta > 0.
    g, q = 2.0, 3.0
    boundary = 2.0 * g * g / q
    assert local_change(0.9 * boundary, g, q) < 0.0
    assert math.isclose(local_change(boundary, g, q), 0.0, abs_tol=1e-12)
    assert local_change(1.1 * boundary, g, q) > 0.0
    for q in (0.0, -2.0):
        for lr in (1e-6, 1e-3, 0.1, 1.0, 10.0, 1e6):
            assert local_change(lr, g, q) < 0.0
