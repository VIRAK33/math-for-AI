import numpy as np
from .common import close_vec

NAME = "S23  softmax: naive nan, stable finite; log-sum-exp, finite differences, variance"


def naive(z):
    with np.errstate(over="ignore", invalid="ignore"):
        e = np.exp(z); return e / e.sum()


def stable(z):
    z = z - z.max(); e = np.exp(z); return e / e.sum()


def lse(z):
    m = np.max(z)
    return m + np.log(np.exp(z - m).sum())


def central_cube(w, h, dtype):
    w, h = dtype(w), dtype(h)
    return ((w + h) ** dtype(3) - (w - h) ** dtype(3)) / (dtype(2) * h)


def run():
    z = np.array([1000.0, 1001.0])
    assert np.isnan(naive(z)).any()
    out = stable(z)
    assert close_vec(out, [0.2689, 0.7311], tol=1e-3)

    # Log-sum-exp is finite for finite logits only; validate or mask non-finite inputs.
    z3 = np.array([1000.0, 1001.0, 999.0])
    assert abs(lse(z3) - 1001.4076059644) < 1e-9
    with np.errstate(over="ignore", invalid="ignore"):
        assert np.isinf(np.log(np.exp(z3).sum()))
        assert np.isnan(lse(np.array([0.0, np.inf])))
        assert np.isnan(lse(np.array([0.0, np.nan])))
        assert np.isnan(lse(np.array([-np.inf, -np.inf])))

    # Central differences: error h^2|f'''|/6 + eps_f/h, minimised at h* ~ (6 eps_f/|f'''|)^(1/3).
    u64 = np.finfo(np.float64).eps / 2
    u32 = np.finfo(np.float32).eps / 2
    assert abs((u64 * 8) ** (1 / 3) - 9.6e-6) < 1e-7
    assert abs((float(u32) * 8) ** (1 / 3) - 7.8e-3) < 1e-4
    err64 = abs(float(central_cube(2.0, 1e-5, np.float64)) - 12.0)
    assert abs(err64 - 2.12e-10) < 1e-12
    err64_bad = abs(float(central_cube(2.0, 1e-8, np.float64)) - 12.0)
    assert abs(err64_bad - 1.17e-7) < 1e-9
    assert abs(float(np.spacing(np.float32(2.0))) - 2.38e-7) < 1e-9
    for h in (1e-9, 1e-12):
        h32 = np.float32(h)
        assert np.float32(2.0) + h32 == np.float32(2.0)
        assert np.float32(2.0) - h32 == np.float32(2.0)
        assert central_cube(2.0, h, np.float32) == 0.0
    err32_best = abs(float(central_cube(2.0, 1e-2, np.float32)) - 12.0)
    assert abs(err32_best - 8.39e-5) < 1e-6

    # E[X^2] - mu^2 fails even in float64; centred two-pass stays exact.
    for dtype, M, naive_value in ((np.float32, 1e4, -8.0), (np.float64, 1e8, 2.0)):
        x = dtype(M) + np.arange(1, 5, dtype=dtype)
        mu = x.mean()
        naive_var = np.mean(x * x) - mu * mu
        two_pass = np.mean((x - mu) ** 2)
        assert abs(float(naive_var) - naive_value) < 1e-6, (dtype, naive_var)
        assert abs(float(two_pass) - 1.25) < 1e-6, (dtype, two_pass)
