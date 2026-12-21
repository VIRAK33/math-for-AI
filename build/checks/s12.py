from collections import Counter
import math
from .common import close
NAME = "S12  token frequencies sum to one + variance corrections"

def run():
    text = "the cat sat on the mat the end"
    c = Counter(text.split())
    n = sum(c.values())
    p = {k: v / n for k, v in c.items()}
    assert close(sum(p.values()), 1.0, tol=1e-12)
    mean = sum(len(k) * v for k, v in p.items())
    var = sum((len(k) - mean) ** 2 * v for k, v in p.items())
    assert mean > 0 and var >= 0
    assert close(n, 8)

    # Uniform[0, 1]: E[X] = 1/2, E[X^2] = 1/3, so Var(X) = 1/12.
    # This is neither a lower bound (Var = 0 for a point mass at 1/2) nor an
    # upper bound (Var = 1/4 for Bernoulli(1/2) on {0, 1}).
    ex, ex2 = 0.5, 1.0 / 3.0
    var_u = ex2 - ex**2
    assert close(var_u, 1.0 / 12.0, tol=1e-12)
    point_mass_var = 0.25 - 0.5**2
    bern_half_var = 0.5 * 0.5
    assert close(point_mass_var, 0.0, tol=1e-12)
    assert close(bern_half_var, 0.25, tol=1e-12)
    assert 0.0 < var_u < 0.25
    assert not close(var_u, 0.0, tol=1e-3)
    assert not close(var_u, 0.25, tol=1e-3)

    # Affine variance: Var(2X - 1) = 4 Var(X) = 1/3 for X ~ Uniform[0, 1].
    y_mean = 2 * ex - 1
    y_var = 4 * ex2 - 4 * ex + 1
    assert close(y_mean, 0.0, tol=1e-12)
    assert close(y_var, 4 * var_u, tol=1e-12)
    assert close(y_var, 1.0 / 3.0, tol=1e-12)

    # Var(X + Y) = Var(X) + Var(Y) + 2Cov(X, Y); taking Y = X gives
    # Var(2X) = 4 Var(X) = 1/3, not Var(X) + Var(X) = 1/6.
    cov_xx = var_u
    var_sum = var_u + var_u + 2 * cov_xx
    assert close(var_sum, 4 * var_u, tol=1e-12)
    assert close(var_sum, 1.0 / 3.0, tol=1e-12)
    assert not close(var_sum, 2 * var_u, tol=1e-3)
    # Independent uniforms have Cov = 0, so the sum has variance 1/6.
    assert close(var_u + var_u, 1.0 / 6.0, tol=1e-12)

    # Sum of two independent fair dice: mean 7, variance 35/6.
    sums = [a + b for a in range(1, 7) for b in range(1, 7)]
    dice_mean = sum(sums) / len(sums)
    dice_var = sum((s - dice_mean)**2 for s in sums) / len(sums)
    assert close(dice_mean, 7.0, tol=1e-12)
    assert close(dice_var, 35.0 / 6.0, tol=1e-12)
    assert close(dice_var, 2 * (35.0 / 12.0), tol=1e-12)

    # 100 fair dice: exact enumeration of P(316 <= S <= 384) = 0.9567788727...
    dist = {0: 1}
    for _ in range(100):
        nxt = {}
        for s, count in dist.items():
            for face in range(1, 7):
                nxt[s + face] = nxt.get(s + face, 0) + count
        dist = nxt
    total = 6**100
    assert sum(dist.values()) == total
    prob = sum(cnt for s, cnt in dist.items() if 316 <= s <= 384) / total
    assert close(prob, 0.9567788726621351, tol=1e-12)
    assert close(prob, 0.956778, tol=1e-6)
    # Chebyshev alone guarantees only 1 - 1/2^2 = 0.75 within two SEs;
    # the normal approximation gives 2*Phi(2) - 1 = 0.9545.
    cheb = 1.0 - 1.0 / 2.0**2
    normal_two_sigma = math.erf(2.0 / math.sqrt(2.0))
    assert close(cheb, 0.75, tol=1e-12)
    assert close(normal_two_sigma, 0.9545, tol=1e-4)
    assert cheb < normal_two_sigma < prob
