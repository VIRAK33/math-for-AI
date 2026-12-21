import numpy as np
from .common import close
NAME = "S13  three distributions, mean and variance"

def run():
    rng = np.random.default_rng(0)
    b = rng.binomial(1, 0.3, size=100_000)
    assert close(b.mean(), 0.3, tol=0.005)
    assert close(b.var(), 0.21, tol=0.01)
    p = rng.poisson(4.0, size=100_000)
    assert close(p.mean(), 4.0, tol=0.05)
    assert close(p.var(), 4.0, tol=0.12)
    g = rng.normal(0.0, 2.0, size=100_000)
    assert close(g.var(), 4.0, tol=0.1)

    # Lesson 13 backports: five-trial Bernoulli example and categorical counts (5, 3, 2).
    ell_06 = 3 * np.log(0.6) + 2 * np.log(0.4)
    ell_05 = 5 * np.log(0.5)
    assert close(ell_06, -3.3650583, tol=1e-6), ell_06
    assert close(ell_06, -3.365, tol=1e-3) and not close(ell_06, -3.366, tol=5e-4)
    assert close(ell_05, -3.4657359, tol=1e-6), ell_05
    assert close(ell_06 - ell_05, 0.1006776, tol=1e-6)
    assert close(0.6**3 * 0.4**2, 0.03456, tol=1e-12)
    assert close(-ell_06 / 5, 0.6730117, tol=1e-6)

    counts = np.array([5.0, 3.0, 2.0])
    q = counts / counts.sum()
    entropy = float(-(q * np.log(q)).sum())
    total_nll = float(-(counts * np.log(q)).sum())
    likelihood = float(np.prod(q**counts))
    assert close(entropy, 1.0296530, tol=1e-6), entropy
    assert close(total_nll / counts.sum(), entropy, tol=1e-12)
    assert close(total_nll, 10.296530, tol=1e-5), total_nll
    assert close(likelihood, 3.375e-5, tol=1e-12), likelihood

    # Uniform[0, theta] with n = 3, theta = 0.9: boundary MLE, NLL log(theta), downward bias.
    theta, n = 0.9, 3
    assert close(np.log(theta), -0.1053605, tol=1e-6)
    e_theta_hat = n / (n + 1) * theta
    assert close(e_theta_hat, 0.675, tol=1e-12) and e_theta_hat < theta

    # Gaussian data (2, 4, 4, 6): learned variance optimum S/n = 2; inflation past it raises NLL.
    y = np.array([2.0, 4.0, 4.0, 6.0])
    sse = float(((y - y.mean()) ** 2).sum())
    assert close(y.mean(), 4.0, tol=1e-12) and close(sse, 8.0, tol=1e-12)

    def nll_example(v, s=sse, m=len(y)):
        return 0.5 * np.log(2 * np.pi * v) + (s / m) / (2 * v)

    vhat = sse / len(y)
    assert close(vhat, 2.0, tol=1e-12)
    assert close(nll_example(2.0), 1.765512, tol=1e-6)
    assert close(nll_example(4.0), 1.862086, tol=1e-6)
    assert nll_example(vhat) < nll_example(4.0)
    assert nll_example(1e-6) > 1e5
    assert close(nll_example(1e3), 0.5 * np.log(2 * np.pi * 1e3) + 1e-3, tol=1e-9)
    # Only zero residuals make the v -> 0+ limit unbounded below.
    assert 0.5 * np.log(2 * np.pi * 1e-9) < -5
