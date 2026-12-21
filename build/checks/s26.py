import numpy as np
from .common import close
NAME = "S26  capstone contract: two levels, scorer, panel"

def score(text_len, fluency):
    return 0.3 * min(text_len / 200, 1.0) + 0.7 * fluency

def run():
    good = [score(180, 0.9), score(200, 0.85), score(170, 0.92)]
    bad = [score(180, 0.4), score(200, 0.35), score(170, 0.45)]
    assert all(g > b for g, b in zip(good, bad))
    def rank(x):
        return np.argsort(np.argsort(x))
    rho = np.corrcoef(rank(good + bad), rank([1, 1, 1, 0, 0, 0]))[0, 1]
    assert rho > 0.7, rho

    # Diagnostic errata: KL orientation for p=(0.5,0.5), q=(0.9,0.1).
    p = np.array([0.5, 0.5])
    q = np.array([0.9, 0.1])
    kl_pq = float(np.sum(p * np.log(p / q)))
    kl_qp = float(np.sum(q * np.log(q / p)))
    assert close(kl_pq, 0.510826, tol=1e-6)
    assert close(kl_pq, np.log(5.0 / 3.0), tol=1e-12)
    assert close(kl_qp, 0.368064, tol=1e-6)
    assert kl_pq > kl_qp

    # Adam bias correction: raw moments are low by 1-beta^t, so the
    # uncorrected update is too large by (1-beta1^t)/sqrt(1-beta2^t).
    b1, b2 = 0.9, 0.999
    assert close((1 - b1) / np.sqrt(1 - b2), 3.162, tol=1e-3)
    assert close((1 - b1**10) / np.sqrt(1 - b2**10), 6.528, tol=1e-3)
    assert close((1 - b1) / np.sqrt(1 - b2), 3.1622776602, tol=1e-9)

    # Largest stable step: |1-2*eta|<1; eta=1 is marginal with constant
    # amplitude, and the optimal step for this quadratic is eta*=1/2.
    L = 2.0
    for eta in (0.25, 0.5, 0.75):
        assert abs(1 - L * eta) < 1
    assert close(abs(1 - L * 1.0), 1.0)  # marginal: sign flips, same size
    assert abs(1 - L * 1.01) > 1
    assert close(1.0 / L, 0.5)

    # Reading map (prose, not numeric): W1 MML Ch. 2-3; W2 MML Ch. 4
    # (eigen/SVD) + Ch. 10 (PCA); W5 Stat 110 Ch. 7 joint distributions
    # (Lessons 14-15); W7 Boyd Ch. 1-5 convexity/duality background, with
    # Adam details in Lessons 19-20.
