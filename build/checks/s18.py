import numpy as np
from .common import close
NAME = "S18  entropy, KL and cross-entropy: signs, floors, Gaussian penalty"

def kl(p, q): return float((p * np.log(p / q)).sum())


def run():
    # --- existing KL properties: zero on itself, positive, asymmetric, CE = H + KL ---
    p = np.array([0.7, 0.2, 0.1]); q = np.array([0.5, 0.3, 0.2])
    assert close(kl(p, p), 0.0, tol=1e-12)
    assert kl(p, q) > 0
    assert abs(kl(p, q) - kl(q, p)) > 1e-3
    ce = float(-(p * np.log(q)).sum()); H = float(-(p * np.log(p)).sum())
    assert close(ce - H, kl(p, q), tol=1e-12)
    # Cross-entropy = entropy + KL, and perplexity = exp(cross-entropy).
    assert close(ce, H + kl(p, q), tol=1e-12)
    assert close(np.exp(ce), np.exp(H + kl(p, q)), tol=1e-12)

    # --- binary entropy: H(0.3) = 0.610864, H(0.4) = 0.673012; H(0.25) = 0.562335 ---
    def Hb(x): return float(-x * np.log(x) - (1 - x) * np.log(1 - x))
    assert close(Hb(0.3), 0.610864, tol=1e-6), Hb(0.3)
    assert close(Hb(0.4), 0.673012, tol=1e-6), Hb(0.4)
    assert close(Hb(0.25), 0.562335, tol=1e-6), Hb(0.25)
    assert close(Hb(0.3) / np.log(2), 0.881291, tol=1e-6)

    # --- Lesson 15 spam table, normalized counts (free, spam) = (21, 4, 9, 66)/100 ---
    counts = np.array([21.0, 4.0, 9.0, 66.0])
    assert counts.sum() == 100.0
    P = (counts / counts.sum()).reshape(2, 2)  # rows: free / not free; cols: spam / ham
    p_free, p_spam = P.sum(axis=1), P.sum(axis=0)
    assert close(p_free[0], 0.25) and close(p_spam[0], 0.30)
    mi = float((P * np.log(P / (p_free[:, None] * p_spam[None, :]))).sum())
    assert close(mi, 0.225753, tol=1e-6), mi
    assert close(mi / np.log(2), 0.325693, tol=1e-6)
    # Bound: MI <= min(H(free), H(spam)) = min(0.562335, 0.610864) = 0.562335.
    H_free, H_spam = Hb(0.25), Hb(0.30)
    bound = min(H_free, H_spam)
    assert close(bound, 0.562335, tol=1e-6)
    assert 0 < mi <= bound + 1e-12
    # Equivalent decomposition: I = H(spam) - H(spam | free).
    H_cond = float(-(P * np.log(P / p_free[:, None])).sum())
    assert close(H_spam - H_cond, mi, tol=1e-12)
    assert close(H_cond, 0.385111, tol=1e-6)

    # --- KL summands can be negative: p=(.5,.5), q=(.6,.4) ---
    p2 = np.array([0.5, 0.5]); q2 = np.array([0.6, 0.4])
    terms = p2 * np.log(p2 / q2)
    assert close(terms[0], -0.091161, tol=1e-6), terms
    assert close(terms[1], 0.111572, tol=1e-6), terms
    assert terms[0] < 0 < terms[1]
    assert close(terms.sum(), 0.020411, tol=1e-6)
    assert close(kl(p2, q2), 0.020411, tol=1e-6)
    assert kl(p2, q2) > 0  # Gibbs: the sum, not each term, is non-negative.
    # The v1 worked pair p=(.5,.5), q=(.9,.1): KL=0.510826, reverse=0.368064.
    q3 = np.array([0.9, 0.1])
    assert close(kl(p2, q3), 0.510826, tol=1e-6)
    assert close(kl(q3, p2), 0.368064, tol=1e-6)
    assert close(np.log(2), 0.693147, tol=1e-6)

    # --- cross-entropy = entropy + KL; perplexity = exp(cross-entropy) ---
    H2 = float(-(p2 * np.log(p2)).sum())
    ce3 = float(-(p2 * np.log(q3)).sum())
    assert close(ce3, 1.203973, tol=1e-6)
    assert close(ce3, H2 + kl(p2, q3), tol=1e-12)
    assert close(np.exp(ce3), 3.333333, tol=1e-5), np.exp(ce3)
    ce_rev = float(-(q3 * np.log(p2)).sum())
    H_q3 = float(-(q3 * np.log(q3)).sum())
    assert close(ce_rev, H_q3 + kl(q3, p2), tol=1e-12)
    assert close(ce_rev, np.log(2), tol=1e-12)  # q=(0.9,0.1) scored by the uniform p.
    assert close(np.exp(ce_rev), 2.0, tol=1e-12)
    # Perplexity conversion from the lesson: a loss of 2.30 nats/token gives PPL = e^2.30 = 9.974.
    assert close(np.exp(2.30), 9.974182, tol=1e-5)
    # Perplexity of a uniform model over V=50,000 tokens is V.
    V = 50000
    H_unif = float(np.log(V))
    assert close(H_unif, 10.819778, tol=1e-5)
    assert close(np.exp(H_unif), V, tol=1e-8)
    # A perfect model has perplexity 1.
    onehot = np.array([1.0, 0.0])
    ce_perfect = float(-(onehot[onehot > 0] * np.log(onehot[onehot > 0])).sum())
    assert close(ce_perfect, 0.0, tol=1e-12)
    assert close(np.exp(ce_perfect), 1.0, tol=1e-12)

    # --- Gaussian KL: general formula penalises variance, minimum at sigma=1 ---
    def kl_gauss(mu, sigma):
        return 0.5 * (mu ** 2 + sigma ** 2 - 1 - np.log(sigma ** 2))
    mu = 2.0
    assert close(kl_gauss(mu, 1.0), mu ** 2 / 2, tol=1e-12)
    assert close(kl_gauss(0.5, 1.0), 0.125, tol=1e-12)
    # At fixed mu, sigma=1 is the unique minimiser of the variance term.
    for s in (0.25, 0.5, 0.8, 1.2, 1.5, 2.0):
        assert kl_gauss(mu, s) > kl_gauss(mu, 1.0), s
    sigmas = np.linspace(0.05, 4.0, 20001)
    vals = kl_gauss(mu, sigmas)
    assert close(sigmas[vals.argmin()], 1.0, tol=1e-3)
    # First-order condition d/dsigma (sigma^2 - 1 - log sigma^2)/2 = sigma - 1/sigma.
    assert close(1.0 - 1.0 / 1.0, 0.0, tol=1e-12)
    # Large variance is penalised like small variance (asymmetry between sigma and 1/sigma).
    assert kl_gauss(mu, 2.0) > kl_gauss(mu, 1.0)
    assert kl_gauss(mu, 0.5) > kl_gauss(mu, 1.0)
