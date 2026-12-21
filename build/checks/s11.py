import numpy as np
from .common import close, close_vec
NAME = "S11  softmax + cross-entropy: grad = p - y"

def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()

def run():
    z = np.array([2.0, 1.0, 0.1]); y = 0
    p = softmax(z)
    g = p.copy(); g[y] -= 1
    assert close(g.sum(), 0.0, tol=1e-12)
    eps = 1e-6
    def L(zz): return -np.log(softmax(zz)[y])
    num = np.array([(L(z + eps * e) - L(z - eps * e)) / (2 * eps)
                    for e in np.eye(3)])
    assert np.abs(g - num).max() < 1e-6

    # Lesson 11 backports: sign, componentwise/norm bounds, softmax Jacobian.
    z0 = np.array([2.0, 1.0, 0.0]); y0 = np.array([1.0, 0.0, 0.0])
    p0 = softmax(z0); g0 = p0 - y0
    assert close_vec(p0, [0.66524096, 0.24472847, 0.09003057], tol=1e-7)
    assert close_vec(g0, [-0.33475904, 0.24472847, 0.09003057], tol=1e-7)
    assert np.all(np.abs(g0) < 1.0)
    assert np.linalg.norm(g0, 2) <= np.sqrt(2.0)
    assert close(np.linalg.norm(g0, 1), 2 * (1 - p0[0]), tol=1e-12)
    # The gradient points uphill; -delta_z is the descent direction.
    eta = 0.1
    L0 = -np.log(p0[0])
    Lp = -np.log(softmax(z0 + eta * g0)[0])
    Lm = -np.log(softmax(z0 - eta * g0)[0])
    assert close(L0, 0.407606, tol=1e-6)
    assert close(Lp, 0.425944, tol=1e-6) and close(Lm, 0.389928, tol=1e-6)
    assert Lp > L0 and Lm < L0

    # Softmax Jacobian J = diag(p) - pp^T and K > 2 squared error 2J(p - y).
    J = np.diag(p0) - np.outer(p0, p0)
    assert close_vec(J, J.T, tol=1e-12)
    assert np.abs(J @ np.ones(3)).max() < 1e-12
    assert np.linalg.matrix_rank(J, tol=1e-10) == 2
    pk = np.array([0.005, 0.005, 0.99]); yk = np.array([1.0, 0.0, 0.0])
    Jk = np.diag(pk) - np.outer(pk, pk)
    gse = 2 * Jk @ (pk - yk)
    assert close_vec(gse, [-0.0197015, -0.0097015, 0.029403], tol=1e-7)
    zk = np.log(pk); zk = zk - zk.max()
    def Lse(zz):
        pp = softmax(zz)
        return float(np.sum((pp - yk) ** 2))
    numse = np.array([(Lse(zk + eps * e) - Lse(zk - eps * e)) / (2 * eps)
                      for e in np.eye(3)])
    assert np.abs(numse - gse).max() < 1e-6

    # Squared-error normalisations at yhat - y = -1, n = 1.
    d = 2.0 - 3.0
    assert close(2 * d, -2.0, tol=1e-12)
    assert close(2 * d / 1.0, -2.0, tol=1e-12)
    assert close(d, -1.0, tol=1e-12)
    assert close(d / 1.0, -1.0, tol=1e-12)

    # L2 penalty: ||W||_F^2 = 50, W_kl = 1, lambda = 0.01.
    W = np.array([[1.0, 7.0], [0.0, 0.0]]); lam = 0.01
    grad = 2 * lam * W
    assert close(np.sum(W ** 2), 50.0, tol=1e-12)
    assert close(grad[0, 0], 0.02, tol=1e-12)
    assert close(grad[0, 1], 2 * lam * W[0, 1], tol=1e-12)
    assert close(np.linalg.norm(grad), 0.02 * np.sqrt(50), tol=1e-12)
    assert close(np.linalg.norm(grad), 0.141421, tol=1e-6)
    assert not close(grad[0, 0], np.linalg.norm(grad), tol=1e-3)

    # LayerNorm counterexample: x = (1, 2, 3), gamma = 1, beta = 0, delta_y = (1, 0, 0).
    x = np.array([1.0, 2.0, 3.0]); gamma = np.ones(3); beta = np.zeros(3)
    dy = np.array([1.0, 0.0, 0.0])
    mu = x.mean(); sigma = np.sqrt(((x - mu) ** 2).mean())
    xhat = (x - mu) / sigma; dxhat = dy * gamma
    grad_true = (dxhat - xhat * np.mean(dxhat * xhat) - np.mean(dxhat)) / sigma
    grad_short = (dxhat - np.mean(dxhat)) / sigma
    assert close_vec(grad_true, [0.204124, -0.408248, 0.204124], tol=1e-6)
    assert close_vec(grad_short, [0.816497, -0.408248, -0.408248], tol=1e-6)
    assert close(grad_true.sum(), 0.0, tol=1e-12)
    assert close(grad_short.sum(), 0.0, tol=1e-12)
    h = 1e-6
    def y1(xx):
        m = xx.mean(); s = np.sqrt(((xx - m) ** 2).mean())
        return float(gamma[0] * (xx[0] - m) / s + beta[0])
    fd = np.array([(y1(x + h * e) - y1(x - h * e)) / (2 * h) for e in np.eye(3)])
    assert close_vec(fd, grad_true, tol=1e-8)
    assert not close(fd[0], grad_short[0], tol=1e-3)

    # Batch identities: eta_mean = B eta_sum; iid mean/sum covariances Sigma/B and B Sigma.
    B = 4
    assert close(B * 1e-3, 4e-3, tol=1e-15) and not close(np.sqrt(2.0), 2.0, tol=1e-3)
    rng = np.random.default_rng(11)
    cov_g = np.array([[1.0, 0.3], [0.3, 4.0]])
    Lc = np.linalg.cholesky(cov_g)
    gs = rng.normal(size=(20000, B, 2)) @ Lc.T
    cov_mean = np.cov(gs.mean(axis=1), rowvar=False)
    cov_sum = np.cov(gs.sum(axis=1), rowvar=False)
    assert np.allclose(cov_mean, cov_g / B, rtol=0.03, atol=0.02)
    assert np.allclose(cov_sum, B * cov_g, rtol=0.03, atol=0.1)
