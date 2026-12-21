import numpy as np

NAME = "S05  LoRA: dW = BA has rank r"


def run():
    # Zero initialisation: dW = BA is identically zero, of rank 0, so the
    # adapter leaves the base model unchanged at step 0.
    d, r = 64, 4
    A = np.random.default_rng(0).normal(size=(r, d))
    B = np.zeros((d, r))
    dW = B @ A
    assert np.allclose(dW, 0), "B=0 must give zero update at init"
    assert np.linalg.matrix_rank(dW) == 0, "zero-init update must have rank 0"

    # After B is randomised generically, rank(BA) = min(rank(B), rank(A)) = r.
    B = np.random.default_rng(1).normal(size=(d, r))
    dW = B @ A
    assert np.linalg.matrix_rank(B) == r and np.linalg.matrix_rank(A) == r
    assert np.linalg.matrix_rank(dW) == r
    assert np.linalg.matrix_rank(dW) == min(
        np.linalg.matrix_rank(B), np.linalg.matrix_rank(A)
    )
    s = np.linalg.svd(dW, compute_uv=False)
    assert int(np.sum(s > 1e-8)) == r, "dW has exactly r positive singular values"

    # Parameter arithmetic: 2*d*r trainable scalars versus d*d frozen entries.
    assert r * d + d * r == 2 * d * r == 512 and d * d == 4096
    assert abs(512 / 4096 - 0.125) < 1e-12

    # Worked example: 90% is squared Frobenius energy, not entrywise accuracy.
    W = np.array([[3.0, 0.0], [4.0, 5.0]])
    sW = np.linalg.svd(W, compute_uv=False)
    assert np.allclose(sW**2, [45.0, 5.0]), "eigenvalues of A^T A are sigma^2"
    assert abs(sW[0] ** 2 / np.sum(sW**2) - 0.9) < 1e-12
    u1 = np.array([1.0, 3.0]) / np.sqrt(10.0)
    v1 = np.array([1.0, 1.0]) / np.sqrt(2.0)
    W1 = sW[0] * np.outer(u1, v1)
    rel_err = np.linalg.norm(W - W1) / np.linalg.norm(W)
    assert abs(rel_err - np.sqrt(0.1)) < 1e-12, "rank-1 relative error is sqrt(1-0.9)"

    # Ranks agree for A^T A and A, but their column spaces need not.
    C = np.array([[0.0, 1.0], [0.0, 0.0]])
    CtC = C.T @ C
    assert np.allclose(CtC, np.diag([0.0, 1.0]))
    assert np.linalg.matrix_rank(CtC) == np.linalg.matrix_rank(C) == 1
    assert not np.allclose(C, CtC), "col(A) != col(A^T A) for this counterexample"
    # A zero singular value corresponds to a genuine nullspace direction.
    _, sC, Vt = np.linalg.svd(C)
    assert np.isclose(sC[-1], 0.0, atol=1e-12)
    assert np.allclose(C @ Vt[-1], 0.0, atol=1e-12)

    # PCA on the listed points: exactly collinear, so the second eigenvalue is 0.
    X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    Xc = X - X.mean(axis=0)
    cov = Xc.T @ Xc / len(X)
    assert np.allclose(cov, [[1.25, 1.25], [1.25, 1.25]])
    assert np.allclose(np.linalg.eigvalsh(cov), [0.0, 2.5], atol=1e-12)
