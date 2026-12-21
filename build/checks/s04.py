import numpy as np
from .common import close, close_vec
NAME = "S04  power iteration on [[2,1],[1,2]]"

def power(A, iters=20, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=A.shape[0])
    for _ in range(iters):
        v = A @ v
        v /= np.linalg.norm(v)
    lam = float(v @ A @ v)
    return lam, v

def power_iterates(A, u0, steps):
    """Unit iterates u_0, ..., u_steps of u_{k+1} = A u_k / ||A u_k||."""
    v = np.asarray(u0, float)
    v = v / np.linalg.norm(v)
    out = [v.copy()]
    for _ in range(steps):
        v = A @ v
        v = v / np.linalg.norm(v)
        out.append(v.copy())
    return np.array(out)

def run():
    A = np.array([[2., 1.], [1., 2.]])
    lam, v = power(A)
    assert close(lam, 3.0, tol=1e-3), lam
    target = np.array([1, 1]) / np.sqrt(2)
    assert min(np.linalg.norm(v - target), np.linalg.norm(v + target)) < 1e-3

    # Verified iterates from u_0 = (1, 0): u_2..u_5 replace the wrong v1 values.
    expected = np.array([
        [1.0, 0.0],
        [0.8944271909999159, 0.4472135954999579],
        [0.7808688094430303, 0.6246950475544242],
        [0.7327934916262993, 0.6804510993672778],
        [0.7157819483772108, 0.6983238520753277],
        [0.7100106736147771, 0.7041909139949838],
    ])
    got = power_iterates(A, [1.0, 0.0], 5)
    assert close_vec(got, expected, tol=1e-12), got
    for k in range(1, 6):
        w = np.array([3.0**k + 1.0, 3.0**k - 1.0])
        assert close_vec(got[k], w / np.linalg.norm(w), tol=1e-12)
        # first coordinate decreases and second increases towards 1/sqrt(2)
        assert got[k, 0] < got[k - 1, 0] and got[k, 1] > got[k - 1, 1]
        assert got[k, 0] > got[k, 1]
    # The v1 u_2 = (0.949, 0.316) is neither unit nor a multiple of A u_1 = (5, 4).
    assert not close_vec([0.949, 0.316], got[2], tol=1e-2)

    # Spectral radius versus spectral norm: for the non-normal N,
    # rho = 0.9 does not bound the one-step norm and N^9 is transiently large.
    N = np.array([[0.9, 5.0], [0.0, 0.9]])
    rho_N = max(abs(np.linalg.eigvals(N)))
    smax_N = np.linalg.svd(N, compute_uv=False)[0]
    assert close(rho_N, 0.9, tol=1e-12), rho_N
    assert close(smax_N, 5.157066051117285, tol=1e-9), smax_N
    assert smax_N > 5.0 * rho_N
    assert close(np.linalg.norm(np.linalg.matrix_power(N, 9), 2), 19.37876976289311, tol=1e-6)
    # For symmetric A the spectral radius and spectral norm coincide.
    rho_A = max(abs(np.linalg.eigvalsh(A)))
    smax_A = np.linalg.svd(A, compute_uv=False)[0]
    assert close(rho_A, smax_A, tol=1e-12)
    assert close(smax_A, 3.0, tol=1e-12)
