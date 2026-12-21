import numpy as np
NAME = "S03  three rules: add / matmul / broadcast"


def check_broadcast(a, b):
    """Right-align shapes, pad left with 1, stretch size-1 axes."""
    na, nb = a.ndim, b.ndim
    n = max(na, nb)
    sa = (1,) * (n - na) + a.shape
    sb = (1,) * (n - nb) + b.shape
    out = []
    for x, y in zip(sa, sb):
        if x != y and x != 1 and y != 1:
            raise ValueError(f"cannot broadcast {a.shape} with {b.shape}")
        out.append(max(x, y))
    c = a + b
    assert c.shape == tuple(out)
    return c


def run():
    # Broadcast: right-align; size-1 axes stretch; other mismatches fail.
    a = np.zeros((3, 1)); b = np.zeros((3, 4))
    assert check_broadcast(a, b).shape == (3, 4)
    assert check_broadcast(np.zeros((4,)), np.zeros((3, 4))).shape == (3, 4)
    assert check_broadcast(np.zeros((2, 1, 4)), np.zeros((1, 3, 1))).shape == (2, 3, 4)
    for sa, sb in [((3, 2), (3, 4)), ((2, 3, 1), (2, 4, 4))]:
        try:
            check_broadcast(np.zeros(sa), np.zeros(sb))
            raise AssertionError(f"{sa}+{sb} should be rejected")
        except ValueError:
            pass

    # Matmul: inner dimensions contract; order matters.
    A = np.zeros((32, 64)); B = np.zeros((64, 128))
    assert (A @ B).shape == (32, 128)
    P = np.array([[1.0, 1.0], [0.0, 1.0]]); Q = np.array([[1.0, 0.0], [1.0, 1.0]])
    assert P.shape == Q.shape == (2, 2)
    assert np.allclose(P @ Q, [[2, 1], [1, 1]]) and np.allclose(Q @ P, [[1, 1], [1, 2]])
    assert not np.allclose(P @ Q, Q @ P)
    try:
        np.zeros((2, 3)) @ np.zeros((4, 5))
        raise AssertionError("(2,3)@(4,5) should be rejected")
    except ValueError:
        pass

    # QK^T = sum_{r=1}^{d_h} q_:,r k_:,r^T: d_h terms cap rank at min(T, d_h).
    T, d_h = 6, 2
    Q6 = np.array([[1., 0.], [0., 1.], [1., 1.], [1., -1.], [2., 1.], [1., 2.]])
    K6 = np.array([[1., 0.], [1., 1.], [0., 1.], [2., -1.], [-1., 1.], [1., -2.]])
    S = Q6 @ K6.T
    rebuilt = sum(np.outer(Q6[:, r], K6[:, r]) for r in range(d_h))
    assert S.shape == (T, T) and np.allclose(S, rebuilt)
    assert np.linalg.matrix_rank(S) == 2 <= min(T, d_h)

    # LoRA: U, V in R^{512 x 8}; dW = UV^T is dense, rank 8, kernel dim >= 504.
    d, r = 512, 8
    rng = np.random.default_rng(0)
    U = rng.normal(size=(d, r)); V = rng.normal(size=(d, r))
    dW = U @ V.T
    assert dW.shape == (d, d) == (512, 512)
    assert np.all(np.any(dW != 0, axis=1)) and np.all(np.any(dW != 0, axis=0))
    rank = np.linalg.matrix_rank(dW)
    assert rank == r == 8
    assert d - rank == 504 == d - r      # nullity 504, not 504 untouched rows
    assert np.linalg.matrix_rank(np.zeros((d, r)) @ V.T) == 0  # zero factor at init

    # Tying shares one table: halves the 2Vd pair, not the Vd table.
    vocab = 50_257
    table = vocab * d
    blocks = 12 * (4 * (d * d + d) + (d * 2048 + 2048) + (2048 * d + d))
    assert table == 25_731_584 and blocks == 37_804_032
    tied, untied = blocks + table, blocks + 2 * table
    assert (tied, untied) == (63_535_616, 89_267_200)
    assert abs(table / tied - 0.40499) < 1e-4    # ~40.5% embedding when tied
    assert abs(table / untied - 0.28825) < 1e-4  # ~28.8% table alone when untied
    assert abs(2 * table / untied - 0.57651) < 1e-4

    # sqrt(d_h) scaling: iid mean-0 variance-1 coordinates, not unit-norm vectors.
    dh = 8
    signs = np.array(np.meshgrid(*[[-1, 1]] * dh)).reshape(dh, -1).T  # all 2^dh sign vectors
    assert signs.shape == (256, dh)
    assert np.allclose(signs.mean(axis=0), 0) and np.allclose(signs.var(axis=0), 1)
    assert np.allclose(np.linalg.norm(signs, axis=1), np.sqrt(dh))  # not unit-normalised
    dots = signs @ signs.T                                           # all ordered pairs q, k
    assert np.isclose(dots.mean(), 0) and np.isclose(dots.var(), dh)
    assert np.isclose((dots / np.sqrt(dh)).var(), 1)
