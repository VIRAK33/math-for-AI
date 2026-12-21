import numpy as np
from .common import close
NAME = "S14  joint grid, c = 1/48, two events"

def run():
    k = 3
    W = np.array([[x + y for x in range(k + 1)] for y in range(k + 1)], float)
    c = 1.0 / W.sum()
    assert close(W.sum(), 48.0) and close(c, 1 / 48)
    P = c * W
    assert close(P.sum(), 1.0, tol=1e-12)
    diag3 = sum(P[y, 3 - y] for y in range(4))
    assert close(diag3, 0.25)
    le2 = sum(P[y, x] for y in range(4) for x in range(4) if x + y <= 2)
    assert close(le2, 1 / 6, tol=1e-12)
    counts = [sum(1 for x in range(4) for y in range(4) if x + y == s) for s in range(7)]
    assert counts == [1, 2, 3, 4, 3, 2, 1]

    # Orientation: x + y = 3 runs from upper left to lower right (y decreases as x increases),
    # while x - y = 0 runs from lower left to upper right.
    diag3_coords = [(x, 3 - x) for x in range(4)]
    assert diag3_coords == [(0, 3), (1, 2), (2, 1), (3, 0)]
    assert all(y2 < y1 for (_, y1), (_, y2) in zip(diag3_coords, diag3_coords[1:]))
    main_coords = [(x, x) for x in range(4)]
    assert all(y2 > y1 for (_, y1), (_, y2) in zip(main_coords, main_coords[1:]))

    # Marginals and conditional slices: the chain rule is an exact rewriting, not a saving.
    p_x = P.sum(axis=0)  # P[y, x]
    assert np.allclose(p_x * 48, [6, 10, 14, 18])
    cond = P / p_x[None, :]
    assert np.allclose(cond.sum(axis=0), 1.0, atol=1e-12)
    assert np.allclose(cond * p_x[None, :], P)

    # Parameter counts: a 10 x 10 table is storable (99 free parameters), but scales as K^n.
    cells10, free10 = 10 * 10, 10 * 10 - 1
    assert (cells10, free10) == (100, 99)
    # Chain rule: 9 free parameters for p_X plus 10 rows of 9 = 99, no automatic saving.
    assert (10 - 1) + 10 * (10 - 1) == free10
    # Ten binary variables: 2^10 cells and 2^10 - 1 free parameters.
    assert (2**10, 2**10 - 1) == (1024, 1023)
