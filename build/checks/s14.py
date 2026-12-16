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
