import numpy as np
from .common import close
NAME = "S02  a matrix is an action: det = area"

CORNERS = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)

def area_after(W):
    pts = CORNERS @ W.T
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

def run():
    assert close(area_after(np.array([[2, 0], [0, 0.5]])), 1.0)
    assert close(area_after(np.diag([2, 3])), 6.0)
    assert close(np.linalg.det(np.diag([2, 3])), 6.0)
