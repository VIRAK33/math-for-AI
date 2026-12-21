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

    # Exercise 1: M(2, -1)^T = (3, 0)^T directly and as 2 a_1 - a_2.
    M = np.array([[2.0, 1.0], [1.0, 2.0]])
    x = np.array([2.0, -1.0])
    assert close(np.linalg.det(M), 3.0)
    assert np.allclose(M @ x, [3.0, 0.0])
    assert np.allclose(M @ x, 2.0 * M[:, 0] - M[:, 1])

    # The shear P(x, y, z) = (x + y, y, z) adds the second coordinate to the
    # first.  It preserves volume and horizontal-slice areas, but the e2-e3
    # unit square is sent to a rectangle of area sqrt(2).
    P = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert np.allclose(P @ np.array([2.0, 3.0, 4.0]), [5.0, 3.0, 4.0])
    assert close(np.linalg.det(P), 1.0)
    e1, e2, e3 = np.eye(3)
    assert close(np.linalg.norm(np.cross(P @ e2, P @ e3)), np.sqrt(2.0))
    assert close(np.linalg.norm(np.cross(P @ e1, P @ e2)), 1.0)
