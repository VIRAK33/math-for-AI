import numpy as np
from .common import close
NAME = "S21  a saddle has mixed curvature"

def run():
    H = np.array([[2.0, 0.0], [0.0, -2.0]])
    ev = np.linalg.eigvalsh(H)
    assert ev.min() < 0 < ev.max(), ev
    Hmin = np.array([[2.0, 0.0], [0.0, 0.5]])
    assert np.linalg.eigvalsh(Hmin).min() > 0

    # (1,1) for f=w1^2 w2 is not stationary, despite indefinite Hessian there.
    w1, w2 = 1.0, 1.0
    grad = np.array([2 * w1 * w2, w1 ** 2])
    assert np.allclose(grad, [2.0, 1.0])
    H_at_11 = np.array([[2 * w2, 2 * w1], [2 * w1, 0.0]])
    assert np.linalg.eigvalsh(H_at_11).min() < 0 < np.linalg.eigvalsh(H_at_11).max()
    assert np.linalg.norm(grad) > 0

    # Balanced optimal step vs edge of stability for curvatures 1 and 100.
    eta_bal = 2 / (1 + 100)
    assert close(eta_bal, 0.01980198, tol=1e-8)
    assert close(abs(1 - eta_bal * 100), 99 / 101, tol=1e-12)
    assert close(abs(1 - eta_bal * 1), 99 / 101, tol=1e-12)
    eta_edge = 2 / 100
    assert eta_bal < eta_edge
    assert close(abs(1 - eta_edge * 100), 1.0, tol=1e-12)

    # GOE n=2 has an exact probability for positive definiteness.
    assert close((2 - np.sqrt(2)) / 4, 0.1464466, tol=1e-6)
