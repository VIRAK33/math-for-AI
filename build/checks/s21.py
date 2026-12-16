import numpy as np
NAME = "S21  a saddle has mixed curvature"

def run():
    H = np.array([[2.0, 0.0], [0.0, -2.0]])
    ev = np.linalg.eigvalsh(H)
    assert ev.min() < 0 < ev.max(), ev
    Hmin = np.array([[2.0, 0.0], [0.0, 0.5]])
    assert np.linalg.eigvalsh(Hmin).min() > 0
