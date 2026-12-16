import numpy as np

def close(a, b, tol=1e-6, rel=False):
    a, b = float(a), float(b)
    err = abs(a - b)
    if rel:
        return err <= tol * max(1e-12, abs(b))
    return err <= tol

def close_vec(a, b, tol=1e-6):
    return np.allclose(np.asarray(a, float), np.asarray(b, float), atol=tol, rtol=tol)

def num_grad(f, x, h=1e-6):
    return (f(x + h) - f(x - h)) / (2 * h)
