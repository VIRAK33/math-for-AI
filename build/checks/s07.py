from .common import close, num_grad
NAME = "S07  chain rule on (3x+1)^2"

def y(x): return (3 * x + 1) ** 2

def run():
    x = 2.0
    analytic = 2 * (3 * x + 1) * 3
    assert close(analytic, 42.0)
    assert close(num_grad(y, x), 42.0, tol=1e-5, rel=True)
