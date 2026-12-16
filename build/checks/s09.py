from .common import close
NAME = "S09  one weight, one step"

def loss(w, x=2.0, y=7.0): return 0.5 * (w * x - y) ** 2

def run():
    w, x, y, eta = 3.0, 2.0, 7.0, 0.1
    g = (w * x - y) * x
    assert close(g, -2.0)
    assert close(loss(3.0), 0.5)
    w = w - eta * g
    assert close(w, 3.2)
    assert close(loss(w), 0.18)
