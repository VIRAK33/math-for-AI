NAME = "S19  gradient descent: converge, oscillate, diverge"

def run(lr, steps=60, w=2.0):
    for _ in range(steps):
        g = 2 * w
        w = w - lr * g
        if abs(w) > 1e12:
            return float("inf")
    return abs(w)

def run_all():
    assert run(0.1) < 1e-3, run(0.1)
    assert run(1.0) > 1e-2, "eta=1 must not converge"
    assert run(1.1, steps=120) > 1e4, "eta=1.1 must diverge"
