import math
from .common import close, num_grad
NAME = "S08  a tiny Value with + * exp log tanh"

class V:
    def __init__(self, x): self.x = x
    def __add__(self, o): return V(self.x + o.x)
    def __mul__(self, o): return V(self.x * o.x)
    def exp(self): return V(math.exp(self.x))
    def log(self): return V(math.log(self.x))
    def tanh(self): return V(math.tanh(self.x))

def f(x): return math.log(2 * math.exp(x))

def run():
    x = 0.7
    assert close(f(x), x + math.log(2))   # log(2 e^x) = x + log 2
    assert close(num_grad(f, x), 1.0, tol=1e-6, rel=True)
    import numpy as np
    assert np.exp(800.0) == np.inf   # float64 overflows here
