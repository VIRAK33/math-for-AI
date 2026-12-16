from collections import Counter
from .common import close
NAME = "S12  token frequencies sum to one"

def run():
    text = "the cat sat on the mat the end"
    c = Counter(text.split())
    n = sum(c.values())
    p = {k: v / n for k, v in c.items()}
    assert close(sum(p.values()), 1.0, tol=1e-12)
    mean = sum(len(k) * v for k, v in p.items())
    var = sum((len(k) - mean) ** 2 * v for k, v in p.items())
    assert mean > 0 and var >= 0
    assert close(n, 8)
