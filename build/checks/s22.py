import numpy as np
NAME = "S22  weight decay shrinks the weights"

def run():
    rng = np.random.default_rng(0)
    W = rng.normal(size=(10, 10))
    n0 = np.linalg.norm(W)
    for _ in range(20):
        W = W - 0.1 * 0.01 * W
    assert np.linalg.norm(W) < n0
    mask = rng.random(W.shape) > 0.5
    assert mask.shape == W.shape
