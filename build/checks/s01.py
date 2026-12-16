import numpy as np
from .common import close
NAME = "S01  shapes: linear(x, W)"

def linear(x, W):
    assert x.shape[-1] == W.shape[0], f"inner dims {x.shape[-1]} vs {W.shape[0]}"
    return x @ W

def run():
    x = np.zeros((8, 20, 512)); W = np.zeros((512, 64))
    out = linear(x, W)
    assert out.shape == (8, 20, 64), out.shape
    params = 512 * 64 + 64
    assert params == 32832, params
    assert close(params, 512 * 64 + 64)
