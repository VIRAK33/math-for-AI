import numpy as np
NAME = "S05  LoRA: dW = BA has rank r"

def run():
    d, r = 64, 4
    A = np.random.default_rng(0).normal(size=(r, d))
    B = np.zeros((d, r))
    dW = B @ A
    assert np.allclose(dW, 0), "B=0 must give zero update at init"
    B = np.random.default_rng(1).normal(size=(d, r))
    dW = B @ A
    assert np.linalg.matrix_rank(dW) == r
    assert r * d + d * r == 512 and d * d == 4096
    assert abs(512 / 4096 - 0.125) < 1e-12
