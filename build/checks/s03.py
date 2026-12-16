import numpy as np
NAME = "S03  three rules: add / matmul / broadcast"

def check_broadcast(a, b):
    if a.shape == b.shape:
        return a + b
    for ax in (-1, -2):
        if a.shape[ax] == 1 or b.shape[ax] == 1:
            if a.shape[ax] != b.shape[ax]:
                return a + b
    raise ValueError(f"cannot broadcast {a.shape} with {b.shape}")

def run():
    a = np.zeros((3, 1)); b = np.zeros((3, 4))
    assert check_broadcast(a, b).shape == (3, 4)
    try:
        check_broadcast(np.zeros((3, 2)), np.zeros((3, 4)))
        raise AssertionError("(3,2)+(3,4) should be rejected")
    except ValueError:
        pass
    A = np.zeros((32, 64)); B = np.zeros((64, 128))
    assert (A @ B).shape == (32, 128)
