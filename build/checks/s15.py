import numpy as np
from .common import close
NAME = "S15  naive Bayes posterior sums to one"

def run():
    prior = np.array([0.5, 0.5])
    likelihood = np.array([0.8, 0.3])       # P(word | class)
    post = prior * likelihood
    post = post / post.sum()
    assert close(post.sum(), 1.0, tol=1e-12)
    assert close(post[0], 0.8 / 1.1, tol=1e-9)
    assert post[0] > post[1]
