import numpy as np
NAME = "S26  capstone contract: two levels, scorer, panel"

def score(text_len, fluency):
    return 0.3 * min(text_len / 200, 1.0) + 0.7 * fluency

def run():
    good = [score(180, 0.9), score(200, 0.85), score(170, 0.92)]
    bad = [score(180, 0.4), score(200, 0.35), score(170, 0.45)]
    assert all(g > b for g, b in zip(good, bad))
    def rank(x):
        return np.argsort(np.argsort(x))
    rho = np.corrcoef(rank(good + bad), rank([1, 1, 1, 0, 0, 0]))[0, 1]
    assert rho > 0.7, rho
