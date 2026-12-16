from .common import close
NAME = "S24  metrics from 40/10/20/930"

def run():
    TP, FP, FN, TN = 40, 10, 20, 930
    acc = (TP + TN) / (TP + FP + FN + TN)
    prec = TP / (TP + FP)
    rec = TP / (TP + FN)
    f1 = 2 * prec * rec / (prec + rec)
    assert close(acc, 0.97, tol=0.002)
    assert close(prec, 0.80, tol=1e-9)
    assert close(rec, 0.6667, tol=1e-3)
    assert close(f1, 0.7273, tol=1e-3)
    assert abs(f1 - (prec + rec) / 2) > 0.005   # F1 is not the arithmetic mean
