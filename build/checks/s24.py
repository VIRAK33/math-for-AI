from bisect import bisect_right
import math

from .common import close

NAME = "S24  metrics from 40/10/20/930"


def _ranking_metrics(scores, labels):
    n = len(scores)
    pos = [scores[i] for i in range(n) if labels[i] == 1]
    neg = [scores[i] for i in range(n) if labels[i] == 0]
    auc = (
        sum(p > q for p in pos for q in neg) + 0.5 * sum(p == q for p in pos for q in neg)
    ) / (len(pos) * len(neg))
    order = sorted(range(n), key=lambda i: (-scores[i], i))
    tp = fp = 0
    prev_recall = 0.0
    ap = 0.0
    recalls, precisions = [], []
    for i in order:
        tp += labels[i]
        fp += 1 - labels[i]
        recall = tp / len(pos)
        precision = tp / (tp + fp)
        recalls.append(recall)
        precisions.append(precision)
        if recall > prev_recall:
            ap += (recall - prev_recall) * precision
            prev_recall = recall
    trap = sum(
        (recalls[i] - recalls[i - 1]) * (precisions[i] + precisions[i - 1]) / 2
        for i in range(1, n)
    )
    return auc, ap, trap


def _ece(probabilities, labels, bins=5):
    edges = [m / bins for m in range(bins + 1)]
    totals = [[0, 0.0, 0.0] for _ in range(bins)]  # count, sum p, sum y
    for p, y in zip(probabilities, labels):
        m = min(bins - 1, bisect_right(edges, p) - 1)
        totals[m][0] += 1
        totals[m][1] += p
        totals[m][2] += y
    n = len(probabilities)
    out = 0.0
    for count, sum_p, sum_y in totals:
        if count:
            out += count / n * abs(sum_y / count - sum_p / count)
    return out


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
    arithmetic = (prec + rec) / 2
    assert close(arithmetic, 0.7333, tol=1e-3)
    assert abs(f1 - arithmetic) > 0.005   # F1 is not the arithmetic mean
    assert abs(0.88 - arithmetic) > 0.1 and abs(0.88 - f1) > 0.1  # .88 is impossible

    # Lowering the threshold raises recall; precision can rise or fall.
    tp0, fp0, fn0, tn0 = 1, 9, 100, 890
    assert close(tp0 / (tp0 + fp0), 0.10, tol=1e-9)
    tp1, fp1, fn1, tn1 = tp0 + 100, fp0, fn0 - 100, tn0
    assert (tp1, fp1, fn1, tn1) == (101, 9, 0, 890)
    assert close(tp1 / (tp1 + fp1), 0.918, tol=1e-3)
    assert tp1 / (tp1 + fp1) > tp0 / (tp0 + fp0)
    assert 17 / (17 + 133) < 0.800
    assert close(57 / 200, 0.285, tol=1e-12)

    # Synthetic ranking: ROC-AUC, AP and trapezoidal PR area are distinct.
    bands = [(40, 10, 0.5, 1.0), (17, 133, 0.2, 0.5), (3, 797, 0.0, 0.2)]
    scores, labels = [], []
    for n_pos, n_neg, lo, hi in bands:
        scores.extend(lo + (i + 0.5) / n_pos * (hi - lo) for i in range(n_pos))
        labels.extend([1] * n_pos)
        scores.extend(lo + (i + 0.5) / n_neg * (hi - lo) for i in range(n_neg))
        labels.extend([0] * n_neg)
    assert len(scores) == 1000 and sum(labels) == 60
    auc, ap, trap = _ranking_metrics(scores, labels)
    assert close(auc, 0.944592, tol=1e-6)
    assert close(ap, 0.670902, tol=1e-6)
    assert close(trap, 0.649379, tol=1e-6)
    assert abs(ap - auc) > 0.2 and abs(trap - ap) > 0.02

    # No-skill AP is prevalence (0.06), not 0.5.
    prevalence = 60 / 1000
    assert close(prevalence, 0.06, tol=1e-12)
    assert abs(prevalence - 0.5) > 0.4

    # Temperature scaling is monotone: it leaves ROC-AUC and AP fixed, and
    # can improve global monotone calibration (ECE) only.
    q = [0.05 + 0.1 * i for i in range(10)]
    raw = [1 / (1 + math.exp(-2 * math.log(qi / (1 - qi)))) for qi in q]
    probs, cal_labels = [], []
    for qi, pi in zip(q, raw):
        count = round(100 * qi)
        probs.extend([pi] * 100)
        cal_labels.extend([1] * count + [0] * (100 - count))
    ece_raw = _ece(probs, cal_labels)
    q_probs = [qi for qi in q for _ in range(100)]
    ece_scaled = _ece(q_probs, cal_labels)
    assert close(ece_raw, 0.08845, tol=1e-4)
    assert close(ece_scaled, 0.0, tol=1e-12)
    scaled = [1 / (1 + math.exp(-math.log(p / (1 - p)) / 2)) for p in probs]
    assert all(close(a, b, tol=1e-12) for a, b in zip(scaled, q_probs))
    order_raw = sorted(range(len(probs)), key=lambda i: (-probs[i], i))
    order_scaled = sorted(range(len(probs)), key=lambda i: (-scaled[i], i))
    assert order_raw == order_scaled  # strictly monotone T=2 preserves ranking
