# -*- coding: utf-8 -*-
"""Expanded 26-page version of 'Math for AI'."""
import os
import re
import gen
from gen import (text, para, line, img, slide, note, esc,
                 BG, INK, MUTED, DIM, CYAN, AMBER, CORAL, GREEN, SANS, MONO)

PAGES = {}

def footer(n):
    out = line(64, 486, 896, 486, DIM, 1)
    out += text(64, 496, 400, 26, [para("MATH FOR AI")], size=18, color=DIM, font=MONO, ls=1)
    out += text(796, 496, 100, 26, [para(f"{n:02d}")], size=18, color=DIM, font=MONO, align="right")
    return out

def kicker(s, color):
    return text(64, 40, 760, 26, [para(s)], size=18, color=color, font=MONO, ls=1.2)

def title(s, size=36, h=60):
    return text(64, 78, 830, h, [para(s)], size=size, color=INK, bold=True, spacing=1.15)

def table(x, y, w, cols, head, rows, row_h=54, head_h=40, font=18,
          head_fill="rgba(88,196,221,0.16)", head_color=CYAN):
    total = head_h + row_h * len(rows)
    out = [f'<table topLeftX="{x}" topLeftY="{y}" width="{w}" height="{total}">',
           '<colgroup>' + ''.join(f'<col width="{c}"/>' for c in cols) + '</colgroup>',
           f'<tr height="{head_h}">']
    for hcell in head:
        out.append(f'<td><fill><fillColor color="{head_fill}"/></fill>'
                   f'<content textType="body" fontSize="{font}" fontFamily="{SANS}" color="{head_color}" '
                   f'bold="true" textAlign="left" lineSpacing="multiple:1.0" paddingLeft="14"><p>{esc(hcell)}</p></content></td>')
    out.append('</tr>')
    for r in rows:
        out.append(f'<tr height="{row_h}">')
        for i, cell in enumerate(r):
            color = INK if i == 0 else MUTED
            bold = ' bold="true"' if i == 0 else ''
            out.append(f'<td><content textType="body" fontSize="{font}" fontFamily="{SANS}" color="{color}"'
                       f'{bold} textAlign="left" lineSpacing="multiple:1.0" paddingLeft="14"><p>{esc(cell)}</p></content></td>')
        out.append('</tr>')
    out.append('</table>')
    return "".join(out)

# ---------------------------------------------------------------- 04 pipeline
b = kicker("HOW A MODEL COMPUTES", AMBER) + title("One forward pass, one backward pass")
stages = [
    ("01", "Input", "tokens, pixels or features — one tensor"),
    ("02", "Layer", "W·x + b, then a bend that is not linear"),
    ("03", "Loss", "one number: how wrong this batch was"),
    ("04", "Gradient", "the slope of that number, per weight"),
]
for i, (num, name, cap) in enumerate(stages):
    x = 64 + i * 212
    b += (f'<shape type="rect" topLeftX="{x}" topLeftY="180" width="180" height="96">'
          f'<fill><fillColor color="rgba(88,196,221,0.10)"/></fill>'
          f'<border color="{CYAN}" width="1"/></shape>')
    b += text(x + 14, 190, 150, 26, [para(num)], size=18, color=CYAN, font=MONO)
    b += text(x + 14, 218, 152, 30, [para(name)], size=22, color=INK, bold=True)
    b += text(x, 292, 180, 72, [para(cap)], size=18, color=MUTED, spacing=1.35)
    if i < 3:
        b += (f'<line startX="{x + 184}" startY="228" endX="{x + 206}" endY="228">'
              f'<border color="{CYAN}" width="2"/><endArrow type="arrow"/></line>')
b += (f'<line startX="788" startY="392" endX="156" endY="392">'
      f'<border color="{AMBER}" width="2" dashArray="dash"/><endArrow type="arrow"/></line>')
b += text(156, 402, 700, 28, [para("The backward pass returns a gradient for every parameter in the path.")],
          size=18, color=AMBER)
b += text(64, 442, 830, 30, [para("Everything in this deck lives inside one of these four boxes.")],
          size=18, color=DIM)
PAGES[4] = slide(b + footer(4)) + note([
    "Before any math, look at the whole machine: four boxes and one arrow going back.",
    "A model takes a tensor, multiplies it by a weight matrix, bends the result so it is no longer linear, and scores itself with one number.",
    "Then a single backward pass produces the gradient for every weight at once. That is what the next four sections teach you to see.",
])

# ---------------------------------------------------------------- 06 objects and rules
b = kicker("01  LINEAR ALGEBRA  ·  NOTATION", CYAN) + title("Four objects, three rules")
quad = [
    (64, 142, "v = [3, 4, 1]", "Vector",
     "A point, or a direction with a length. Shape (n)."),
    (496, 142, "W : 512 → 256", "Matrix",
     "A linear map from one space to another. Shape (m × n)."),
    (64, 286, "u · v", "Dot product",
     "How much two vectors agree — the engine behind attention."),
    (496, 286, "rank W ≤ min(m, n)", "Rank",
     "How many independent directions the map really has."),
]
for x, y, sym, name, desc in quad:
    b += text(x, y, 380, 32, [para(sym)], size=20, color=CYAN, font=MONO)
    b += text(x, y + 36, 380, 28, [para(name)], size=20, color=INK, bold=True)
    b += text(x, y + 68, 396, 56, [para(desc)], size=18, color=MUTED, spacing=1.35)
b += line(64, 418, 896, 418, DIM, 1)
b += text(64, 426, 830, 58, [
    para("Shapes must chain: (m×n) · (n×k) gives (m×k)."),
    para("Order matters: AB is not BA. Transposing flips the shape."),
], size=18, color=INK, spacing=1.4)
PAGES[6] = slide(b + footer(6)) + note([
    "Vocabulary before intuition: four objects and three rules, and that is most of the notation you will meet.",
    "The one rule that bites everyone is the shape rule. If the inner dimensions do not match, the code raises an error — and if they accidentally do match, you get a silent bug.",
    "Rank is the quiet one: it tells you how much a weight matrix can actually distinguish.",
])

# ---------------------------------------------------------------- 07 eigen and SVD
b = kicker("01  LINEAR ALGEBRA  ·  THE USEFUL DECOMPOSITION", CYAN) + title("Find the directions that only stretch")
b += text(64, 150, 416, 250, [
    para("An eigenvector is a direction the matrix does not rotate — it only scales it."),
    para("The eigenvalue is that scale: above 1 grows, below 1 shrinks, negative flips."),
    para("SVD extends this to any matrix: rotate, stretch, rotate."),
], size=20, color=INK, spacing=1.5)
b += text(64, 392, 416, 60, [para("Keep the few big stretches and you get PCA, compression, and LoRA.")],
          size=18, color=CYAN, spacing=1.4)
b += img("ZxDibxqyWo2ug2xIrNNcxate6Vh", 500, 150, 372, 279)
b += text(500, 442, 380, 30, [para("Circle in, ellipse out")], size=18, color=MUTED)
PAGES[7] = slide(b + footer(7)) + note([
    "This is the single most useful idea in applied linear algebra: some directions survive a transformation unchanged in direction, only in length.",
    "The picture shows exactly that — a circle goes in, an ellipse comes out, and the two amber arrows are the directions that were only stretched.",
    "LoRA exploits this: a weight update is mostly low rank, so you only store the few directions that matter.",
])

# ---------------------------------------------------------------- 10 five rules
b = kicker("02  CALCULUS  ·  THE SHORT LIST", AMBER) + title("Five rules cover almost everything")
rows = [
    ("Power", "bring the exponent down, then subtract one", "activations, polynomials"),
    ("Sum", "the derivative of a sum is the sum of derivatives", "multi-branch models"),
    ("Product", "each factor times the other's derivative", "gating, attention"),
    ("Chain", "multiply by the derivative of the inside", "every layer, backprop"),
    ("Exp and log", "exp is its own derivative; log gives one over its input", "softmax, cross-entropy"),
]
b += table(64, 150, 832, [176, 396, 260],
           ["Rule", "In words", "Where it shows up"], rows, row_h=56, head_h=40)
PAGES[10] = slide(b + footer(10)) + note([
    "You do not need a calculus course. You need five rules and confidence applying them to compositions.",
    "The chain rule is the only one that matters daily: a network is a composition of functions, so its derivative is a product of local derivatives.",
    "The exp and log rules are what make softmax and cross-entropy collapse into the clean gradient everybody quotes.",
])

# ---------------------------------------------------------------- 11 backprop by hand
b = kicker("02  CALCULUS  ·  WORKED BY HAND", AMBER) + title("Backprop on one weight, with numbers")
b += (f'<shape type="ellipse" topLeftX="64" topLeftY="216" width="92" height="64">'
      f'<fill><fillColor color="rgba(88,196,221,0.12)"/></fill><border color="{CYAN}" width="1"/></shape>')
b += text(64, 232, 92, 30, [para("x = 2")], size=18, color=INK, align="center")
b += (f'<line startX="160" startY="248" endX="212" endY="248">'
      f'<border color="{CYAN}" width="2"/><endArrow type="arrow"/></line>')
b += text(140, 200, 120, 26, [para("× 3")], size=18, color=AMBER, font=MONO, align="center")
b += (f'<shape type="ellipse" topLeftX="216" topLeftY="216" width="104" height="64">'
      f'<fill><fillColor color="rgba(88,196,221,0.12)"/></fill><border color="{CYAN}" width="1"/></shape>')
b += text(216, 232, 104, 30, [para("z = 6")], size=18, color=INK, align="center")
b += (f'<line startX="324" startY="248" endX="376" endY="248">'
      f'<border color="{CYAN}" width="2"/><endArrow type="arrow"/></line>')
b += text(300, 200, 120, 26, [para("vs 7")], size=18, color=AMBER, font=MONO, align="center")
b += (f'<shape type="ellipse" topLeftX="380" topLeftY="216" width="104" height="64">'
      f'<fill><fillColor color="rgba(240,101,111,0.12)"/></fill><border color="{CORAL}" width="1"/></shape>')
b += text(380, 232, 104, 30, [para("L = 0.5")], size=18, color=INK, align="center")
b += text(64, 300, 420, 60, [para("Target 7, prediction 6, loss is half the squared error.")],
          size=18, color=MUTED, spacing=1.4)
steps = [
    ("1", "Forward", "z = w·x = 3 × 2 = 6."),
    ("2", "Error", "output − target = 6 − 7 = −1."),
    ("3", "Back to w", "−1 × x = −2. That is the chain rule."),
    ("4", "Update", "w = 3 − 0.1 × (−2) = 3.2."),
]
y = 142
for num, head, body_txt in steps:
    b += text(512, y, 30, 28, [para(num)], size=18, color=AMBER, font=MONO, bold=True)
    b += text(548, y, 340, 26, [para(head)], size=19, color=INK, bold=True)
    b += text(548, y + 28, 340, 26, [para(body_txt)], size=18, color=MUTED)
    y += 74
b += text(64, 366, 420, 60, [para("Depth changes nothing: step 3 simply repeats once per layer, backwards.")],
          size=18, color=AMBER, spacing=1.4)
PAGES[11] = slide(b + footer(11)) + note([
    "Here is the whole algorithm on the smallest possible model: one weight.",
    "Forward gives 6, the target is 7, so the error is minus one. Multiply that by the input and you have the gradient for the weight.",
    "Then take a small step against it. A real network is this exact calculation, repeated a few billion times in a smart order.",
])

# ---------------------------------------------------------------- 13 distributions
b = kicker("03  PROBABILITY  ·  THE FOUR YOU NEED", CORAL) + title("Four distributions, four kinds of data")
rows = [
    ("Bernoulli", "one coin flip", "a yes or no label", "binary cross-entropy"),
    ("Categorical", "one die roll", "the next token", "cross-entropy"),
    ("Gaussian", "a bell curve", "continuous noise", "squared error"),
    ("Uniform", "a flat line", "no information at all", "a baseline only"),
]
b += table(64, 158, 832, [188, 200, 232, 212],
           ["Distribution", "Shape", "It models", "Loss it creates"], rows, row_h=58, head_h=40)
b += text(64, 440, 830, 30, [para("Pick the distribution first; the loss function then writes itself.")],
          size=18, color=CORAL)
PAGES[13] = slide(b + footer(13)) + note([
    "People memorize losses without knowing where they come from. This page is the map: the data type decides the distribution, and the distribution decides the loss.",
    "Binary labels give Bernoulli and binary cross-entropy. A next-token prediction is categorical, which gives cross-entropy. Regression with Gaussian noise gives squared error.",
    "Once you see this, choosing a loss stops being a guess.",
])

# ---------------------------------------------------------------- 14 MLE to cross-entropy
b = kicker("03  PROBABILITY  ·  WHERE THE LOSS COMES FROM", CORAL)
b += title("Three steps from fitting data to a loss", 34, 60)
steps = [
    ("Write the likelihood", "The probability the model gave every label you actually saw, multiplied together."),
    ("Take the log", "Products become sums and the maximizer does not move. This is the log-likelihood."),
    ("Negate it", "Minimizing the negative log-likelihood is maximizing it — and now it reads as a loss."),
]
for i, (head, body_txt) in enumerate(steps):
    x = 64 + i * 278
    b += text(x, 168, 250, 26, [para(f"STEP {i + 1}")], size=18, color=CORAL, font=MONO, ls=1)
    b += text(x, 200, 250, 60, [para(head)], size=22, color=INK, bold=True, spacing=1.2)
    b += text(x, 268, 250, 140, [para(body_txt)], size=18, color=MUTED, spacing=1.45)
b += line(64, 404, 896, 404, DIM, 1)
b += text(64, 416, 830, 56, [para("For a classifier this number is exactly cross-entropy.")],
          size=20, color=CORAL, bold=True)
PAGES[14] = slide(b + footer(14)) + note([
    "The famous loss functions are not arbitrary. They fall out of one recipe in three steps.",
    "Write down how likely the data is under your model, take the log so the product becomes a sum, then negate it so maximizing becomes minimizing.",
    "Do this for a categorical distribution and the last line is literally the cross-entropy you have been importing.",
])

# ---------------------------------------------------------------- 16 optimizers
b = kicker("04  OPTIMIZATION  ·  THE STEP RULES", GREEN) + title("Four step rules, and when each wins")
rows = [
    ("SGD", "nothing but the raw gradient", "you want the best final accuracy and can tune"),
    ("Momentum", "a running average of past steps", "the surface is a long narrow ravine"),
    ("Adam", "per-weight step sizes from two averages", "default for transformers, fast early progress"),
    ("AdamW", "Adam with decay applied separately", "fine-tuning large pretrained models"),
]
b += table(64, 158, 832, [160, 348, 324],
           ["Method", "What it adds", "Use it when"], rows, row_h=62, head_h=40)
b += text(64, 448, 830, 30, [para("All four are the same loop; only the step size and direction differ.")],
          size=18, color=GREEN)
PAGES[16] = slide(b + footer(16)) + note([
    "Every optimizer in the field is gradient descent plus a rule for choosing the step.",
    "Momentum remembers where you were going; Adam also remembers how large the gradients have been for each individual weight.",
    "Practically: use Adam to get something working, then try SGD with momentum if you care about the last percent.",
])

# ---------------------------------------------------------------- 17 generalization
b = kicker("04  OPTIMIZATION  ·  GENERALIZATION", GREEN) + title("Fitting the training set is not the goal")
b += text(64, 152, 396, 28, [para("Underfitting")], size=21, color=AMBER, bold=True)
b += text(64, 186, 396, 120, [
    para("Training loss is high and validation loss is high."),
    para("Fix: more capacity, longer training, better features — or simply check for a bug."),
], size=18, color=MUTED, spacing=1.4)
b += text(516, 152, 380, 28, [para("Overfitting")], size=21, color=CORAL, bold=True)
b += text(516, 186, 380, 140, [
    para("Training loss keeps falling while validation loss turns upward."),
    para("Fix: more data, augmentation, weight decay, dropout, early stopping."),
], size=18, color=MUTED, spacing=1.4)
b += line(64, 340, 896, 340, DIM, 1)
b += text(64, 352, 830, 90, [
    para("Every regularizer is the same bet: that simpler explanations travel better."),
    para("That is why weight decay, small models and early stopping all help for the same reason."),
], size=20, color=INK, spacing=1.5)
PAGES[17] = slide(b + footer(17)) + note([
    "The number you optimize is not the number you care about. The gap between them is generalization.",
    "If both losses are high you are underfitting and the fix is more capacity. If they diverge, you are overfitting and the fix is constraint.",
    "Regularization is not a trick; it is a prior belief that boring solutions generalize.",
])

# ---------------------------------------------------------------- 19 numerics
b = kicker("ALONGSIDE  ·  NUMERICS", DIM) + title("Four habits that stop the NaN")
rows = [
    ("01", "Subtract the max before exponentiating", "softmax keeps its value, overflow disappears", "softmax(z − max z)"),
    ("02", "Clip the gradient, not the loss", "one bad batch cannot blow up the weights", "clip(grad, −1, 1)"),
    ("03", "Scale the initial weights to the layer", "signal neither dies nor explodes at step 0", "std = 1/sqrt(fan_in)"),
    ("04", "Check one gradient numerically, once", "catches a wrong backward pass in minutes", "(L(w+ε) − L(w−ε)) / 2ε"),
]
y = 156
for num, head, sub, code in rows:
    b += text(64, y, 40, 28, [para(num)], size=18, color=CYAN, font=MONO, bold=True)
    b += text(112, y - 2, 470, 28, [para(head)], size=20, color=INK, bold=True)
    b += text(112, y + 26, 470, 26, [para(sub)], size=18, color=MUTED)
    b += text(600, y + 2, 296, 26, [para(code)], size=18, color=CYAN, font=MONO)
    y += 76
b += line(64, 452, 896, 452, DIM, 1)
b += text(64, 460, 830, 26, [para("None of this is theory. Each one is a bug you will otherwise lose a day to.")],
          size=18, color=DIM)
PAGES[19] = slide(b + footer(19)) + note([
    "This page has saved more debugging hours than any theorem in the deck.",
    "Log-sum-exp is the fix for every overflow in a softmax. Gradient clipping is the fix for the loss that jumps to infinity.",
    "The numeric gradient check is the cheapest insurance in deep learning: one epsilon and a subtraction tells you whether your backward pass is right.",
])

# ---------------------------------------------------------------- 20 metrics
b = kicker("ALONGSIDE  ·  EVALUATION", DIM) + title("Six numbers that tell you if it works")
metrics = [
    (64, 156, "Accuracy", "share correct; lies on imbalanced data"),
    (342, 156, "Precision", "of what I flagged, how much was right"),
    (620, 156, "Recall", "of what existed, how much I caught"),
    (64, 306, "F1", "harmonic mean of precision and recall"),
    (342, 306, "ROC-AUC", "ranking quality across every threshold"),
    (620, 306, "Calibration", "does 0.8 really mean 80 percent?"),
]
for x, y, name, desc in metrics:
    b += text(x, y, 250, 28, [para(name)], size=20, color=CYAN, bold=True)
    b += text(x, y + 32, 236, 60, [para(desc)], size=18, color=MUTED, spacing=1.4)
b += line(64, 430, 896, 430, DIM, 1)
b += text(64, 440, 830, 30, [para("Report the one your decision actually depends on — not the one that looks best.")],
          size=18, color=DIM)
PAGES[20] = slide(b + footer(20)) + note([
    "A model is only as good as the number you judge it by, and accuracy is the most misleading of the six.",
    "On a dataset that is 95 percent negative, a model that always says no scores 95 percent accuracy and is useless. Precision and recall expose that immediately.",
    "Calibration is the one people skip and regret: a confident model that is wrong is worse than an uncertain one that is right.",
])

# ---------------------------------------------------------------- 22 week table
b = kicker("THE PLAN  ·  WEEK BY WEEK", CYAN) + title("What each week actually contains", 34, 60)
rows = [
    ("W1", "3B1B + MML Ch. 2–4", "matrix multiply by hand"),
    ("W2", "eigen, SVD, MML Ch. 4–6", "PCA on familiar data"),
    ("W3", "3B1B calculus + MML Ch. 5", "derivatives of a 2-layer net"),
    ("W4", "chain rule, backprop", "NumPy MLP on MNIST"),
    ("W5", "Stat 110 Ch. 1–4", "sample and fit a distribution"),
    ("W6", "Stat 110 Ch. 5–8", "cross-entropy from scratch"),
    ("W7", "Boyd Ch. 1–5", "SGD, momentum, Adam"),
    ("W8", "regularization, metrics", "fine-tune a small model"),
]
b += table(64, 146, 832, [86, 400, 346],
           ["Week", "Learn", "Build"], rows, row_h=37, head_h=34)
PAGES[22] = slide(b + footer(22)) + note([
    "Same plan as the previous page, but with the actual weekly load written out.",
    "Notice that every week has exactly one build task. That is the point: the build is what converts reading into knowledge.",
    "If a week slips, do not skip the build. Drop the reading instead.",
])

# ---------------------------------------------------------------- 23 projects
b = kicker("THE PLAN  ·  PRACTICE", CYAN) + title("Four projects, one per phase")
proj = [
    ("01", "Linear regression from scratch", "week 2", "closed form and gradient descent, thirty lines"),
    ("02", "Two-layer MLP on MNIST", "week 4", "write the backward pass yourself before PyTorch"),
    ("03", "Bigram model, then a tiny transformer", "week 6", "tokens, logits and cross-entropy for real"),
    ("04", "LoRA fine-tune of a small open model", "week 8", "every idea in this deck, at once"),
]
y = 158
for num, name, when, why in proj:
    b += text(64, y, 44, 30, [para(num)], size=22, color=CYAN, font=MONO, bold=True)
    b += text(120, y - 2, 500, 30, [para(name)], size=22, color=INK, bold=True)
    b += text(640, y + 2, 256, 26, [para(when)], size=18, color=AMBER, font=MONO, align="right")
    b += text(120, y + 32, 760, 26, [para(why)], size=18, color=MUTED)
    y += 78
    if num != "04":
        b += line(64, y - 20, 896, y - 20, DIM, 1)
PAGES[23] = slide(b + footer(23)) + note([
    "Four projects, one per two-week phase, each small enough to finish and hard enough to teach something.",
    "The MLP by hand is non-negotiable: it is the moment backprop stops being a formula and becomes code you wrote.",
    "The last one is the payoff — fine-tuning puts attention, embeddings, cross-entropy and Adam in one repository.",
])

# ---------------------------------------------------------------- 25 glossary
b = kicker("REFERENCE  ·  GLOSSARY", DIM) + title("Twelve words that come up constantly")
left = [
    ("Tensor", "a block of numbers with a shape"),
    ("Parameter", "a number the model learns"),
    ("Gradient", "the slope of the loss per parameter"),
    ("Epoch", "one full pass over the dataset"),
    ("Batch", "the slice of data per step"),
    ("Learning rate", "how far you move per step"),
]
right = [
    ("Logits", "raw scores before softmax"),
    ("Softmax", "turns scores into probabilities"),
    ("Cross-entropy", "negative log-likelihood of the label"),
    ("Embedding", "a learned vector for a token"),
    ("Attention", "weighted lookup by similarity"),
    ("Inference", "running a trained model"),
]
y = 148
for term, desc in left:
    b += text(64, y, 380, 26, [para(term)], size=18, color=INK, bold=True)
    b += text(64, y + 26, 380, 26, [para(desc)], size=18, color=MUTED)
    y += 56
y = 148
for term, desc in right:
    b += text(516, y, 380, 26, [para(term)], size=18, color=INK, bold=True)
    b += text(516, y + 26, 380, 26, [para(desc)], size=18, color=MUTED)
    y += 56
PAGES[25] = slide(b + footer(25)) + note([
    "Keep this page open while you read code. Every term here appears in the first hour of any real repository.",
    "Logits and softmax are the pair that confuses beginners most: the model outputs scores, and softmax is just a way of turning scores into a distribution.",
    "A residual connection is not a detail — it is the reason very deep networks can be trained at all.",
])

# ---------------------------------------------------------------- assemble
REMIX = {1: 1, 2: 2, 3: 3, 4: 5, 5: 8, 6: 9, 7: 12, 8: 15, 9: 18, 10: 21, 11: 24, 12: 26}

def renum(xml, n):
    return re.sub(r'(<shape type="text" topLeftX="796"[^>]*>(?:(?!</shape>).)*?<p>)\d{2}(</p>)',
                  lambda m: m.group(1) + f"{n:02d}" + m.group(2), xml, flags=re.S)

for old, new in REMIX.items():
    PAGES[new] = renum(gen.PAGES[old], new)

missing = [n for n in range(1, 27) if n not in PAGES]
assert not missing, f"missing pages: {missing}"

outdir = os.path.dirname(os.path.abspath(__file__))
for n in sorted(PAGES):
    with open(os.path.join(outdir, f"slide-{n:02d}.xml"), "w", encoding="utf-8") as f:
        f.write(PAGES[n])
print("wrote", len(PAGES), "pages")
