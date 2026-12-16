# -*- coding: utf-8 -*-
"""Generate slide XML for 'Math for AI' deck."""
import os

BG = "rgb(12,16,22)"
INK = "rgb(237,242,247)"
MUTED = "rgb(143,161,179)"
DIM = "rgb(96,112,128)"
CYAN = "rgb(88,196,221)"
AMBER = "rgb(245,185,66)"
CORAL = "rgb(240,101,111)"
GREEN = "rgb(123,201,111)"

SANS = "Inter"
MONO = "Roboto Mono"

PAGES = {}

def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

def text(x, y, w, h, paras, size=20, color=INK, font=SANS, bold=False,
         align="left", spacing=1.45, ls=0, wrap=True):
    inner = "".join(p for p in paras)
    return (
        f'<shape type="text" topLeftX="{x}" topLeftY="{y}" width="{w}" height="{h}">'
        f'<content textType="body" fontSize="{size}" fontFamily="{font}" color="{color}" '
        f'textAlign="{align}" lineSpacing="multiple:{spacing}" letterSpacing="{ls}" '
        f'wrap="{str(wrap).lower()}"' + (' bold="true"' if bold else "") + ">"
        + inner + "</content></shape>"
    )

def para(s, size=None, color=None, font=None, bold=False, spacing=None):
    attrs = ""
    if size: attrs += f' fontSize="{size}"'
    if color: attrs += f' color="{color}"'
    if font: attrs += f' fontFamily="{font}"'
    if bold: attrs += ' bold="true"'
    if spacing: attrs += f' lineSpacing="multiple:{spacing}"'
    if attrs:
        return f"<p><span{attrs}>{esc(s)}</span></p>"
    return f"<p>{esc(s)}</p>"

def line(x1, y1, x2, y2, color=DIM, w=1, dash="solid"):
    return (f'<line startX="{x1}" startY="{y1}" endX="{x2}" endY="{y2}">'
            f'<border color="{color}" width="{w}" dashArray="{dash}"/></line>')

def img(token, x, y, w, h):
    return f'<img src="{token}" topLeftX="{x}" topLeftY="{y}" width="{w}" height="{h}"/>'

def chrome(kicker, color, pageno):
    out = ""
    out += text(64, 40, 700, 26, [para(kicker)], size=18, color=color, font=MONO, ls=1.2)
    out += line(64, 486, 896, 486, DIM, 1)
    out += text(64, 496, 400, 26, [para("MATH FOR AI")], size=18, color=DIM, font=MONO, ls=1)
    out += text(796, 496, 100, 26, [para(f"{pageno:02d}")], size=18, color=DIM,
                font=MONO, align="right")
    return out

class Slide(str):
    def __add__(self, other):
        return str(self)[:-len("</slide>")] + str(other) + "</slide>"

def slide(body):
    return Slide('<slide xmlns="https://www.larkoffice.com/sml/2.0">'
                 f'<style><fill><fillColor color="{BG}"/></fill></style>'
                 f'<data>{body}</data></slide>')

def note(sentences):
    ps = "".join(f"<p>{esc(s)}</p>" for s in sentences)
    return f'<note><content textType="body" fontSize="18">{ps}</content></note>'

# ---------------------------------------------------------------- 01 cover
b = ""
b += img("YwNKbGt73oDJwExjT7KcOnHm6st", 0, 0, 960, 540)
b += text(64, 116, 640, 26, [para("MATH FOR AI  ·  A VISUAL PATH")], size=18, color=CYAN, font=MONO, ls=1.4)
b += text(64, 152, 640, 130, [para("The Math You Need", 44, INK, SANS, True),
                              para("to Actually Build AI", 44, INK, SANS, True)],
          size=44, color=INK, bold=True, spacing=1.2)
b += text(64, 312, 520, 90, [para("Four pillars, in the right order, with the free resources that actually teach them.")],
          size=20, color=MUTED, spacing=1.5)
b += text(64, 414, 600, 28, [para("vectors → gradients → distributions → descent")],
          size=18, color=AMBER, font=MONO, ls=0.4)
PAGES[1] = slide(b) + note([
    "Most people fail at AI math because they study it in the wrong order, not because it is hard.",
    "This deck is one path through four topics, and each page maps a concept to where it shows up in a real model.",
    "Every resource in here is free and online. Nothing on the list costs money.",
])

# ---------------------------------------------------------------- 02 why
b = chrome("WHY THIS ORDER", AMBER, 2)
b += text(64, 78, 830, 60, [para("Every model is three familiar operations")], size=36, color=INK, bold=True, spacing=1.15)
rows = [
    ("01", CYAN, "A matrix multiply", "A layer, an embedding, an attention score — one operation."),
    ("02", AMBER, "A gradient", "The only mechanism by which a model changes at all."),
    ("03", CORAL, "A probability", "Why outputs are distributions and losses are likelihoods."),
]
y = 194
for num, col, head, sub in rows:
    b += text(64, y, 60, 40, [para(num)], size=28, color=col, font=MONO, bold=True)
    b += text(128, y - 4, 760, 34, [para(head)], size=24, color=INK, bold=True)
    b += text(128, y + 32, 760, 32, [para(sub)], size=18, color=MUTED, spacing=1.3)
    y += 86
    if num != "03":
        b += line(64, y - 18, 896, y - 18, DIM, 1)
b += text(64, 452, 830, 30, [para("Get these three right, and the rest is engineering.")],
          size=20, color=AMBER, bold=True)
PAGES[2] = slide(b) + note([
    "Before the topics, here is the claim the whole deck rests on: a modern model is matrix multiplication, plus gradients, plus probability.",
    "When you read that a transformer has attention heads, it is still a matrix multiply with a softmax on top.",
    "So the four pillars are not prerequisites invented by teachers — they are literally the operations inside the model.",
])

# ---------------------------------------------------------------- 03 map
b = chrome("THE MAP", CYAN, 3)
b += text(64, 78, 830, 60, [para("Four pillars, one order")], size=36, color=INK, bold=True)
pillars = [
    ("1", "Linear Algebra", "Weeks 1–2", CYAN, "Space, direction, transformation."),
    ("2", "Calculus", "Weeks 3–4", AMBER, "Change, and how it flows backwards."),
    ("3", "Probability", "Weeks 5–6", CORAL, "Uncertainty, likelihood, distributions."),
    ("4", "Optimization", "Weeks 6–8", GREEN, "How a surface gets descended."),
]
y = 172
for num, name, weeks, col, desc in pillars:
    b += text(64, y, 44, 40, [para(num)], size=30, color=col, font=MONO, bold=True)
    b += text(120, y + 2, 250, 36, [para(name)], size=24, color=INK, bold=True)
    b += text(404, y + 4, 356, 32, [para(desc)], size=18, color=MUTED)
    b += text(776, y + 4, 120, 30, [para(weeks)], size=18, color=col, font=MONO, align="right")
    y += 68
    b += line(64, y - 18, 896, y - 18, DIM, 1)
b += text(64, 448, 830, 30, [para("Alongside, not before:  information theory  ·  numerical stability")],
          size=18, color=DIM)
PAGES[3] = slide(b) + note([
    "Here is the order, and the reason for it: each pillar is used by the next one.",
    "Linear algebra gives you the objects, calculus tells you how they respond to change, probability gives you the objective, optimization spends the rest of the time minimizing it.",
    "Information theory and numerical stability ride along — you pick them up as you code, not as a separate course.",
])

# ---------------------------------------------------------------- 04 linear algebra
b = chrome("01  LINEAR ALGEBRA", CYAN, 4)
b += text(64, 78, 830, 60, [para("A matrix is an action, not a table")], size=36, color=INK, bold=True)
b += text(64, 150, 416, 250, [
    para("A vector is a point in space — direction and length."),
    para("A matrix moves that whole space at once."),
    para("Two matrices in a row move it twice."),
], size=20, color=INK, spacing=1.5)
b += text(64, 408, 416, 56, [para("Read: MML, Ch. 2–4")], size=18, color=CYAN)
b += img("Cqicbw5JyoaTQ5x49iRccYJo63c", 516, 148, 380, 285)
b += text(516, 442, 380, 30, [para("The grid is the thing being moved")], size=18, color=MUTED)
PAGES[4] = slide(b) + note([
    "Look at the picture first: the grid is not decoration, it is the thing the matrix acts on.",
    "One matrix turns the square grid into that slanted one, and the highlighted cell is what one unit becomes afterwards.",
    "If you can see a matrix as a motion, eigenvalues and SVD stop being mysterious — they describe the directions that only stretch.",
])

# ---------------------------------------------------------------- 05 payoffs
b = chrome("01  LINEAR ALGEBRA  ·  WHERE IT PAYS OFF", CYAN, 5)
b += text(500, 78, 400, 80, [para("One idea, three payoffs")], size=32, color=INK, bold=True, spacing=1.2)
b += img("H3gvbsXlYorYCExmxXrctTlj6Kd", 64, 148, 380, 285)
b += text(64, 442, 380, 30, [para("Meaning as direction in a space")], size=18, color=MUTED)
items = [
    ("Embeddings", "A word becomes a direction; similar meanings point the same way."),
    ("Attention", "A dot product scores how much one token should listen to another."),
    ("SVD and LoRA", "Keep the few directions that carry the signal; drop the rest."),
]
y = 176
for head, sub in items:
    b += text(500, y, 396, 30, [para(head)], size=21, color=CYAN, bold=True)
    b += text(500, y + 32, 396, 62, [para(sub)], size=18, color=MUTED, spacing=1.4)
    y += 98
PAGES[5] = slide(b) + note([
    "This is the page to remember when linear algebra feels abstract: it is the reason a model can represent meaning at all.",
    "An embedding is a point, attention is a dot product, and low-rank adaptation is a truncated SVD in disguise.",
    "All three are the same skill — seeing a matrix as a transformation of a space.",
])

# ---------------------------------------------------------------- 06 calculus
b = chrome("02  CALCULUS", AMBER, 6)
b += text(64, 78, 830, 60, [para("One rule does all the work")], size=36, color=INK, bold=True)
b += text(64, 150, 416, 250, [
    para("A derivative says which way the output moves."),
    para("Chain that rule through the layers, backwards."),
    para("That backward pass is backpropagation."),
], size=20, color=INK, spacing=1.5)
b += text(64, 408, 416, 56, [para("Differentiate a composition,<br/>and you can train a network.")],
          size=18, color=AMBER, spacing=1.5)
b += img("B8ymbpKMfokUUKxg94hc4YJU6Gb", 516, 148, 380, 285)
b += text(516, 442, 380, 30, [para("Error flowing back through layers")], size=18, color=MUTED)
PAGES[6] = slide(b) + note([
    "Calculus has a reputation for being the hard one, but for AI you need exactly one idea: how a change propagates through a chain of functions.",
    "Forward pass computes the output; backward pass asks, for every weight, how much the loss would move if I nudged it.",
    "Once you have written that by hand for a two-layer network, no framework looks like a black box again.",
])

# ---------------------------------------------------------------- 07 probability
b = chrome("03  PROBABILITY", CORAL, 7)
b += text(64, 78, 830, 60, [para("Losses are likelihoods in disguise")], size=36, color=INK, bold=True)
b += text(64, 150, 416, 250, [
    para("A model outputs a distribution, not an answer."),
    para("Maximum likelihood turns fitting into a formula."),
    para("Cross-entropy is that formula for the right answer."),
], size=20, color=INK, spacing=1.5)
b += text(64, 408, 416, 56, [para("Minimize it and the observed data<br/>becomes most probable.")],
          size=18, color=CORAL, spacing=1.5)
b += img("L3hBbLTXAo0EFlxQcTEc0VbC680", 516, 148, 380, 285)
b += text(516, 442, 380, 30, [para("Same data, three explanations")], size=18, color=MUTED)
PAGES[7] = slide(b) + note([
    "Every time you see a softmax and a cross-entropy loss, you are looking at a likelihood.",
    "People often memorize loss functions and never learn why that particular one is used. This page is the why.",
    "Learn distributions, expectation and maximum likelihood, and every loss in the field becomes readable.",
])

# ---------------------------------------------------------------- 08 optimization
b = chrome("04  OPTIMIZATION", GREEN, 8)
b += text(64, 78, 830, 60, [para("Training is walking downhill in the dark")], size=36, color=INK, bold=True)
b += text(64, 150, 416, 250, [
    para("The loss is a surface you never see."),
    para("Gradient descent steps against the local slope."),
    para("The learning rate decides how big each step is."),
], size=20, color=INK, spacing=1.5)
b += text(64, 408, 416, 56, [para("Too big diverges; too small never arrives.")],
          size=18, color=GREEN, spacing=1.5)
b += img("QfTZbrE6roImiuxL1hhclKf76Jh", 516, 148, 380, 285)
b += text(516, 442, 380, 30, [para("Each step reads one local slope")], size=18, color=MUTED)
PAGES[8] = slide(b) + note([
    "Optimization is where the previous three pillars get spent.",
    "The surface is built from matrix operations, its slope is the gradient from calculus, and the objective came from a likelihood.",
    "Practically you need convexity to know when a problem is safe, and learning-rate intuition to know why training explodes.",
])

# ---------------------------------------------------------------- 09 supports
b = chrome("ALONGSIDE  ·  TWO QUIETER SKILLS", DIM, 9)
b += text(64, 78, 590, 90, [para("The skills behind working and broken")], size=32, color=INK, bold=True, spacing=1.2)
b += text(64, 176, 400, 32, [para("Information theory")], size=21, color=AMBER, bold=True)
b += text(64, 212, 400, 88, [para("Entropy, cross-entropy, KL divergence — the units your loss is measured in.")],
          size=18, color=MUTED, spacing=1.4)
b += text(64, 310, 400, 32, [para("Numerical stability")], size=21, color=AMBER, bold=True)
b += text(64, 346, 400, 90, [para("Floating point, log-sum-exp, gradient clipping — why a loss goes NaN at step 300.")],
          size=18, color=MUTED, spacing=1.4)
b += img("U2atbdtaOorRJrxoAZHcKscA6Ng", 520, 148, 376, 282)
b += text(520, 442, 376, 30, [para("The gap between two distributions")], size=18, color=MUTED)
PAGES[9] = slide(b) + note([
    "These two never get a course of their own, and they are the usual reason a model that should work does not.",
    "KL divergence measures how far one distribution is from another — that number underlies variational autoencoders and distillation.",
    "Numerical stability is unglamorous: overflow in a softmax, a diverging loss, a dead gradient. Learn the fixes once and stop losing days.",
])

# ---------------------------------------------------------------- 10 roadmap
b = chrome("THE PLAN", CYAN, 10)
b += text(64, 78, 830, 60, [para("Eight weeks, one pillar at a time")], size=36, color=INK, bold=True)
cols = [
    ("WEEK 1–2", "Watch  3B1B: Linear Algebra", "Read  MML Ch. 2–4", "Build  matrix multiply by hand"),
    ("WEEK 3–4", "Watch  3B1B: Calculus", "Read  MML Ch. 5", "Build  numeric gradient check"),
    ("WEEK 5–6", "Watch  Stat 110 lectures", "Read  Stat 110 Ch. 1–4", "Build  sample and fit a distribution"),
    ("WEEK 7–8", "Watch  EE364a slides", "Read  Boyd, Ch. 1–5", "Build  gradient descent from scratch"),
]
x = 64
for head, w1, w2, w3 in cols:
    b += line(x, 176, x + 196, 176, CYAN, 2)
    b += text(x, 186, 196, 28, [para(head)], size=18, color=CYAN, font=MONO, bold=True, ls=0.6)
    b += text(x, 228, 196, 60, [para(w1)], size=18, color=INK, spacing=1.35)
    b += text(x, 290, 196, 60, [para(w2)], size=18, color=INK, spacing=1.35)
    b += text(x, 352, 196, 88, [para(w3)], size=18, color=AMBER, spacing=1.35)
    x += 208
b += line(64, 452, 896, 452, DIM, 1)
b += text(64, 458, 830, 28, [para("The build line is the checkpoint: if you cannot build it, the week is not done.")],
          size=18, color=MUTED)
PAGES[10] = slide(b) + note([
    "This is the schedule I would actually follow, and the third row is the part people skip.",
    "Reading and watching feel productive, but the build line is what tells you whether you understood.",
    "If a build task takes three days, keep going. That is the learning, not a delay.",
])

# ---------------------------------------------------------------- 11 resources
b = chrome("THE SHELF", CYAN, 11)
b += text(64, 78, 830, 60, [para("Six resources, all free")], size=36, color=INK, bold=True)
left = [
    ("3Blue1Brown", "Essence of Linear Algebra and Calculus. Watch before reading.", CYAN, None),
    ("Mathematics for Machine Learning", "Ch. 2–6, the spine of this deck. Free PDF at mml-book.github.io.", CYAN, "[1]"),
    ("MIT 18.06, Strang", "If you want a real course with lectures and problem sets.", CYAN, None),
]
right = [
    ("Stat 110, Blitzstein", "Probability: free book plus 34 hours of lecture, with solutions.", CORAL, "[2]"),
    ("Convex Optimization, Boyd", "Ch. 1–5 only. A reference to consult, not a book to finish.", GREEN, "[3]"),
    ("ProbML and d2l.ai", "The bridge from theory to working code; both free online.", AMBER, "[4]"),
]
y = 160
for name, desc, col, cit in left:
    if cit:
        b += f"<!-- citation: {cit} -->"
    b += text(64, y, 380, 28, [para(name)], size=20, color=col, bold=True)
    b += text(64, y + 30, 372, 78, [para(desc)], size=18, color=MUTED, spacing=1.35)
    y += 104
y = 160
for name, desc, col, cit in right:
    if cit:
        b += f"<!-- citation: {cit} -->"
    b += text(516, y, 380, 28, [para(name)], size=20, color=col, bold=True)
    b += text(516, y + 30, 372, 78, [para(desc)], size=18, color=MUTED, spacing=1.35)
    y += 104
PAGES[11] = slide(b) + note([
    "Six items. The first is a warm-up, the second is the spine, and the rest are depth you add only when you need it.",
    "The temptation is to collect more resources. Resist it: this list is deliberately short.",
    "Every title here is legally free to read online, most as a full PDF.",
])

# ---------------------------------------------------------------- 12 close
b = chrome("HOW TO ACTUALLY DO THIS", AMBER, 12)
b += text(64, 78, 700, 80, [para("Build first. Fill the gaps as they block you.")], size=32, color=INK, bold=True, spacing=1.2)
rules = [
    ("Implement backprop in NumPy.", "Two days of work, then it clicks."),
    ("Start a project at week four.", "Not week nine; code finds the gaps."),
    ("Go back one page, not one book.", "Depth comes from the problem."),
]
y = 168
for head, sub in rules:
    b += text(64, y, 430, 28, [para(head)], size=19, color=INK, bold=True)
    b += text(64, y + 28, 430, 28, [para(sub)], size=18, color=MUTED, spacing=1.35)
    y += 76
b += img("QSZ5bcV0HooLQMxpMCNc5Igp6Gb", 520, 168, 376, 212)
b += text(64, 424, 830, 50, [para("Math is not the entrance exam for AI. It is the tool you pick up while building.")],
          size=20, color=AMBER, bold=True, spacing=1.35)
PAGES[12] = slide(b) + note([
    "One closing instruction, and it decides whether any of this sticks.",
    "Do not finish the math before you start building. Get to working level on the first two pillars, then build something small and let the failures teach you.",
    "Every strong ML engineer I know learned the math this way: in the middle of a problem that needed it.",
])

outdir = os.path.dirname(os.path.abspath(__file__))
for n, xml in PAGES.items():
    with open(os.path.join(outdir, f"slide-{n:02d}.xml"), "w", encoding="utf-8") as f:
        f.write(xml)
print("wrote", len(PAGES), "pages")
