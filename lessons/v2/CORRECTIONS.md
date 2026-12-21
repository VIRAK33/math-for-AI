# Mathematical Corrections and Clarifications in the v2 Pilots

The v2 pilots were written from the v1 sheets and their checks, with independent numerical
verification. That process exposed several places where a v1 statement was ambiguous, used a
different convention from its own solution, or was wrong.

**Status: backported.** The corrections below have been applied to the original four-page
`lessons/lesson-01.tex`, `lesson-17.tex`, `lesson-21.tex`, and `lesson-28.tex` (where applicable),
with matching assertions added to checks S01, S17, S21, and S28. The 134-page book was rebuilt,
the affected lessons still occupy four pages each, and all 31 checks pass. This file remains the
record of what changed and why.

## Lesson 01 — Transformer-block parameter count

**v1 issue.** The v1 transformer example counted attention with
`4 × (512·64 + 64) = 131,328`, although one `512 × 256` projection already has that size. It then
treated the second feed-forward matrix as having the same number of parameters as the first,
ignoring the different bias sizes.

**v2 correction.** With the explicit convention `h = 4`, `d_h = 64`, and no linear biases:

- `Q`, `K`, `V`: `3 × (512·256 + 256) = 393,984`;
- output projection `W_O`: `256·512 + 512 = 131,584`;
- attention subtotal: `525,568`;
- feed-forward up and down projections: `1,050,624 + 1,049,088 = 2,099,712`;
- two LayerNorm scale/shift pairs: `2 × 2·512 = 2,048`;
- total: `2,627,328`.

Lesson 01 v2 includes this row-by-row audit. The original `build/checks/s01.py` remains green.

## Lesson 17 — Label smoothing and the entropy floor

**v1 issue 1: two smoothing conventions.** The v1 prose defines exclusive smoothing
`q_y = 1 − ε`, `q_k = ε/(K − 1)` for `k ≠ y`. Its Exercise 4 solution instead uses inclusive
smoothing `q = (1 − ε)y + ε/K`, giving `(0.92, 0.02, …, 0.02)` for `K = 5`, `ε = 0.1`.

**v2 correction.** Both conventions are named and derived. For `K = 5` and `ε = 0.1`:

- inclusive target: minimum loss `H(q) = 0.389673`;
- exclusive target: minimum loss `H(q) = 0.463712`.

The two values must not be mixed. Lesson 17 v2 uses the inclusive convention when matching the
v1 value `0.390`, and states the convention explicitly.

**v1 issue 2: the entropy floor.** The v1 claim that “no model can score below `0.693` on this
dataset” needs its assumption. The bound is valid for a target-only model or for fixed targets,
because then the prediction is a marginal distribution `p(y)`. A feature-aware conditional model
`p(y | x)` can score below the marginal entropy `H(q)`; on a perfectly predictable 50/50 dataset
it can reach zero loss. Lesson 17 v2 states the condition under which the floor applies.

## Lesson 21 — Stationary points and step sizes

**v1 issue 1: a non-stationary point called a saddle.** The v1 Exercise 3 asks for the Hessian of
`f(w₁, w₂) = w₁² w₂` at `(1,1)` and labels it a saddle. Its gradient is
`(2w₁w₂, w₁²) = (2,1) ≠ 0` at `(1,1)`, so `(1,1)` is not a stationary point and is not a saddle
under the second-order definition. The stationary set is `w₁ = 0`.

**v1 issue 2: “largest stable step”.** For maximum curvature `λ_max`, the stability boundary is
`η = 2/λ_max`. For curvatures `1` and `100`, that is `η = 0.02`, not `2/(1 + 100) ≈ 0.0198`.
The value `2/(λ_max + λ_min)` is the **optimal balanced step**: it gives the minimax contraction
factor `(κ − 1)/(κ + 1)`, rather than merely sitting at the edge of stability.

**v1 issue 3: random-matrix probability.** The v1 statement that the probability all `n`
eigenvalues are positive is “about `2⁻ⁿ`” omits the ensemble. Lesson 21 v2 replaces it with
explicit seeded Monte Carlo estimates for the Gaussian Orthogonal Ensemble: approximately
`0.146` for `n = 2`, `0.0247` for `n = 3`, and `0.00265` for `n = 4`. The script asserts the
seeded values and prints them on every run.

## Lesson 28 — Masking and parameter-count clarifications

These are clarifications rather than contradictions:

- A mask must be applied to the **scores before softmax**. Setting weights to zero after softmax
  both leaves rows unnormalised and allows later edits to influence earlier positions.
- Writing an exact `−∞` mask gives exactly zero weights. A large finite negative constant gives
  only approximately zero weights and can still leak a small amount of future information.
- The default `135,808` count depends on untied embeddings and a head with no bias.
  With a tied head the count is `119,424`; adding biases to all six block linear maps and the
  head gives `137,216`; omitting the five LayerNorm biases subtracts `320`.

Lesson 28 v2 distinguishes each case and quantifies the sensitivity of the count.
