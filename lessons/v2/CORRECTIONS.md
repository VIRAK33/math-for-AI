# Mathematical Corrections and Clarifications in the v2 Redesign

The v2 pilots were written from the v1 sheets and their checks, with independent numerical
verification. That process exposed several places where a v1 statement was ambiguous, used a
different convention from its own solution, or was wrong.

**Status: corrections backported.** The corrections to Lessons 01, 17, 21, 28 (pilot) and
Lessons 02–06 (Batch 1) have been applied to the original four-page `lessons/` sources, with
matching assertions added to checks S01–S06, S17, S21, and S28. The clarifications for Lessons
07 and 08 are already incorporated in their v2 treatments and are recorded below for a future v1
copyedit; they do not change a v1 numerical result. The 134-page book was rebuilt, the affected
lessons still occupy four pages each, and all 31 checks pass. This file remains the record of
what changed and why.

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

## Batch 1 findings — Lessons 02–06 (backported)

**Lesson 02 — shear direction, area, and Exercise 1.**

- `P` has columns `e₁, e₁ + e₂, e₃`, so `P(x,y,z) = (x+y, y, z)`: it adds the second coordinate
  to the first, not the first to the second.
- `det P = 1` preserves volume and areas in horizontal slices, not every area. The unit square
  in the `e₂e₃` plane maps to a rectangle of area `√2`.
- The Exercise 1 image of `(2,−1)` is `(3,0)`, not `(3,4)`. Both direct multiplication and
  `2a₁ − a₂` give `(3,0)`; the old value came from a sign slip.

**Lesson 03 — scaling assumptions, rank count, LoRA, and tying.**

- Dividing scores by `√d` is calibrated for independent zero-mean, unit-variance coordinates:
  `Var(q·k) = d`, so the scaled dot product has unit variance. It is not an argument about
  unit-normalised vectors, which already have dot-product standard deviation about `1/√d`.
- For `T = 4`, `d = 8`, `QKᵀ` has `d = 8` rank-one feature outer products, not four; the row
  count only gives the trivial `rank ≤ T` bound. The rank bound is `rank(QKᵀ) ≤ min(T, d)`.
- A LoRA update `ΔW = UVᵀ` is generally dense, not “504 untouched directions”. Its rank is at
  most `r = 8`, its kernel has dimension at least `512 − 8 = 504`, and outputs change only in an
  at-most-8-dimensional column space. At initialisation `B = 0` gives `ΔW = 0` (rank 0); a
  generic full-rank factor gives rank `r`.
- Tying embeddings and the head halves the embedding-plus-head **pair** `2Vd`, not the embedding
  table itself. For `V = 50,257`, `d = 512`: table `25,731,584`; pair `51,463,168`; tied total
  `63,535,616` (table 40.5%); untied total `89,267,200` (table 28.8%, pair 57.7%).

**Lesson 04 — power iteration, gating, and spectral radius.**

- The old power-iteration iterates after `u₁` did not satisfy `uₖ₊₁ = Auₖ/‖Auₖ‖`. Corrected:
  `u₂ = (0.780869, 0.624695)`, `u₃ = (0.732793, 0.680451)`, `u₄ = (0.715782, 0.698324)`,
  `u₅ = (0.710011, 0.704191)`, with closed form `uₖ ∝ (3ᵏ + 1, 3ᵏ − 1)`.
- Gating does not imply the recurrent weight matrix `W` is near the identity. It creates
  data-dependent paths whose Jacobian products can stay near identity; residual connections add
  an identity path. The spectral-radius statement was qualified accordingly.
- Spectral radius `ρ(A) = maxᵢ|λᵢ|` is an asymptotic rate; spectral norm `σ_max(A)` bounds
  one-step amplification. For `N = [[0.9,5],[0,0.9]]`, `ρ(N) = 0.9`, `σ_max(N) ≈ 5.16`, and
  `‖N⁹‖₂ ≈ 19.38`.

**Lesson 05 — column spaces, PCA data, energy, and zero singular values.**

- `A` and `AᵀA` do **not** have the same column space in general. The correct identity is
  `col(AᵀA) = col(Aᵀ) = row(A)`, with `rank(AᵀA) = rank(A)` from
  `null(AᵀA) = null(A)`. Counterexample: `A = e₁e₂ᵀ`.
- The four PCA points `(0,0), (1,1), (2,2), (3,3)` are exactly collinear; the false “plus a
  little noise” wording was removed. The v2 lesson adds a separate noisy cloud.
- “90%” concerns 90% of the **squared Frobenius energy**, not 90% of entries. The rank-1 example
  retains `90%` of energy while its relative Frobenius error is `√0.1 ≈ 31.6%`.
- Zero singular values are handled explicitly: `‖Avᵢ‖² = vᵢᵀAᵀAvᵢ = λᵢ = 0` implies `Avᵢ = 0`.
  LoRA rank is 0 at zero initialisation, not `r`.
- Claims about spectra, compression, and adapters were qualified as task- and data-dependent.

**Lesson 06 — attention scaling, contrastive numbers, parameter convention.**

- The `√d_k` derivation now uses i.i.d. zero-mean unit-variance coordinates:
  `Var(q·k) = d_k`, so scaled scores have unit variance. Unit-normalised vectors already have
  standard deviation roughly `1/√d_k`; dividing them again by `√d_k` over-flattens scores.
- In the contrastive example with `s₊ = 0.5`, the correct values are
  `p₊ = 0.880090`, `L = 0.127731` nats, loss ratio `18.894×`, and positive-gradient magnitude
  `17.797×` larger (from `0.067376` to `1.199098`), not `0.876`, `0.132`, and `11×`.
- Projection parameters are `4d² = 1,048,576` bias-free and `4d² + 4d = 1,050,624 ≈ 1.05M`
  with one bias per projection. The bias convention is now explicit.
- The overstated claim that softmax is the “unique construction” satisfying the listed
  properties was replaced by a statement of the properties themselves.

## Batch 1 clarifications — Lessons 07–08 (recorded, no v1 numeric defect)

**Lesson 07.** Clarify that the `tanh` per-coordinate depth factor is `∏ᵢ(1−aᵢ²)`, while
`n = 512` enters the determinant `0.75⁵¹²`; the two should not be conflated. A batch-mean loss
already carries its `1/B` inside per-example sensitivities, whereas a sum genuinely accumulates
factor `B`; the reduction determines the claim. State Jacobian conventions explicitly
(output-by-input, gradients as columns, `gₓ = Jᵀg_y`, `J_{f∘g} = J_fJ_g`) and distinguish forward
`O(h)` from central `O(h²)` finite differences plus round-off `ε/h`.

**Lesson 08.** At a maximum, `max(x₁,…,xₙ)` has gradient `eⱼ` only when the maximiser is unique;
at ties the subdifferential is the convex hull of active one-hot vectors. ReLU at zero has
subgradient interval `[0,1]` and `|x|` has `[−1,1]`; these intervals are not derivative values.
Central finite differences at kinks have no universal factor-of-two mismatch (values depend on
the function). The log-derivative identity `(log f)′ = f′/f` requires `f > 0`; at zeros use the
product rule. `σ′(0) = 1/4` is the saturation maximum, and float64 overflow begins near `exp(709)`.
For losses, BCE with logits cancels `p(1−p)`, and softmax cross-entropy has gradient `p − e_y`.
