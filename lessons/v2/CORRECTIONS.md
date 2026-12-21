# Mathematical Corrections and Clarifications in the v2 Redesign

The v2 pilots were written from the v1 sheets and their checks, with independent numerical
verification. That process exposed several places where a v1 statement was ambiguous, used a
different convention from its own solution, or was wrong.

**Status: corrections backported.** The corrections to Lessons 01, 17, 21, 28 (pilot),
Lessons 02–06 (Batch 1), Lessons 10–16, 18 (Batch 2), Lessons 19, 20, 22–26 (Batch 3), and
Lesson 29 (Batch 4) have been applied to the original four-page `lessons/` sources, with matching
assertions added to checks S01–S06, S10–S26, S28, and S29. Clarifications for Lessons 07, 08,
27, 30, and 31 are incorporated in their v2 treatments and recorded below for a future v1
copyedit; they do not change a v1 numerical result. Lesson 26’s de-thesised mini-project
replacement is likewise a v2 content change, not backported in this errata pass. The 134-page
book was rebuilt, the affected lessons still occupy four pages each, and all 31 checks pass.
This file remains the record of what changed and why.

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

## Batch 2 findings — Lessons 10–16 and 18

These corrections were found while converting Batch 2. They have been backported to the original
four-page sheets, with assertions added to checks S10–S16 and S18; the legacy book remains
134 pages.

**Lesson 10 — two-layer updates, exercise gradients, softmax VJP, initialisation.**

- In the worked update, the weight changes have the opposite sign from v1’s printed values:
  `W₁′ = [[2.02, −0.98], [1.02, 1.02]]`, `W₂′ = (1.02, 1.04)`, and re-forward gives
  `h′ = (1.04, 2.04)`, `ŷ′ = 3.1824`, `L′ = 1.65183488` (down from 2), not `L′ = 0.0052`.
- Exercise 1 has `∂L/∂W₁ = [[15, 5], [15, 5]]`, not `[[15, 5], [5, 5]]`.
- With step `η = 1`, the correct Exercise 2 intermediates are `W₁′ = [[4, 1], [3, 3]]`,
  `W₂′ = (3, 5)`, `h′ = (5, 6)`, `ŷ′ = 45`, `L′ = 800`; v1’s intermediate weights and `h` were
  wrong although `ŷ′` and the divergence survived.
- The softmax VJP is `p ⊙ (δ − (δ·p)1)`, not “`δ ⊙ p` then subtract its sum”. For
  `p = (.2, .3, .5)` and `δ = (1, 2, 3)`, the corrected result is `(−0.26, −0.09, 0.35)`;
  the literal v1 rule gives `(−2.1, −1.7, −0.8)`.
- The initialisation scaling numbers `5.12¹⁰` and `0.0512¹⁰` are variance factors; the
  amplitude/standard-deviation factors use the fifth power, `5.12⁵ ≈ 3518` and `3.52 × 10⁻⁷`.
  For a ReLU stack, the second-moment factors are half (`2.56` and `0.0256`); ReLU halves the
  second moment, not the centred variance (factor `1/2 − 1/(2π) ≈ 0.341`). He scaling
  `√(2/n_in)` preserves the second moment.

**Lesson 11 — gradient sign, LayerNorm VJP, L2, MSE conventions.**

- The gradient points uphill. It is the descent direction `−δ_z` that lowers the true logit and
  raises the others; the v1 sign sentence was reversed.
- LayerNorm backward is not just “subtract the mean of `δ`, divide by `σ`”. With
  `δ_x̂ = δ_y ⊙ γ`, the missing term is `−x̂ ⊙ mean(δ_x̂ ⊙ x̂) / σ`. Counterexample
  `x = (1,2,3)`, `γ = 1`, `β = 0`, `δ_y = (1,0,0)`: true gradient
  `(0.204124, −0.408248, 0.204124)` versus shorthand `(0.816497, −0.408248, −0.408248)`.
- Exercise 4’s answer was inconsistent: `‖W‖_F² = 50` with one entry `1` cannot have “the rest
  zero”. The `0.02` at `W_{kl} = 1` is correct; other entries are `2λW_{ij}`, and the penalty
  gradient has norm `0.02√50 = 0.141421`.
- Clarify that the softmax–CE gradient is componentwise bounded by 1, not bounded by 1 in norm
  (`‖δ_z‖₂ ≤ √2`, `‖δ_z‖₁ = 2(1 − p_y)`). MSE normalisations differ by a factor of 2 between
  keybox and table; name the convention. For `K > 2`, the sigmoid `p(1−p)` factor becomes
  `J = diag(p) − ppᵀ`, so MSE gradient is `2J(p − y)`. The batch `√2` learning-rate remark is
  a noise heuristic, not an identity (`η_mean = Bη_sum`, covariance `Σ_g/B` under i.i.d.).

**Lesson 12 — variance bounds, malformed table row, two-SE claim, affine variance.**

- `Var(X) = 1/12` for Uniform`[0,1]` is **not** a minimum variance. On `[0,1]`,
  `0 ≤ Var(X) ≤ 1/4` (maximum attained by Bernoulli(1/2)); point masses have variance 0.
  Uniform’s `1/12` is the maximum-entropy reference and a variance benchmark, not a floor.
- The summary-table row “Sum of dice” had mean 7 in the discrete column and variance `35/6` in
  the continuous column. Both belong to the discrete sum of two independent fair dice. The v2
  lesson replaces it with an explicit three-law table.
- “About 95% within two standard errors” lacks assumptions. For `n = 100`, `2σ/√n ≈ 0.34`:
  Chebyshev guarantees only `≥ 0.75`; the normal/CLT approximation gives `≈ 0.955`, exact
  enumeration `0.956778`. The 95% statement is a central-limit approximation.
- Variance is not “linear only for independent sums”: the exact rule is
  `Var(X + Y) = Var(X) + Var(Y) + 2Cov(X, Y)`; independence is sufficient, zero covariance
  already suffices for the sum rule, and `Var(aX + b) = a²Var(X)`.

**Lesson 13 — likelihood values, floor claim, uniform and Gaussian MLEs.**

- Five-trial Bernoulli log-likelihood: `3 ln 0.6 + 2 ln 0.4 = −3.3650583` (rounds to `−3.365`),
  not `−3.366`.
- Categorical counts `(5,3,2)`: `H(0.5, 0.3, 0.2) = 1.0296530` nats, total NLL `10.296530`,
  likelihood `3.375 × 10⁻⁵`; v1’s `0.947` nats was wrong.
- The “smallest loss any model can reach” is `H(q̂)` only for constant/marginal predictors;
  feature-aware conditional models can average below it.
- Uniform likelihood is not “no loss, only a constraint”: the NLL is `ln θ` per draw
  (`n ln θ` for `n` draws) on `θ ≥ maxᵢ yᵢ`; the boundary MLE is `maxᵢ yᵢ`. Its bias is
  **downward**, `E[θ̂] = nθ/(n + 1)` (`0.675` for `n = 3`, `θ = 0.9`), not upward.
- Gaussian learned variance cannot lower loss by inflating `σ` without limit:
  `N(v) = (n/2) ln(2πv) + S/(2v)` with `v̂ = S/n`. For `(2,4,4,6)`, `v = 2` gives `1.765512`
  nats/example versus `1.862086` at `v = 4`. Loss is unbounded only as `v → 0⁺` with zero
  residuals.

**Lesson 14 — grid orientation, table-operations claim, storage and factorisation.**

- With `x` right and `y` up, equal sums `x + y = s` have slope `−1` and run from **upper-left
  to lower-right**. Equal differences `x − y = s` run lower-left to upper-right. V1 reversed
  the orientation for equal-sum diagonals.
- Normalisation, marginalisation, and conditioning are the three basic table operations, not
  “every probability question in some order”: expectations, variances, and covariances are
  weighted sums built from them; independence is a separate product test.
- A `10 × 10` joint table has 100 cells and 99 free parameters and **can** be stored exactly.
  The exponential growth is `Kⁿ` cells (`2ⁿ − 1` free parameters for binary variables).
  Factorisation `p(x,y) = p_X(x)p_{Y|x}(y|x)` is an exact rewriting, not a parameter saving by
  itself; savings need independence, conditional independence, or parameter sharing. An
  autoregressive output layer parameterises conditionals, not an arbitrary joint table; one
  softmax outputs a categorical distribution.

**Lesson 15 — rounding inconsistency, logistic weights, prevalence qualification.**

- In Step 4, `P(free) = 0.21 + 0.035 = 0.245` is inconsistent with a rounding explanation for
  `0.25`: the table gives `p(free|ham) = 4/70 ≈ 5.714%`, evidence `0.25`, posterior `0.84`.
  A 5% rate is a different scenario giving evidence `0.245` and posterior `6/7 ≈ 0.857`.
  V2 labels both scenarios separately.
- A binary feature’s logistic-regression slope is the log-likelihood ratio and its intercept is
  the log-prior odds; v1’s “weight is, up to a constant, the log-likelihood ratio” was imprecise.
- Precision is prevalence-dependent and incomplete without prevalence; reporting precision
  alone is not “meaningless”. The 95%-specificity classifier analogy requires stating its
  sensitivity (99%) and prevalence (1%). State that `1.79` is a natural-log value.

**Lesson 16 — interval coverage, two-run comparison, temperature effect.**

- Two standard errors give **95.45%** under normality, not exactly 95%; `1.964 SE` gives 95%.
  Chebyshev guarantees only 75% at 2 SE.
- Comparing two independent runs by one run’s SE is wrong. With `n = 100`, `SE_diff = √2·0.05 =
  0.0707` and the 95% margin is `0.139`; comparing on the same test set requires paired-difference
  SE. Non-significance is not equivalence. Exercise 3 uses `SE_diff = 0.02236` independent and
  `0.01581` paired (`ρ = 0.5`), not one-model `±1.96·SE = ±0.031`.
- Temperature “changes the variance, not the mean” is false for ordered labels with logits
  `(2,1,0)`: changing `T = 1` to `T = 2` moves ordered-label mean from `0.42479` to `0.67984`
  and variance from `0.42440` to `0.59030` (×1.391). The original `s16` check passes because it
  compares two `T = 1` means and tests only `v₂ > v₁`; it never asserts equal means across `T`.
- Dividing probabilities by `T` and renormalising cancels `T` exactly; it does not make variance
  “ten times too large”. Multiplying logits by `T = 2` gives the sharper `T = 0.5` row.
- Clarify assumptions: `E[X̄] = μ` needs equal means; `σ²/n` needs only uncorrelatedness;
  CLT needs independence or weak dependence; the interval needs a valid SE. A 95% CI is
  repeated-sampling coverage, not the probability for one realised interval. `s²` with `1/n`
  is biased by `(n − 1)/n`; `t` is exact only for normal data (skewed Gamma coverage 0.921 at
  `n = 5`, 0.945 at `n = 100`).

**Lesson 18 — entropy ceiling, KL signs, floors, code length, Gaussian penalty.**

- For `P(spam) = 0.3`, `H = 0.610864` nats (`0.881291` bits); `0.673012` nats is `H(0.4)`.
  From the Lesson 15 spam table, `I(free; spam) = 0.225753` nats (`0.325693` bits), bounded by
  `min(H(free), H(spam)) = min(0.562335, 0.610864) = 0.562335`.
- Individual KL summands can be negative. For `p = (0.5, 0.5)`, `q = (0.6, 0.4)`, terms are
  `−0.091161` and `+0.111572`, sum `0.020411`. Nonnegativity is a sum result (Gibbs/Jensen),
  not a term-by-term positivity claim.
- The floor “loss never falls below label entropy; below it means leakage/wrong split” holds
  only for fixed soft targets or input-independent predictors. A feature-aware predictor can
  reach `H(Y|X) = H(Y) − I(X;Y)`, which is below marginal `ln 2` and is 0 for deterministic
  labels; one-hot per-example floor is 0. A below-marginal loss is not by itself leakage evidence.
- The same qualification applies to “no model can do better than 0.693 nats on such labels”.
- Swapping `p` and `q` inside the sum gives `KL(q‖p) ≥ 0`, not a negative value. Negative
  results come from reversing only the log ratio (`Σp ln(q/p) = −KL(p‖q)`), missing weights, or
  unnormalised inputs. The v1 failure symptom was corrected.
- `KL(N(μ,σ²)‖N(0,1)) = ½(μ² + σ² − 1 − ln σ²)`, which penalises variance too (minimum at
  `σ = 1`); only with `σ` fixed at 1 does it reduce to `μ²/2`, an L2 penalty on the latent mean,
  not weight decay on network weights.
- Cross-entropy `H(p,q)` is the expected code length using a code built for `q`; KL
  `H(p,q) − H(p)` is only the excess over the optimal entropy `H(p)`.

V1 values `H(p) = ln 2`, `CE = 1.203973`, `KL(p‖q) = 0.510826`, `KL(q‖p) = 0.368064`,
Gaussian `μ²/2`, perplexities `9.974` and `50,000`, asymmetry, and the no-triangle example
were re-verified as correct.

## Batch 3 findings — Lessons 19, 20, 22–27

**Lesson 19 — stopping counts, divergence, stochastic noise floor.**

- For `f(w) = (w − 3)²`, `η = 0.1`, reaching `|e| < 0.4` takes **10** steps
  (`|e₉| = 0.402653 > 0.4`, `|e₁₀| = 0.322123`), and `|e| < 0.03` takes **21** steps
  (`|e₂₀| = 0.034588`, `|e₂₁| = 0.027670`), not 9 and 20.
- At `η = 1.1` the iterate grows with factor `−1.2`: `0, 6.6, −1.32, 8.184, −3.2208, 10.46496,
  −5.957952, …`, not `0, 6.6, 7.9, 9.5, …`.
- At `η = 1.1`, `w₅₀ = 3 − 3(1.2)⁵⁰ ≈ −27,298.31` is finite; binary64 overflow occurs near
  step **3,888**, not within 50 steps.
- The stochastic gradient noise floor is an expectation, not a pathwise bound. For
  `wₜ₊₁ = wₜ − η(μwₜ + noise)` with variance `σ²`, the stationary AR(1) variance is
  `v∞ = ησ² / [μ(2 − ημ)]`, and expected excess loss is
  `E[f(w∞) − f*] = ησ² / [2(2 − ημ)] ≈ ησ²/4` for `ημ ≪ 1`; divide both by batch size `B`
  for a batch mean. The old `ησ/μ` and `η²σ²/(2μ)` claims were removed.
- The local quadratic descent condition `η < 2‖g‖²/(gᵀHg)` requires `gᵀHg > 0`. If
  `gᵀHg ≤ 0`, the local quadratic model decreases for every `η > 0`.

**Lesson 20 — bias correction, Adam state, epsilon, naming.**

- Missing bias corrections make early steps **too large**, not too small. For constant `g > 0`,
  the uncorrected normalised step is too large by
  `(1 − β₁ᵗ)/√(1 − β₂ᵗ) = 3.162` at `t = 1` and peaks at **6.569** near `t = 12` for
  `β₁ = 0.9`, `β₂ = 0.999`. A `0.1η` first step occurs only if `v` is corrected while `m` is not.
- Adam state for 7B bf16 parameters is `m` and `v`, two parameter-sized tensors = **28 GB**.
  The old `42 GB` is gradient + `m` + `v` (or parameters + `m` + `v`); fp32 master weights with
  fp32 moments total **112 GB** before activations.
- Use `m̂/(√v̂ + ε)` — epsilon outside the square root — matching `s20.py` and PyTorch. The old
  keybox/table form `m̂/√(v̂ + ε)` differed.
- With `ε > 0` the first step magnitude is `η|g|/(|g| + ε)`, not exactly `η`; it is exactly
  `sign(g)` so only in that sign sense. Bias correction is exact for constant gradients and a
  normalisation, not exact debiasing, for time-varying gradients.
- Momentum velocity and Adam’s second moment both used `v` in v1. V2 uses `u` for velocity and
  `v` for the second moment. Decay at `ηλ = 0.001` has half-life **692.8 steps**; after `10⁵`
  steps the factor is `3.54 × 10⁻⁴⁴`. Optimiser arithmetic is `O(P)` per step (bandwidth-bound),
  not negligible at very small batch or sequence length.

**Lesson 22 — early stopping, weight decay, L1/L2.**

- Early stopping is not exact ridge for a general quadratic. Gradient descent from zero applies
  the spectral filter `1 − (1 − ηsᵢ)ᵗ`, whereas ridge uses `sᵢ/(sᵢ + λ)`. For `s = (9,4,1)`,
  `η = 0.05`, `t = 20`, filters are `(0.99999358, 0.98847078, 0.64151408)` versus ridge
  `(0.9,0.8,0.5)` at `λ = 1`; implied `λᵢ = (5.77×10⁻⁵, 0.04665, 0.5588)` are not constant.
  It is exact only when nonzero `sᵢ` are equal. Iterates are not confined to a shrinking ball;
  `λ ≈ 1/(ηt)` is a small-step approximation.
- Weight decay had a factor-of-two convention mismatch. With consistent `(λ/2)w²`, the
  example gradient is `2.1` (5% extra) and `w′ = 0.79`; with `λw²`, it is `2.2` and `w′ = 0.78`
  with decay term `2ηλw`. Coupled and decoupled plain SGD coincide when coefficients match;
  they differ for adaptive updates. Transformer generalisation benefits are empirical tendency,
  not theorem.
- For the unhalved L1 objective `‖Xw − y‖² + λ‖w‖₁`, the soft threshold is `λ/2`, not `λ`.
  Threshold `λ` corresponds to the halved objective `½‖Xw − y‖² + λ‖w‖₁`. The coordinate formula
  requires an orthonormal design/scalar problem. For `b = (2,−0.3,0.3)`, `λ = 0.8`, the
  minimiser is `(1.6,0,0)`; thresholding at `λ` gives `(1.2,0,0)`, objective `1.78` vs `1.62`.
- L2 can set a coordinate exactly to zero when its data gradient vanishes (e.g. orthogonal
  design); it simply has no generic sparsity mechanism. L1’s subgradient interval at zero is
  the selection mechanism.
- Qualify: ridge inverse is the `λ→0⁺` minimum-norm prior/inductive bias, not a mere convention;
  dropout’s inverted scaling is not the exact nonlinear ensemble average (at `p = 0.5`,
  exact mask mean `0.876915` vs scaled inference `0.929243`); bias–variance decomposition is
  exact for squared loss at fixed `x`.

**Lesson 23 — finite differences, float32 saturation, variance, infinities.**

- Central differences balance truncation `h²|f‴|/6` against round-off `ε_f/h`, so optimal
  `h* ≈ (6ε_f/|f‴|)^(1/3)` with error `O(u^{2/3})`. The `√u` rule is for **forward** differences.
  For `f(w) = w³` at `w = 2`: float64 `h = 10⁻⁵` gives error `2.12×10⁻¹⁰`, `h = 10⁻⁸` gives
  `1.17×10⁻⁷`; float32 `h = 10⁻⁹` or `10⁻¹²` gives exactly 0; optimum ≈ `9.6×10⁻⁶` in float64
  and ≈ `7.8×10⁻³` in float32.
- Float32 does not give “noise” for `h = 10⁻⁹`: spacing at 2 is `2.38×10⁻⁷`, so `2 ± 10⁻⁹`
  both round to exactly 2 and the quotient is exactly 0. The v1 Exercise 4 wording was imprecise.
- `E[X²] − μ²` fails even in float64: for `x = 10⁸ + (1,2,3,4)`, naive gives `2.0` vs exact
  `1.25`; float32 at `M = 10⁴` gives `−8.0`. Use centred two-pass or Welford, which return `1.25`.
- Log-sum-exp is finite for finite logits only. `±∞` or NaN makes `m` non-finite and `z − m`
  produces NaN; validate or mask first. Adam reduces global-scale sensitivity but does not
  eliminate the need for clipping during warm-up, mixed precision, or with decoupled decay.

**Lesson 24 — PR curve, precision monotonicity, temperature scaling, failure symptom.**

- The area under a PR curve is not ROC-AUC. On the synthetic ranking reproducing both v1
  tables: `ROC-AUC = 0.944592`, `AP = 0.670902`, trapezoidal PR area `0.649379`. No-skill AP
  equals prevalence `0.06`, not `0.5`. V2 defines AP via the step formula.
- Lowering the threshold always makes recall nondecreasing, but precision can rise. From
  `(TP,FP,FN,TN) = (1,9,100,890)` (precision `0.10`), adding 100 positives and no negatives
  gives `(101,9,0,890)` and precision `0.918`. Precision falls only when the entering band’s
  positive fraction is below current precision; in the original 57/200 scenario it falls
  `0.800 → 0.285`.
- Temperature scaling is one-parameter monotone recalibration: it preserves ranking/ROC-AUC/AP,
  can fix global monotone miscalibration, cannot create discrimination or fix class-conditional
  miscalibration, and must be fitted out-of-sample.
- The old failure symptom is numerically impossible: averaging `P = 0.800`, `R = 0.667` gives
  arithmetic mean `0.7333`, not `0.88`; harmonic mean is `0.7273`.

**Lesson 25 — parameter counts, FLOPs, activation memory, token budget.**

- For the 7B-class worked model, one token table is `38.4M`; the tied model total is
  `N_tied = 123,334,656` (not `104M`), and untied is `161,734,656`. Tying halves the **pair**
  `2Vd → Vd`, not one table.
- Correct state sizes: bf16 weights `246.7 MB`; Adam moments `986.7 MB`; full mixed-precision
  state `16N = 1.973 GB` (master weights + gradients + moments), not the inherited `208/832 MB`.
- FLOPs per step: linear terms `6N·4096 = 3.031072505856×10¹²`, attention
  `12LdT·4096 = 0.231928233984×10¹²`, total `3.26300073984×10¹²`; ideal time at `10¹⁴ FLOP/s` is
  `32.63 ms`, not `26 ms` or `2.6×10¹²` FLOPs. The legacy check’s simplified `6·104M·4096`
  expression remains its own scope.
- Activations are `27d` per token-layer in bf16: `2.038431744 GB`; logits fp32 `0.8192 GB`;
  final LN `0.006291456 GB`; peak `4.837277696 GB` (uncheckpointed). Tens of GB arise at
  `B = 64` (`24.884740096 GB`) or longer `T`, not the default step. Checkpointed peak
  `3.044212736 GB`; with flash/fused CE `2.174681088 GB`; pure fp32 `6.882000896 GB`.
- `20N = 2,466,693,120` tokens = `602,220` steps = `1.825×10¹⁸` FLOPs ≈ `5.07 h` at
  `10¹⁴ FLOP/s`, not the inherited `~2B` tokens/`~500k` steps.

**Lesson 26 — reading schedule and diagnostic answers.**

- Week 1 reading is `MML Ch. 2–3`; Week 2 is `MML Ch. 4` (eigen/SVD) plus `Ch. 10` (PCA), not
  `Ch. 4–6` (Ch. 6 is probability). Stat 110 joint distributions are `Ch. 7`; align them with
  Lessons 14–15 in Week 5 (or after them in Week 6). Boyd Ch. 1–5 is convexity/duality
  background, not a derivation of Adam; Adam details are in Lessons 19–20.
- Diagnostic Q9: raw moments are biased low by `(1 − βᵗ)`. The uncorrected update is too large
  by `(1 − β₁ᵗ)/√(1 − β₂ᵗ) = 3.162` at `t = 1` and `6.528` at `t = 10` for
  `β₁ = 0.9`, `β₂ = 0.999`, not “`1 − β` too large”.
- Q7: state orientation `KL(p‖q) = ln(5/3) = 0.510826`, reverse `KL(q‖p) = 0.368064` for
  `p = (0.5,0.5)`, `q = (0.9,0.1)`. Q8: stability interval is `0 < η < 1`; `η = 1` is marginal
  oscillation with constant amplitude; optimal `η* = 0.5`. Heading: one pillar per two weeks,
  one build per week.
- **Not an erratum:** v2 Lesson 26 replaces the thesis-specific Khmer/English listing-copy
  capstone implementation task with a general controlled-quality mini-project and records that
  the legacy `s26` check is a six-value toy contract. The legacy Lesson 26 and `s26` retain their
  original scope in this errata pass; the de-thesised replacement is a v2 content change for the
  final edition.

**Lesson 27 — tokenisation and batching clarifications (no v1 numeric error).**

- `café` is four code points/five bytes only in precomposed `U+00E9`: decomposed `e + U+0301`
  has five code points/six bytes `[99,97,102,101,204,129]`; `U+1F600` is one code point/four
  bytes. Valid Unicode scalar values round-trip; unpaired surrogates and invalid/truncated
  bytes fail strict UTF-8 decoding (`errors="replace"` gives `U+FFFD`), and the 256-way softmax
  can emit invalid byte sequences.
- For the six-token stream and `T = 3`, `split_ids(stream, 1/3)` gives train `[4,1,7,2]` (one
  window) and validation `[9,0]` (no window, length `< T + 1`). An internal split needs both
  sides of length `≥ T + 1` (`N ≥ 2(T+1)`); `split_ids` alone does not cut windows.
- Pad inputs need an ID outside `{0,…,255}` because id 0 is NUL; `−100` is ignored from both
  numerator and denominator, so mean divides by `|M|`, not `B·T`. Target masking alone does not
  hide pad keys for left padding or packing; packing needs boundary tokens/block masks, reset
  positions, and ignored boundary targets.
- `B·T` predictions apply only without ignoring. `ln 256` is the uniform-predictor/near-zero
  logit loss, not an arbitrary initialisation. Subword tokenisers usually—not universally—see
  more characters at fixed `T`; sequence factorisation is the probability chain rule, not the
  calculus chain rule.

## Batch 4 findings — Lessons 29–31

**Lesson 29 — validation rise vs leakage, gradient under-specification, denominator.**

- V1 said training loss falling while validation loss rises indicates overfitting **or leakage**.
  Leakage does not raise validation loss; it typically makes it artificially too low relative
  to a fresh test stream. In the v2 synthetic contrast, a leaky random split reports validation
  NLL `0.476217` while a fresh test gives `1.028336`; a rising validation curve indicates
  overfitting or a train–validation mismatch.
- The logit-gradient question supplied only target-class probabilities `(0.8,0.7)`, which are
  insufficient to compute `p − e_y`. V2 supplies full softmax rows: for `p=(0.1,0.8,0.1)`,
  target class 1, gradient `(0.1,−0.2,0.1)`; for `p=(0.7,0.1,0.2)`, target class 0, gradient
  `(−0.3,0.1,0.2)`. The binary `p=[0.2,0.8]` illustration is a separate two-class case.
- The `128,000` counted targets (or `B·T`) applies only when no targets are ignored. With ignore
  indices or padding, the loss denominator is `|M| ≤ BT`, distinct from the forward position count.
- “First loss near `ln V`” is exact only for zero logits; it is typical near zero initialisation,
  not a universal identity. Re-verified v1 values `−ln 0.8 = 0.2231`, `−ln 0.7 = 0.3567`, mean
  `0.2899`, zero-logit `(1,2,4)` targets `[1,−100] → ln 4`, and `ln 256` were unchanged.

**Lesson 30 — temperature zero, top-p threshold convention, ties, EOS/context (clarifications).**

- `T = 0` is undefined in `softmax(z/T)`. Implementations special-case argmax; as `T → 0⁺`
  the limit is uniform over tied maximisers, not a single argmax if scores tie. On tied logits
  `[1,1,0]`, the reference returns class 0 at `T = 0`, while `T = 10⁻⁶` samples classes 0 and 1
  roughly equally.
- Top-p has two boundary conventions. V1 defines the shortest prefix with cumulative mass `≥ q`;
  the reference implementation uses the shift rule `S_{k−1} ≤ q`. On
  `p=(0.5,0.25,0.125,0.125)`, at `q=0.5` threshold keeps 1 id but reference keeps 2; at
  `q=0.875`, threshold keeps 3 but reference keeps all 4. V1’s `q=0.6` answer `[2/3,1/3]` is
  unaffected.
- Top-k ties: “keeps the k highest-probability tokens” is ambiguous at a cutoff tie; the
  reference threshold mask keeps every id at or above the k-th largest score, so top-k=3 keeps
  all four ids on this `p` where ids 3 and 4 tie. V1’s k=2 result is unaffected.
- The reference `generate` stops only on `max_new_tokens` and `block_size`, with no EOS check.
  Cached decoding raises when prompt plus requested new tokens exceeds `block_size`;
  uncached decoding crops to the last `block_size` tokens as a sliding window with reset
  positions. V1’s context checklist matched the cached path but omitted this asymmetry.

**Lesson 31 — vocabulary convention and scoring clarifications (no v1 numerical error).**

- The worked comparison of a model NLL against a uniform 256-way byte baseline must state
  that the model’s four targets share that same 256-way byte vocabulary; otherwise the
  uniform baseline is `ln V` for the model’s own vocabulary. V2 makes the convention explicit.
  `s31` tests the 256-way baseline separately from the zero-logit 4-class model on a five-token
  stream with four targets.
- `PPL = exp(NLL)` uses natural-log nats; `PPL = 2^{bits}` uses base-2 log loss. Token-averaged
  and sequence-averaged likelihoods differ when sequence lengths differ. A zero-width bootstrap
  interval from `[0.5]¹⁰` reflects sample degeneracy, not zero population uncertainty.
  V1’s `[0.5,0.25,0.8,0.4] → NLL 0.804719, PPL √5`, `ln 256`, 90/10 slice values, and
  constant-sample bootstrap were re-verified as correct.
