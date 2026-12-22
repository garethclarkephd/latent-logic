# EXP-1 — Walsh characters in logic transformers

Status: design, 2026-10-24. Depends on `design review spec` §4 (tasks, parameter table, training recipe). Runs on arms 1 and 2 only.

## 1. Question

Do small transformers trained on `evaluate` represent the Boolean function named by the formula in the Walsh–Hadamard basis, and is that representation the same across seeds and parameter budgets? The programme needs to know which algebraic structures gradient descent represents linearly, in which basis, and at what width and depth cost. Modular addition is represented in the Fourier basis of ℤ_p ([Nanda et al. 2023](https://arxiv.org/abs/2301.05217)); finite-group composition in the group's irreducible representations, identically across seeds ([Chughtai, Chan & Nanda 2023](https://arxiv.org/abs/2302.03025)); the irreps arrive one at a time in an order set by the input encoding's Fourier statistics ([Marchetti et al. 2026](https://arxiv.org/abs/2602.03655)); and for non-invertible monoids the mechanism splits into local Fourier pieces ([Chen et al. 2026](https://arxiv.org/abs/2607.07066)). Boolean functions on n atoms have a canonical analogue: every f: {0,1}^n → ℝ is a unique sum of Walsh characters χ_S(x) = (−1)^{Σ_{i∈S} x_i} ([O'Donnell, *Analysis of Boolean Functions*](https://arxiv.org/abs/2105.10386)). Parity is one character; AND and OR spread energy over all 2^n characters; Fourier degree is the depth-free complexity measure. If logic models are Walsh-sparse, we have a basis in which to read SAFER and looped-core circuits. If they are not, the Walsh lens is wrong for logic and the programme's interpretability plan needs a different basis before arms 3–5 run.

## 2. Hypotheses

Conventions. x ∈ {0,1}^n is the assignment; targets are ±1 (1 → +1). For any vector-valued function g(x) of the assignment at fixed formula f, the Walsh coefficient is ĝ(S) = 2^{−n} Σ_x g(x) χ_S(x) and the degree-k energy is W^k[g] = Σ_{|S|=k} ‖ĝ(S)‖². Parseval: Σ_S ‖ĝ(S)‖² = 2^{−n} Σ_x ‖g(x)‖². supp(f) is the set of S with f̂(S) ≠ 0.

**H1 — Logit spectrum matches target spectrum.** Measurement: fraction of logit variance on supp(f), r_f = Σ_{S∈supp(f), S≠∅} ℓ̂_f(S)² / Σ_{S≠∅} ℓ̂_f(S)², averaged over held-out formulas. Prediction: mean r_f ≥ 0.90 on correctly classified held-out formulas at ≥ 50K. Kill: mean r_f ≤ 0.70 while held-out accuracy ≥ 95% (the model is correct in a basis that is not Walsh-sparse).

**H2 — Residual stream is Walsh-sparse at the answer position.** Measurement: project the final residual at the answer position onto the top-k characters by energy with k = |supp(f)|, re-read the logits, measure accuracy. Prediction: top-k projection keeps ≥ 95% of unprojected accuracy; projection onto k random characters (excluding the top-k) gives ≤ 60%. Kill: top-k ≤ 80% while the random control is within 10 points of top-k.

**H3 — Universality across seeds and budgets.** Measurement: per formula, the normalised energy spectrum s_f ∈ ℝ^{2^n}, s_f(S) = ‖ĥ_f(S)‖² / Σ_T ‖ĥ_f(T)‖² of the final residual at the answer position; cosine between two models averaged over formulas, cos(A,B) = mean_f ⟨s_f^A, s_f^B⟩ / (‖s_f^A‖‖s_f^B‖). Reading rule (amended 2026-11-21, adopting T1-D7; Tier 1 spec issues 3 and 9): the fixed thresholds (cross-seed ≥ 0.90, random-init ≤ 0.40) cannot separate trained from random models, because an untrained network puts its energy on S = ∅ and spreads it over the singletons whatever the formula (random-init cosine about 0.96–1.0). H3 is therefore read with S = ∅ excluded, as the trained cross-seed cosine on the same formula (matched) against the same trained pair's cosine with model B on a different formula (mismatched, formula f + 1). Prediction: matched minus mismatched is clearly positive for trained pairs (cross-seed and, between budgets 50K–1.5M, cross-budget), and about 0 for random-init pairs, which are printed as context with the as-specified cosine. Kill: matched cosine no higher than mismatched cosine at two or more budgets with all seeds at ≥ 95% held-out accuracy (same function, different spectra: the basis is not canonical for these models).

**H4 — In looped models the represented degree rises with iteration and saturates at formula depth.** Measurement: degree centroid c_t = Σ_k k W^k[h_t] / Σ_k W^k[h_t] of the answer-position residual at iteration t, and t*_f = first iteration at which the spectral distance ‖s_f^t − s_f^{T}‖₁ to the final-iteration spectrum falls under 0.10. Prediction: c_t is non-decreasing in t for ≥ 90% of formulas; Spearman ρ(t*_f, depth_parallel) ≥ 0.6 with OLS slope 0.7–1.3 iterations per depth level, matching P4 in design review. Kill: ρ < 0.3, or c_t non-monotone on ≥ 30% of formulas.

**H5 — Fixed-depth arm 1 reaches full spectral degree in its first layer for shallow formulas and fails on degree it cannot build in L layers.** Measurement: layer ℓ at which the answer-position residual first has ≥ 50% of its final energy at degree ≥ deg(f). Prediction: that layer grows with deg(f); formulas of depth 3–4 that arm 1 (L = 4) gets wrong have residual degree below deg(f) at the last layer in ≥ 70% of cases. Kill: no relation between residual degree and errors.

## 3. Data

Generator: `evaluate_records` in `src/latent_logic/data/tasks.py`, which already takes `atoms`. Input layout stays `<formula> ; p = b q = b …` with all atoms listed in sorted order, so x is explicit and fixed-position.

**Atom count.** 3 atoms is too few. With n = 3 there are 8 assignments and 8 characters per formula; depth ≤ 2 formulas have degree ≤ 3 and the top-k ablation with k ≈ 4 keeps half of the basis, so H2's random control cannot be far from the top-k condition. A 3-atom model that memorises all 26,424 records (design review M5) still produces a spectrum, and nothing in the spectrum distinguishes memorisation from mechanism. At n = 5 there are 32 characters, depth-2 formulas use ≤ 4 atoms (degree ≤ 4), depth 3–4 formulas reach degree 5, and exhaustive depth ≤ 2 gives 21,765 formulas × 32 = 696,480 records, which exceeds the 3K–107K budgets by a wide margin. Decision: **n = 5 (`p q r s t`) is the primary setting; n = 3 is the pilot** and is run only to confirm the pipeline against design review's 3-atom configuration. Checked: with 5 atoms, depth-3 inputs are ≤ 43 tokens and 99.6% of depth-4 inputs fit in 64; drop the rest.

**Splits.**

- `fh` (formula-held-out): depth ≤ 2 exhaustive, 80/20 by formula, all 32 assignments of a formula on one side. Stratify by `top` and `negations`. Val 10% of train formulas, also by formula. **Job: compositional syntax generalisation; the headline accuracy split for the arms.**
- `fn` (function-held-out, amended 2026-10-24): 80/20 by Boolean function (`meta.function_key`), so every formula computing a held-out function is held out. The 21,765 depth ≤ 2 formulas realise only 1,562 functions, and 98.6% of `fh` held-out formulas compute a function seen in training, so `fh` alone cannot support claims about the represented function. **Job: the split for the spectral claims H1–H3 and for H2's top-k projection ablation.** Expect `fn` accuracy below `fh`; the gap measures how far the model is from a general evaluator. Amended 2026-10-25 (D5 addendum): the constant functions are never held out (they are 13.9% of depth ≤ 2 formulas, degree 0, and their fixed label made the one seed that drew them a 36% block on which a bag-of-tokens model scored 0.06), and after the holdout the train side is re-balanced within token-multiset cells (`splits.rebalance_cells`), so no train cell leans against its held-out block; train shrinks to about 58k of 76.5k records in the gate's corpus, the test side is untouched.
- `de` (depth extrapolation): train on depth ≤ 2, test on 2,000 sampled formulas each at depth 3 and 4 (`sample_depths=(3,4)`, length-filtered). Function-disjoint in effect for most items (75–83% of depth 3–4 formulas compute a depth ≤ 2 function, so report the overlap); the third split.
- `pos` (negation-free): same splits with `ops=("and","or","imp")`, used for the H1/H2 contrast between spread-spectrum and parity-like targets.

**Label balance (amended 2026-10-24).** Raw `evaluate` labels are 65% true at depth ≤ 2, not near-balanced. Every formula f is therefore paired with its negation ¬f: the pair has exactly complementary labels on every assignment, so the corpus is exactly 50% true and the label is independent of every formula-level surface feature f and ¬f share. Splits keep each (f, ¬f) pair on one side. Pairing rule: write a formula as ¬^k g with g not starting with ¬; even k is the positive member, its partner has one more ¬. At 5 atoms, depth ≤ 2 this gives 21,685 pairs, 43,370 formulas and 1,387,840 records (the 696,480 above counts the unpaired base set). A negated member can have depth 3, so depth splits use `meta.pair_depth` (the positive member's depth). `evaluate_pos` cannot be paired (its fragment has no ¬). See `docs/plans/2026-10-24-tier0-progress.md`, decisions D1–D2.

**Cell balance (amended 2026-10-25, decision D5).** Pairing removes formula-level signal only. Random formulas over ∧ ∨ → are close to monotone, so the number of true atoms crossed with the ¬ parity still predicted the label (cell-majority 0.622 on the paired corpus; kNN on token bags g = 0.47 on `fh`), and the windowed bigram read the same `= 1` count at depth 3 on `de`. The generator therefore balances labels within every order-free signature cell — the input's token multiset, i.e. the formula's token multiset × the true-atom count — keeping (f, a) and (¬f, a) together, so that every cell is exactly half true and no function of the bag of tokens carries label information. About 46% of pair-assignments survive (depth 2: 47%, depth 3: 43%, depth 4: 37%); the all-true assignment nearly vanishes (6%), so a formula no longer carries all 32 assignments in the training data, while `meta.function_key` still records its whole truth table. `evaluate_pos` is balanced the same way (record-wise, since it is unpaired) and is now exactly 50% true; its all-true assignment, where every negation-free formula is true, is dropped entirely. `balance_cells=False` / `--no-balance-cells` gives the full paired enumeration for analyses that need complete truth tables.

**New meta fields** on every record: `walsh_spectrum` (32 floats, ±1 convention), `fourier_degree`, `spectral_entropy`, `n_atoms_used`. `depth_parallel` and `steps_sequential` as design review §4.6.

Shortcut baseline (P8, amended 2026-10-24): order-free baselines (bag-of-tokens, kNN on token bags, exact match) must reach normalised gain g = (acc − majority) / (1 − majority) ≤ 0.10 on `fh`, `fn` and `de` before any model result counts. Windowed baselines (local window, position-blind bigram) are not gated at depth ≤ 2: beating majority there is partial computation (evaluating depth-1 sub-formulas), which is legitimate in a circuit-evaluation task. They are reported stratified by depth; the informative number is how fast windowed accuracy falls toward majority as depth rises, and windowed g > 0.10 at depth ≥ 3 is a design problem.

## 4. Models

Parameter table from design review §4.3, all six budgets. Arm 1 (fixed depth, L = 1 at 3K–50K, L = 4 at ≥ 50K with d shrunk to budget, record d) and arm 2 (looped block, convergence exit, T_max = 16, iteration count ~ LogNormal(log 6, 0.5), backprop through the last 4). Training recipe from §4.4 verbatim; no latent curriculum (there are no proof steps in `evaluate`). Learned absolute positions to length 64 so the assignment positions are fixed; record this.

Seeds: 5 per (arm, budget, split) at ≤ 400K, 3 at 1.5M. Arms 3–5 are out of scope here; the spectral methods carry over unchanged once arm 2 has a reference spectrum.

## 5. Analysis methods

All analyses run on frozen models over a probe set of 500 held-out formulas per split, each evaluated on all 32 assignments (16,000 forward passes per model, under a minute on GPU). Store residuals at every position, every layer (arm 1) or iteration (arm 2), as a tensor H[f, x, ℓ, pos, d].

**(a) Walsh transform of the readout.** For formula f let ℓ_f(x) be the logit difference (1 minus 0) at the answer position. Compute ℓ̂_f(S) for all 32 S by the fast Walsh–Hadamard transform (O(n 2^n)). Report r_f (H1), the degree-energy profile W^k[ℓ_f], and the correlation between ℓ̂_f and f̂ on supp(f).

**(b) Walsh transform of embeddings and residuals.** The only assignment-dependent embeddings are the two value tokens `0`, `1`, so the embedding analysis is a single contrast e₁ − e₀ per atom position; record its norm and direction cosines across the five positions (a shared direction means the model encodes "value" once and reads position separately). The substantive analysis is on residuals: for each (ℓ, pos), ĥ(S) = 2^{−5} Σ_x H[f, x, ℓ, pos, :] χ_S(x) ∈ ℝ^d, degree energies W^k, spectral entropy of s_f, and the fraction of total variance in degree ≥ 2 (interaction terms). Plot W^k against layer or iteration, per `top` connective and per `negations`.

**(c) Logit attribution by character.** With unembedding row w and final residual h_f(x), ℓ_f(x) = w·h_f(x) + b, so ℓ̂_f(S) = w·ĥ_f(S) exactly. For arm 1 decompose further by the layer that wrote each component: ĥ_f(S) = Σ_ℓ Δĥ_f^ℓ(S), giving a (layer × character) attribution table. For arm 2 the same over iterations.

**(d) Ablation by projection (Nanda-style).** Define P_K h(x) = Σ_{S∈K} ĥ(S) χ_S(x). Three conditions at the final answer-position residual: K = top-k by energy (k = |supp(f)|), K = k random characters outside the top-k, K = all 32 (identity, sanity). Also project at intermediate layer ℓ and recompute downstream layers (activation patching) to test where sparsity is load-bearing. Report accuracy and mean logit margin per condition, with Wilson CIs over the probe set.

**(e) Universality.** Compute cos(A,B) from H3 for every pair of models in the grid. Three matrices: seed × seed at fixed budget, budget × budget (seed-averaged), trained × random-init. Also compare degree-profile vectors (W^0…W^5) rather than full spectra as a coarser second metric. Report with bootstrap CIs over formulas.

**(f) Iteration dynamics in looped models.** Run arm 2 for all 16 iterations without exit on the probe set. Per iteration: readout accuracy, c_t, s_f^t, spectral distance to the final iteration. Fit t*_f against `depth_parallel` and against `steps_sequential` (both, per M6). Also test whether the character set grows by inclusion: fraction of formulas for which supp_{0.05}(h_t) ⊆ supp_{0.05}(h_{t+1}), with supp_ε the characters holding ≥ ε of energy. Marchetti et al. predict sequential acquisition; inclusion ≥ 0.8 supports it.

## 6. Controls

- **Random init**: 5 untrained models per budget pass through (b), (d), (e). Sets the floor for H3 and the ablation control.
- **Shuffled labels**: for each formula permute its 32 targets by a random permutation (a random Boolean function per formula, seeded). Train arm 1 and arm 2 at 50K and 400K, 3 seeds. These models must memorise; their answer-position residuals should have near-flat spectra (entropy ≥ 0.9 of maximum) and top-k ablation should fail. If a shuffled-label model is as Walsh-sparse as the real one, sparsity is an artefact of the measurement.
- **Explicit Walsh implementation (reference parameter count).** A hand-built evaluator in the Walsh basis needs: a character bank producing all 2^n χ_S(x) from the n value tokens (one-hot of x via an MLP with 2^n hidden units, n·2^n weights, then a fixed 2^n × 2^n Hadamard matrix): n·2^n + 4^n = 1,184 weights at n = 5, 88 at n = 3. Formula-side, each connective combines child spectra: ¬ is a sign flip (free), but ∧ in the ±1 convention is (1 + a + b − ab)/2, and the product ab is a convolution of spectra, a bilinear map on ℝ^{32} costing 32³ = 32,768 weights per level if generic. A point-basis (truth-table) implementation needs 2^n units per node and does ∧ pointwise at 2^n weights per level. So parity-like targets are cheap in the Walsh basis and AND/OR targets are cheap in the point basis. Depth-2 Walsh reference at n = 5: ≈ 1.2K + 2 × 32.8K ≈ 67K; point-basis reference: ≈ 160 + 3 × 32 ≈ 260 plus formula routing. These bound the question "can a 12K model afford a Walsh implementation at all" and give a concrete alternative (point basis) for the kill case.

## 7. Acceptance tests

1. `walsh_transform` round-trips: inverse transform recovers f on 1,000 random formulas; parity has one coefficient; constant functions have only S = ∅.
2. Stored `walsh_spectrum` satisfies Parseval (Σ f̂² = 1) and `fourier_degree` ≤ `n_atoms_used` on every record.
3. Formula-held-out split leaks no formula: assert disjoint formula sets and that every held-out formula has exactly 32 records.
4. Shortcut baseline ≤ 55% on `fh` and `de`.
5. Parameter counts within ±2% of the table at every budget for both arms.
6. Overfit test: both arms reach 100% train accuracy on 512 records at 50K.
7. Activation capture returns H with shape [500, 32, L or T, 64, d] and the (c) identity ℓ̂(S) = w·ĥ(S) holds to 1e-4.
8. Convergence exit fires before T_max on ≥ 95% of `fh` test items for arm 2 at 50K.
9. Random-init cosine (H3 floor) is computed and reported before any trained-model cosine.

## 8. Compute

Runs: 2 arms × 6 budgets × 2 splits × 5 seeds (3 at 1.5M) = 112 headline runs, plus 12 shuffled-label runs and the 3-atom pilot (2 arms × 2 budgets × 3 seeds = 12). At ≤ 107K a run is 5–20 minutes on one consumer GPU (design review §4.8); at 400K and 1.5M allow 30–60 minutes with arm 2's 16 iterations. Estimate: 112 × ~15 min + 24 × ~20 min at the small end, 36 runs at the large end × ~45 min ≈ 25–35 GPU-hours total. Analysis adds under 2 hours. Wall-clock on one RTX 4090: about two days with runs queued back to back. Early stopping will shorten many runs.

## 9. Decision rules

- H1, H2, H3 pass at ≥ 50K → **promote**: Walsh is the working basis for logic in this programme. Carry (a)–(f) into arms 3–5 and report SAFER's subversion channel by character.
- H1 passes, H2 fails (readout is sparse but residual is not) → **narrow**: sparsity lives only in the unembedding direction. Replace residual-level Walsh analysis with readout-level analysis plus SVD of the residual; keep (a), (c), (e).
- H1 fails on `pos` formulas (AND/OR) but passes on negation-heavy ones → **narrow to a hybrid**: the model uses a point basis for monotone connectives and characters for parity. Test with the point-basis projection as a second lens; this is the Chen et al. stratified picture for logic.
- H3 fails with H1 and H2 passing → mechanisms differ across seeds. Report as a universality failure; cross-arm comparisons must then be distributional, never per-seed.
- H1, H2 fail everywhere while accuracy is high → **kill** the Walsh lens for logic; the next candidate is truth-table (point) basis sparsity, which section 6 already costs.
- H4 passes → the looped core builds degree one level per iteration; this is the mechanistic version of P4 and strengthens the case for arm 2 over arm 1. H4 fails with P4 passing → iterations track depth without building spectral degree; look at point-basis progress instead.
- H5 passes → fixed-depth failure on deep formulas is a degree-building failure, supporting the parity argument behind P7.

## 10. Required code

All new; nothing existing changes except `evaluate_records` gaining three keyword arguments. Torch only in `probes/` and `eval/`.

`src/latent_logic/logic/walsh.py` (no third-party deps)

```python
def walsh_transform(values: Sequence[float]) -> list[float]       # fast WHT, length 2^n, normalised 2^-n
def inverse_walsh(coeffs: Sequence[float]) -> list[float]
def formula_spectrum(f: Formula, atoms: Sequence[str]) -> dict[frozenset[str], float]  # ±1 convention
def fourier_degree(spec: Mapping[frozenset[str], float], eps: float = 1e-9) -> int
def degree_energies(spec) -> list[float]                           # W^0..W^n
def spectral_entropy(spec) -> float                                # normalised to [0,1]
def character_index(S: frozenset[str], atoms: Sequence[str]) -> int  # bitmask order used everywhere
```

`src/latent_logic/data/tasks.py` — extend, keep schema

```python
def evaluate_records(..., atoms=DEFAULT_ATOMS, sample_depths=(), n_per_sampled_depth=0,
                     ops=("not","and","or","imp"), max_tokens=64, shuffle_labels=False, seed=0)
# meta gains: depth_parallel, steps_sequential, walsh_spectrum, fourier_degree,
#             spectral_entropy, n_atoms_used, formula (rendered key), label_shuffled
```

`src/latent_logic/data/splits.py`

```python
def formula_split(records, test_fraction=0.2, stratify=("top","negations"), seed=0) -> tuple[list, list]
```

`src/latent_logic/probes/activations.py`

```python
def capture_residuals(model, records, atoms, positions="all", iterations=None, device="cuda") -> ResidualTensor
# ResidualTensor: H float32 [n_formulas, 2^n, n_stages, seq_len, d], logits [n_formulas, 2^n, n_stages],
#                 formulas: list[str], assignment_order: list[tuple[int,...]]
```

`src/latent_logic/probes/walsh.py`

```python
def walsh_residuals(H: Tensor) -> Tensor                    # [F, 2^n, stages, pos, d] -> coefficients, same shape
def logit_spectrum(logits: Tensor) -> Tensor                # [F, 2^n, stages] -> [F, 2^n, stages]
def energy_by_degree(coeffs: Tensor, n: int) -> Tensor      # [..., 2^n, d] -> [..., n+1]
def support_fraction(logit_spec, target_spec, eps=1e-9) -> Tensor   # r_f per formula (H1)
def degree_centroid(coeffs, n) -> Tensor                    # c_t (H4)
def spectrum_cosine(specA, specB) -> tuple[float, tuple[float,float]]  # mean and bootstrap CI (H3)
def character_attribution(coeffs_by_stage, unembed_w) -> Tensor      # [F, stages, 2^n] (c)
```

`src/latent_logic/eval/walsh_ablation.py`

```python
def project_characters(h: Tensor, keep: Tensor, n: int) -> Tensor   # P_K h over the assignment axis
def topk_ablation(model, H, records, k_per_formula, stage, mode="topk"|"random"|"all", patch_downstream=False) -> dict
def iteration_dynamics(model, records, T_max=16) -> dict   # c_t, t*_f, inclusion fraction, rho vs depth_parallel
```

`src/latent_logic/eval/reference_counts.py`

```python
def walsh_reference_params(n_atoms: int, depth: int) -> int
def point_reference_params(n_atoms: int, depth: int) -> int
```

Tests: `tests/test_walsh.py` (acceptance 1, 2, 7), `tests/test_tasks.py` additions for the new meta fields and `shuffle_labels`, `tests/test_splits.py` for `formula_split`. Run config `configs/exp1_walsh.yaml`; outputs to `runs/<id>/walsh/` as `spectra.npz` and `metrics.jsonl`.

## 11. Sources

- Nanda, Chan, Lieberum, Smith, Steinhardt (2023), *Progress measures for grokking via mechanistic interpretability* — [arXiv 2301.05217](https://arxiv.org/abs/2301.05217)
- Chughtai, Chan, Nanda (2023), *A Toy Model of Universality* — [arXiv 2302.03025](https://arxiv.org/abs/2302.03025)
- Marchetti, Kunin, Myers, Acosta, Miolane (2026), *Sequential Group Composition: A Window into the Mechanics of Deep Learning* — [arXiv 2602.03655](https://arxiv.org/abs/2602.03655)
- Chen, Hasan, Srinivasan, Bandi, Alper (2026), *Multiplication Beyond Groups: Stratified Fourier Mechanisms in Transformer Circuits*, ICML 2026 — [arXiv 2607.07066](https://arxiv.org/abs/2607.07066)
- O'Donnell (2014), *Analysis of Boolean Functions* — [arXiv 2105.10386](https://arxiv.org/abs/2105.10386)
- Geiping et al. (2025), recurrent-depth convergence exit — [arXiv 2502.05171](https://arxiv.org/pdf/2502.05171)
- Internal: `design review spec` (tasks §2.3, models §4.3, training §4.4, P4 and P7).
