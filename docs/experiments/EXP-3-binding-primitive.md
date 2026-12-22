# EXP-3 — Binding, not negation: an HRR binding head against SAFER

Status: design, 2026-10-24. Depends on `design review spec` (arms, §2.1 ablations, §4.3 budgets, §4.5 metrics). Repo state: 41 tests pass.

## 1. Question

**Is role–filler binding the operation small transformers pay most for on logic tasks, and does a harmonic-analytic binding primitive (HRR or TPR) beat both a standard transformer and the SAFER subversion head at matched parameters?**

Why it matters. The design review kills SAFER's expressivity claim: negation is a sign flip in `W_V`/`W_O`, a Z2 action, and Z2 has a one-dimensional faithful representation. Binding is different. Every one of the 11 rules in `logic/inference.py` is paired with a shadow that uses the **same tokens in different slots**: modus ponens and affirming the consequent both contain `A → B` plus one atom; the label depends on which atom fills the antecedent role. Distinguishing them requires representing *(role, filler)* pairs, keeping several such pairs separate in superposition, and retrieving a filler by role. Marchetti et al. (2026) show two-layer networks need hidden width exponential in sequence length to compose group elements, with associativity-exploiting depth the only escape; binding over k premises is the same kind of structured composition, and the natural faithful representations (outer products) are large. If this is right, the primitive worth building is a binding operation, and SAFER is aimed at the wrong target.

The prior from PRISM constrains the answer: a slotted residual stream with signed gates failed at small scale, with capacity fragmentation suspected. Any binding primitive here reads the whole residual stream through projections and writes back through `W_O`. No slots.

## 2. Hypotheses

Each: measurement → prediction → kill.

**B1. Error concentrates on slot-only pairs.** On `validity` (22 templates, eval only, trained on `entail`) and on `bind`, stratify items by `slot_only` (§3). Prediction: arm-1 error rate on slot-only pairs ≥ 2× the error rate on surface-differing pairs at 12K and 50K, 5 seeds, paired Wilcoxon p < 0.05. Kill: ratio < 1.3 at both budgets. Then binding is not the bottleneck and §9 applies.

**B2. HRR head gives ≥ 1.5× parameter efficiency on binding-heavy items, ≤ 1.1× on binding-light.** Horizontal shift of the logistic `acc(log P)` fit (design review §4.5), HRR vs plain extra-head control, 6 budgets × 5 seeds, on `bind` (depth 2) and slot-only `validity`. Prediction: multiplier ≥ 1.5, bootstrap 95% CI excludes 1.0. On `bind_light` and `entail_pos`: ≤ 1.1. Kill: CI includes 1.0 on binding-heavy, or ≥ 1.3 on binding-light (HRR is generic capacity, same reasoning as design review P2).

**B3. SAFER gives no advantage on binding-heavy items.** Same shift, SAFER vs extra-head control, on `bind` and slot-only `validity`. Prediction: multiplier in [0.9, 1.1]. Kill (for this hypothesis): SAFER ≥ 1.3. That would mean the subversion head is doing binding work by accident; report it as such.

**B4. Role capacity scales with head width for both heads, with a larger constant for HRR** (amended 2026-10-24). Define k\* = largest `n_roles` at which accuracy ≥ 90% on `bind` at depth ≥ 2 (depth 1 is a lookup; see the progress ledger, spec issue 15). d_h is an explicit factor of the grid, not a fixed width: measure k\* at d_h ∈ {16, 32, 64} (d ∈ {32, 64, 128, 256} as available at each budget) for arm 1 and HRR. Prediction: both k\* grow with d_h; HRR k\* ≥ 2× arm-1 k\* at every d_h. Kill: HRR k\* within one role of arm-1 k\* at two or more widths. Theory check: Hiratani & Sompolinsky give unbinding error growing with pairs per dimension (≈ L/d_h for L superposed pairs; the Tier 0 unit test measures 77% recovery at L = 8, d_h = 64), so raw superposition caps HRR capacity well below k = 8 at d_h = 64. The design's earlier assumption that attention sharpening keeps the effective L near 1 is now a claim to verify: measure the effective superposition load (participation ratio of α over bound pairs at the query position) and report it alongside k\*.

## 3. Tasks

**(i) `validity` minimal pairs, stratified.** Add `meta.slot_only: bool` = the token multiset of premises plus conclusion is identical across the pair. From `RULES`, this holds for modus_ponens, modus_tollens, hypothetical_syllogism, disjunctive_syllogism, constructive_dilemma, destructive_dilemma and reductio (7 rules, 14 templates); it fails for conjunction, simplification, addition and resolution, whose shadows swap a connective or drop a `¬`. Compute it, do not hard-code it. `validity` stays eval-only per design review §2.3.

**(ii) `bind`, the explicit binding task.** Premises are k conditionals over distinct atoms, each atom appearing as antecedent at most once and as consequent at most once, so the premise set is a partial injection. The query names a role and an atom; the target is the atom bound to it.

```
input:  p → q ; r → s ; t → p ; <sep> cons p        target: q
input:  p → q ; r → s ; t → p ; <sep> ante p        target: t
input:  p → q ; r → s ; t → p ; <sep> cons2 t       target: q    (t→p→q, depth 2)
input:  p → q ; r → s ; <sep> cons r ... ante q     target: ⊥ when unbound
```

Generator (amended 2026-11-21 to match `data/bind.py`, commit 62edc72). `n` records are spread evenly over the cells `(n_roles, binding_depth)` with `n_roles ≥ binding_depth`. Per cell, exactly 20% of items have target `⊥` and half are `ante`, half `cons`. The premise shape (partial injection, no self-loops, cycles allowed; atoms from a pool of 20 single letters, vocabulary 33 tokens, limit 40) is drawn first from a distribution that does not look at the class, kept only if it admits both an answered and a `⊥` query at that depth; the query atom is chosen afterwards, so `n_fillers` and the atom counts carry no information about `⊥`. The queried atom always occurs in the premises. Answered targets are balanced over the 20 atoms within each cell. Premise order is shuffled and duplicates are redrawn. `confusable` (queried atom occupies both roles) is a preference aiming at about 50%, not a requirement, and is recomputed from the emitted premises; it is not independent of the class in every cell, so B1–B4 stratify it within answered items or filter on `meta.confusable_eligible` (False at depth 1 and in cell (2, 2)). Depth 1 is a lookup and a local-window baseline can solve it, so B1–B4 are read at depth ≥ 2. A depth 2 or 3 target can equal the query atom through a cycle. `meta`: `n_roles` (k), `n_fillers` (atoms in use), `binding_depth`, `query_role` ∈ {ante, cons}, `confusable`, `confusable_eligible`, `control`, `min_steps` = `depth_parallel` = `steps_sequential` = `binding_depth`. Sizes: 60K/10K/10K; `n_roles` ∈ {2, 4, 6, 8, 12, 16}; splits: random, and `n_roles` extrapolation (train ≤ 8, test 12–16).

**(iii) `bind_light`, the matched control.** Same generator, same k, same premise tokens, same length. Query `has x`: target 1 if x appears as an antecedent anywhere, else 0. Presence is a bag-of-tokens property that needs no filler retrieval. Balanced 50/50. `meta` identical to `bind` plus `control: true`.

Both `bind` tasks join `TASKS` in `data/tasks.py` with the `{"id","task","input","target","meta"}` schema and `min_steps` as the alias of `depth_parallel`.

## 4. Model variants at matched parameters

Common block per design review §4.3 (pre-norm, GELU/SwiGLU MLP, tied embeddings, RoPE). One head in one designated layer (the last at ≤ 50K, the second at ≥ 107K) is replaced by the variant; everything else is shared. All counts are brought to ±2% of arm 1 by adjusting MLP width; exact `sum(numel)` is logged per run (acceptance test 4 of the design review).

Notation: residual stream `h ∈ ℝ^{n×d}`, head width `d_h = d / heads`, `F` the unitary DFT on ℝ^{d_h}, `⊙` elementwise product, `*` complex conjugate.

**V0 standard head.** `q, k, v = W_Q h, W_K h, W_V h`; `α = softmax(qkᵀ/√d_h)`; `out = W_O (α v)`. 4·d·d_h parameters.

**V1 plain extra head.** Heads + 1, MLP shrunk to match. The null for "any extra head helps".

**V2 SAFER.** Exactly design review §2.1: shared `q`, keys `k⁺, k⁻`, shared `v`, `out = W_O(Σα v − Σβ S v)`. Extra `d·d_h + d_h²` over V0. The `+` and untied ablations run at 50K and 400K only.

**V3 HRR binding head.** Two projections produce roles and fillers at every position, attention selects which bound pairs to superpose, a role query unbinds.

```
q = W_Q h_j,  k = W_K h_i                    α_ji = softmax_i(q·k/√d_h)
r_i = W_R h_i,  f_i = W_F h_i                role and filler, ℝ^{d_h}
r̂_i = F r_i / |F r_i|                        unitary role: unit-modulus Fourier coefficients
b_i = F⁻¹( r̂_i ⊙ F f_i )                     binding = circular convolution r_i ⊛ f_i
m_j = Σ_i α_ji b_i                           superposition by addition
u_j = W_U h_j,  û_j = F u_j / |F u_j|          role query
o_j = F⁻¹( û_j* ⊙ F m_j )                    unbinding = circular correlation
out_j = W_O o_j
```

With unitary roles, correlation is the exact inverse of convolution (`û* ⊙ û = 1`), so `o_j = f_i` when `û_j = r̂_i` and α selects i; other bound pairs contribute crosstalk of variance ≈ (L−1)/d_h. FFT via `torch.fft.rfft` on the head axis, O(d_h log d_h) per position. Parameters: `W_Q, W_K, W_R, W_F, W_U, W_O` = 6·d·d_h, i.e. **1.5× a standard head**, extra 2·d·d_h; the Fourier basis is fixed and free. Ablation V3-tied sets `W_U = W_R` (5·d·d_h). Ablation V3-learned replaces `F` by a learned orthogonal matrix (Cayley-parametrised, +d_h² params) to test whether the DFT itself matters.

**V4 TPR binding head.** Same `q, k, r, f, u`; binding is the outer product, superposition is a matrix sum, unbinding is contraction.

```
B_i = r_i f_iᵀ ∈ ℝ^{d_h×d_h}
M_j = Σ_i α_ji B_i
o_j = M_jᵀ u_j / ‖u_j‖            = Σ_i α_ji (r_i·û_j) f_i
out_j = W_O o_j
```

Parameters identical to V3 (6·d·d_h); activation memory d_h² per position per head, which is 256 floats at d_h = 16 and 1,024 at d_h = 32. Fine at these budgets. V4 is the faithful (large) representation, V3 the compressed one; if V3 ≈ V4 the compression costs nothing at these k.

Both V3 and V4 read the full `h` and write through `W_O`: no partition of the residual stream.

Matching: V1–V4 each add parameters in the attention sublayer; the MLP hidden width of that layer is reduced so the block total is within ±2% of V0. Table of resulting MLP widths goes in `runs/param_table.md` from the automated check.

## 5. Measurements

- **Accuracy vs `n_roles` and vs budget**, Wilson 95% CI per cell, per variant. k\* per (variant, d) for B4.
- **Parameter-efficiency multiplier** (design review §4.5): logistic fit of accuracy on log P per variant per task-stratum; multiplier = exp(offset difference); bootstrap over seeds. Strata: `bind` depth 1, `bind` depth 2, `bind` confusable, slot-only `validity`, surface-differing `validity`, `bind_light`, `entail_pos`.
- **Binding-ID probes** (Feng & Steinhardt): on `bind`, train a linear probe from the residual stream at each premise's consequent position to the identity of its antecedent; test with swapped premise positions. Report decodability and the swap effect. Prediction: V3/V4 ≥ 90% at 50K; V0 < 70% at 50K.
- **TPR probes** (Lee, Viégas & Wattenberg): fit a three-factor probe `h ≈ Σ R_role ⊗ F_filler` on `bind` states and report variance explained versus a linear probe of the same parameter count. The binding heads should raise TPR-probe variance explained by ≥ 15 points over V0.
- **Inference-time ablation.** Zero the binding head's `W_O` on a trained model and re-evaluate. Prediction: accuracy on `bind` depth 2 drops ≥ 30 points; on `bind_light` ≤ 3 points. The second number is the fragmentation check (§7).
- **SAFER channel firing** `c_t` on `bind` items, for the record: it should not correlate with `confusable`.

## 6. Controls and the shortcut baseline

- `bind_light` and `entail_pos` are the binding-light arms of every contrast.
- V1 extra head is the null for V2–V4; every multiplier is reported against V1, with V0 as secondary.
- Shortcut baseline (`data/shortcut.py`, design review P8): logistic regression on bag-of-tokens plus counts, plus a **position-blind bigram** model, on every `bind` and `bind_light` split. Required ≤ 55% on `bind` (chance is 1/`n_fillers` for atom targets, so report ≤ 55% of the way from chance to 100%) before any model result counts. `bind_light` is a bag-of-tokens task by design; the baseline will solve it, which is the point: the control measures capacity for a problem that needs no binding.
- Query-role balance: `ante` and `cons` queries 50/50, so a model that ignores the role token scores ≤ 50% on confusable items.
- Order control: premise order shuffled; 10% of test items are re-evaluated under a second shuffle and the disagreement rate reported.

## 7. Acceptance tests (before any headline run)

1. **HRR bind/unbind unit test** (amended 2026-10-24 and 2026-10-25; the original k = 8 at d_h = 64 ≥ 99% bar was a spec error: 8 pairs in 64 dimensions is far past the ≥ 99% regime, and the implementation measures the predicted ~77%; the 2026-10-24 amendment's k ≤ 4 at d_h = 64 was one step past it as well, measuring 0.971 at k = 4 against 0.994 at k = 3, see the progress ledger D3 addendum and D6). Bind k random (role, filler) pairs with fillers drawn from a 32-item random codebook, superpose, unbind each role, nearest-neighbour clean-up over the codebook, 10,000 trials. Required: ≥ 99% recovery, stated as a capacity table: for every k ≤ 3 at d_h = 64, for k = 4 at d_h = 128, and for k = 8 at d_h = 256 (the bar is not lowered to meet a measurement; the regime is stated where the measurement puts it). Reported: the full recovery curve for k = 1…8 at d_h ∈ {64, 128, 256}, asserted monotone (non-increasing in k, non-decreasing in d_h, within Monte Carlo tolerance); k = 4 at d_h = 64 is a reported point on that curve (0.971). Same test for TPR (expect 100%).
2. **Gradient flows through the FFT path**: finite-difference check of `∂out/∂W_R`, `∂out/∂W_F`, `∂out/∂W_U` within 1e-4.
3. **Parameter match**: all five variants within ±2% at all six budgets, table generated.
4. **No fragmentation**: on `bind_light` at 50K, V3 and V4 accuracy within 1 point of V0, and the participation ratio of residual-stream activations (effective rank) within 10% of V0. PRISM slots cut effective rank; this is the check that the binding heads do not.
5. **Overfit test**: every variant reaches 100% train accuracy on 512 `bind` items at 50K.
6. **Generator tests** in `tests/test_tasks.py`: schema, injection property, target correctness by direct lookup, `slot_only` flags on `validity` equal the 7/4 split in §3, label balance within 2%.
7. **Shortcut baseline** ≤ 55% on every `bind` split.

## 8. Compute

Per run at ≤ 107K: 5–15 minutes on one consumer GPU (no looping in this experiment; fixed depth only). Grid: 5 variants × 6 budgets × 5 seeds (3 at 1.5M) × 3 training tasks (`bind`, `bind_light`, `entail`) ≈ 400 runs, 40–100 GPU-hours. The three SAFER ablations and V3-tied/V3-learned run at 50K and 400K only: +60 runs. Probes are post hoc on saved states, CPU. Total ≤ 120 GPU-hours.

## 9. Decision rules

- **B1 fails** (error not concentrated on slot-only pairs): binding is not the bottleneck at this scale. Stop EXP-3 after the 12K/50K cells; keep SAFER arms as in the design review.
- **B1 passes, B2 passes, B3 passes**: SAFER is aimed at the wrong target. **Drop SAFER as an operation.** Arm 3 becomes *looped core + HRR binding head*; arm 4's exit signal becomes unbinding confidence (`‖o_j‖` relative to crosstalk) instead of `c_t`. The design review's P1/P2 are re-run for the binding head in its place.
- **B2 passes, B3 also passes its kill** (SAFER ≥ 1.3 on binding-heavy): both help. Run a combined head (SAFER keys selecting, HRR binding) at 50K and 400K before deciding; publish whichever contrast is larger.
- **B2 fails on binding-heavy**: the harmonic primitive does not help at these d. If V4 (TPR) passes where V3 fails, the compression is the problem; carry V4 forward and raise d_h. If both fail, binding is a learnability problem that an attention primitive does not fix; return to depth and looping (design review P7) as the lever.
- **B2 fails its binding-light kill** (≥ 1.3): HRR is generic capacity; rename, keep it as an arm only if it also beats V1 on `entail`.
- **B4 passes**: write it up as the headline result, since it is the scaling-law shaped claim.

## 10. Code modules and interfaces

Under `src/latent_logic/`, consistent with design review §4.6:

- `models/binding.py`: `HRRHead(d, d_h, tie_unbind=False, learned_basis=False)`, `TPRHead(d, d_h)`, both `forward(h, mask) -> (out, attn)` with the same signature as `models/block.py`'s `StandardHead` and `models/safer.py`'s `SAFERHeadPair`. Pure functions `hrr_bind(r, f)`, `hrr_unbind(m, u)`, `unitary(r)` exported for the acceptance test.
- `models/block.py`: `Block(cfg)` takes `head_variant ∈ {"standard","extra","safer","hrr","tpr"}` and `variant_layer`; `match_params(cfg, target)` adjusts MLP width and returns the achieved count.
- `data/tasks.py`: `bind_records(n_roles, binding_depth, n=..., control=False, seed=0)`; `TASKS += ("bind", "bind_light")`; `validity_records` gains `slot_only` in `meta`.
- `data/shortcut.py`: bag-of-tokens and position-blind bigram baselines, CLI `python -m latent_logic.data.shortcut --task bind`.
- `probes/binding.py`: `binding_id_probe(states, records)`, `tpr_probe(states, records, rank)`; `probes/linear.py` as in the design review.
- `eval/metrics.py`: `efficiency_multiplier(runs, stratum)`, `k_star(runs, threshold=0.9)`, `participation_ratio(states)`.
- `tests/test_binding.py`: acceptance tests 1, 2 and 4; `tests/test_tasks.py` gains the generator tests of item 6.
- Config: `configs/exp3.yaml` listing variants, budgets, seeds, strata; run id = hash(config + seed); outputs `runs/<id>/metrics.jsonl` with `variant`, `budget`, `n_params`, `task`, `split`, `stratum`, `acc`, `ci`.

## 11. Sources

- Smolensky 1990, *Tensor product variable binding and the representation of symbolic structures in connectionist systems*, Artificial Intelligence 46 — [PDF](https://nessie.ilab.sztaki.hu/~kornai/2021/ESSLLI/smolensky_1990.pdf)
- Plate 1995, *Holographic reduced representations*, IEEE TNN 6(3) — [PDF](https://redwood.berkeley.edu/wp-content/uploads/2020/08/Plate-HRR-IEEE-TransNN.pdf); Plate 1991 IJCAI — [link](https://mlanthology.org/ijcai/1991/plate1991ijcai-holographic); Plate's thesis (2003 book) — [PDF](https://redwood.berkeley.edu/wp-content/uploads/2024/08/Tony-Plate-thesis.pdf)
- Kanerva 2009, *Hyperdimensional computing* — [PDF](https://cs.uwaterloo.ca/~jhoey/teaching/cogsci600/papers/Kanerva09.pdf); Gayler 2003, *VSAs answer Jackendoff's challenges* (MAP) — [arXiv cs/0412059](https://arxiv.org/pdf/cs/0412059); Kleyko et al. survey part I — [arXiv 2111.06077](https://arxiv.org/pdf/2111.06077)
- Greff, van Steenkiste & Schmidhuber 2020, *On the binding problem in artificial neural networks* — [arXiv 2012.05208](https://arxiv.org/pdf/2012.05208)
- Hiratani & Sompolinsky 2022, *Optimal quadratic binding for relational reasoning in vector symbolic neural architectures* — [arXiv 2204.07186](https://arxiv.org/pdf/2204.07186). Verified: error bound ∝ L/d_h, octonion binding beats HRR at small L, no quadratic binding beats random at large L. (The brief attributed this to Frady & Kleyko; the arXiv ID resolves to Hiratani & Sompolinsky. Frady, Kleyko et al.'s binding work is [arXiv 2009.06734](https://arxiv.org/pdf/2009.06734).)
- Schlag & Schmidhuber 2018, *Learning to reason with third-order tensor products*, NeurIPS — [link](https://papers.neurips.cc/paper_files/paper/2018/hash/a274315e1abede44d63005826249d1df-Abstract.html)
- *Attention as binding: a vector-symbolic perspective on transformer reasoning* — [arXiv 2512.14709](https://arxiv.org/abs/2512.14709). Verified: theoretical mapping (q/k = roles, v = fillers, attention = soft unbinding, residual = superposition), proposes explicit binding heads, reports no experiments. EXP-3 is the experiment it lacks.
- Lee, Viégas & Wattenberg 2026, *Tensor product representation probes reveal shared structure across linear directions* — [arXiv 2605.09967](https://arxiv.org/abs/2605.09967), ICML 2026
- Feng & Steinhardt 2023, *How do language models bind entities in context?* — [arXiv 2310.17191](https://arxiv.org/abs/2310.17191), ICLR 2024
- Marchetti, Kunin, Myers, Acosta & Miolane 2026, *Sequential group composition: a window into the mechanics of deep learning* — [arXiv 2602.03655](https://arxiv.org/abs/2602.03655). Verified: two-layer width exponential in sequence length; depth via associativity reduces it.
- design review prior art for the SAFER arm: Cog Attention [arXiv 2411.07176](https://arxiv.org/abs/2411.07176); Differential Transformer [arXiv 2410.05258](https://arxiv.org/abs/2410.05258).
