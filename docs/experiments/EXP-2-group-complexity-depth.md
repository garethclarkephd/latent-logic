# EXP-2: Does required depth track algebraic complexity?

Status: design, 2026-10-24. Depends on `design review spec` §2.3, §4.3, §4.4 and prediction P7. Task name: `compose`.

## 1. Question and why it matters

A k-link inference chain is a composition of k maps. The algebraic structure those maps live in fixes how much serial computation the composition needs. Circuit complexity gives the ladder:

- Composition in an abelian or solvable group is counting, which lies in TC⁰. Constant-depth threshold circuits compute it, and Liu et al. 2023 show constant-depth transformer shortcuts exist for every solvable automaton.
- Composition in a non-solvable group (S5, A5) is NC¹-complete (Barrington 1989). No constant-depth shortcut exists unless TC⁰ = NC¹. Depth must grow as log k.
- Fixed-depth transformers sit in TC⁰ (Merrill & Sabharwal 2023). Log depth buys regular-language recognition and connectivity (Merrill & Sabharwal 2025). Recurrence or chain of thought buys the same with iterations ∝ k.
- Marchetti et al. 2026 make this concrete for learned networks: recurrent nets compose k group elements in k steps, deep feed-forward nets in log k layers, two-layer nets need width exponential in k.
- Empirically, parity (Z2 composition, which is TC⁰) is already hard for fixed-depth transformers (Hahn 2020; Delétang et al. 2023). The gap between what TC⁰ can express and what gradient descent finds is itself a result to measure.

The programme needs to know which inference structures need serial depth or recurrence and which need width, so that architectural primitives are aimed at the right bottleneck. If the looped core (arm 2) is what makes chains tractable, attention operations such as SAFER are at best a sample-efficiency bias on top of depth. This experiment also underwrites P7 (arm 1 fails polarity-flip chains at k ≈ L+2; arm 2 flat to k = 8) by placing P7 inside a ladder with a theory-predicted ordering, so a P7 result can be read as "depth tracks complexity" rather than "parity is odd".

## 2. Hypotheses

Measurement conventions. `k*` is the critical chain length: the largest k at which the Wilson 95% lower bound on accuracy is ≥ 90%, interpolated from a logistic fit of accuracy against k. `slope` is the OLS slope of mean iterations-to-halt against k for correctly solved items. All contrasts paired across 5 seeds, Wilcoxon, α = 0.05. "Flat" means ≥ 95% at every k ≤ 8.

Default arm 1 has L = 4 layers (design review §4.3). In-distribution (ID) means trained and tested on k = 1…8 jointly; extrapolation (EX) means trained on k ≤ 4 and tested on k = 5…8.

| ID | Prediction (sorted order, 107K, ID unless stated) | Kill criterion |
| --- | --- | --- |
| H1 | Arm 1 ordering of k*: `R0 (bool) = 8 > Z2 ≈ Z5 > F20 > S5`, with Z2 k* ∈ [4, 7] (P7: ≈ L+2 = 6), F20 k* ≤ Z5 k* − 1, S5 k* ≤ 4 (≈ 2^(L−2)) | Z2 flat (P7 dead) or S5 k* ≥ F20 k* (complexity does not order depth) |
| H2 | Arm 2 flat on every rung to k = 8 | Arm 2 k* < 8 on any group rung at 107K and 400K |
| H3 | Arm 2 iteration slopes: R0 ≤ 0.2 it/link; Z2 0.5–1.0; Z5 within 0.2 of Z2; S5 ≥ Z2 + 0.3 | S5 slope ≤ Z2 slope, or all slopes within seed CI of each other |
| H4 (shortcut, Liu) | EX at k = 8: arm 1 Z2 ≤ 60%, S5 ≤ 55%; arm 2 Z2 ≥ 85%, S5 ≥ 70%; R0 ≥ 95% for both arms | Arm 2 EX within 5 pts of arm 1 on Z2 and S5 |
| H5 (FLOPs-matched) | Arm 1 with L = mean arm-2 iterations matches arm 2 ID within 3 pts, trails by ≥ 15 pts on S5 EX | FM arm matches arm 2 on EX too (weight sharing adds nothing; depth alone is the primitive) |
| H6 (probe) | Linear probe on arm-2 state at iteration t decodes the partial product of the first t links at ≥ 80% (Z2: 2-way parity; S5: 5-way tracked atom) on held-out items | < 60% (iterations are not sequential composition steps) |
| H7 (order) | Shuffled premises cost ≤ 1 in k* on every rung for both arms (stage digits make lookup cheap) | Shuffled R0 k* < 6 (path-following dominates; analyse sorted order only) |

## 3. Task ladder

### 3.1 Skeleton shared by every rung

Atoms are two tokens, letter and stage: `x 3` is atom x at stage 3. A chain has stages 0…k. Every link maps stage i atoms to stage i+1 atoms with implications. The premise fixes the state at stage 0; the conclusion states the state at stage k. Valid/invalid is semantic entailment. Shuffled order permutes the premise list; sorted order lists links by stage. Distractors are 1–3 links between spare letters `d e f` at random stages with random polarity (`d 3 → ¬ e 4`). The minimal pair shares premise order, distractors and conclusion, and differs in one broken link (`meta.broken_at`, on the invalid member only), so that both members have the same token multiset on Z2 and the same conclusion on every rung.

Vocabulary (35 tokens): letters `v w x y z d e f`; stage digits `0 … 8`; `¬ ∧ ∨ → ( ) , ⊢ ;`; `= 0 1 ⊥` (shared with other tasks); `valid invalid`; `<bos> <eos> <pad> <sep>`. Positional encoding to length 256 (group rungs reach ≈ 245 tokens at k = 8; R0 and Z2 stay under 96). Record the positional choice; it is a confound for EX.

Why stage digits: they make "find the next link" a lookup by digit rather than a search, so path-following cost is near constant and the rungs differ only in the composition. H7 checks this.

### 3.2 Rungs

| Rung | Structure | Link labels | Tokens/link | Theory depth |
| --- | --- | --- | --- | --- |
| R0 | Boolean monoid ({ok, broken}, ∧) | identity | 5 | 1 |
| Z2 | cyclic, abelian | flip / no flip (semantic); contraposed / plain (surface) | 12–14 (two implications) | 1 (TC⁰), empirically L+c |
| Z5 | cyclic, abelian | translation x → x + b mod 5 | 29 | 1 (TC⁰) |
| F20 | solvable, non-abelian | affine x → ax + b mod 5 | 29 | const (Liu Thm 2), > Z5 |
| S5 | non-solvable | any permutation of 5 letters | 29 | ⌈log₂ k⌉ + 1 |

**R0, Boolean monoid.** Existing `chain(k, "mp")` re-rendered with stage atoms: `x 0 , x 0 → x 1 , … ⊢ x k`. Broken variant reverses one link (existing `broken_at`). Validity is ∧ over links of "link intact"; the monoid is idempotent with absorbing element `broken`. Detecting any reversed link is one attention layer. This is the rung that must stay flat.

**Z2, polarity.** Sample polarities `s_0 … s_k ∈ {+, −}`. Each link is written as a map on both states, two implications (`x i → x i+1 , ¬ x i → ¬ x i+1`, or the flipped pair; Tier 0 spec issue 4), so the last link does not state the final polarity outright. Premise `s_0 x 0`; valid conclusion is the stage-k literal after the composed flips. The invalid member keeps that conclusion and toggles one uniformly chosen link's flip (`meta.broken_at`), adjusting `contra` and implication order so that both members have identical token, bigram and trigram multisets. The answer is `s_0 · parity(flips)`. Sub-family `contra`: each link is contraposed as a whole (both implications together; design review M3), which flips the surface and leaves the semantics fixed, so surface polarity count is decorrelated from the semantic flip count. Contraposing each implication independently would leak the flip bit. The ¬-count-parity shortcut is killed by the pair construction (the members share the ¬ count) and by the distractors (acceptance test 3). On Z2 the premises of an invalid item entail ¬conclusion.

Example, k = 3, sorted:

```
input:  x 0 , x 0 → ¬ x 1 , ¬ x 1 → ¬ x 2 , ¬ x 2 → x 3 , d 1 → ¬ e 2 ⊢ x 3
target: valid        (pair member: same conclusion, one link's flip toggled → invalid)
meta:   rung=Z2 k=3 flips=[1,0,1] product=0 depth_parallel=3 steps_sequential=3
```

**Z5, F20, S5 on five letters.** State at stage i is which of `v w x y z` is true. Link i is a permutation π_i written as five implications `v i → π(v) i+1 , …`. Premise: one letter at stage 0. Valid conclusion: the image of the start letter under π_{k−1} ∘ … ∘ π_0 at stage k. The invalid member keeps this conclusion and replaces one uniformly chosen link's permutation by one that sends the tracked letter elsewhere (`meta.broken_at`); its conclusion is then not entailed. Z5 draws π_i from the 5 translations, F20 from the 20 affine maps, S5 from all 120 permutations. Surface form is identical across the three rungs, so the only difference is the group. Tracking one point through k explicit permutations is exactly a width-5 permutation branching program, which is Barrington's NC¹-complete object for S5 and a TC⁰ counting problem for Z5 and F20.

Example, S5, k = 1, π = (v w x)(y z):

```
input:  v 0 , v 0 → w 1 , w 0 → x 1 , x 0 → v 1 , y 0 → z 1 , z 0 → y 1 ⊢ w 1
target: valid        (pair member: same conclusion, one link's permutation replaced → invalid)
```

Why not S3 vs S5: S3 needs 17 tokens per link and 3 letters, S5 needs 29 and 5, so a difference between them is confounded with length and alphabet. F20 (solvable) and Z5 (abelian) on the same five letters give the solvable/non-solvable contrast at matched surface. S3 is dropped. A5 is available as a check that the S5 result is about non-solvability and not group order (optional cell).

Why Z4 via chained equivalences is dropped: a two-atom state with `↔` links costs 10 tokens per link and introduces a new connective; Z5 as translations gives the abelian-beyond-Z2 rung at zero extra vocabulary and matched to F20 and S5.

### 3.3 Meta fields

`depth_parallel = ⌈log₂ k⌉ + 1` on every group rung (associative pairwise tree plus readout), 1 on R0. `steps_sequential = k` on every rung. Add `depth_theory`: 1 for R0, Z2, Z5, F20 and `⌈log₂ k⌉ + 1` for S5; which of the three iterations-to-halt tracks is a result. Also `rung`, `group`, `order`, `k`, `n_distractors`, `elements` (link labels), `partial_products` (list of length k for the probe), `start`, `end`, `flips`, `n_negations`, `pair_id`, and `broken_at` (invalid members only: the index of the broken link, uniform over link positions; the invalid member's chain meta `elements`, `flips`, `end`, `product` and `partial_products` describe its own chain and differ from the valid member's from the broken link on).

### 3.4 Labelling

Truth tables are infeasible at 45 atoms. All premises are literals or two-literal implications, so entailment reduces to 2-SAT: `P ⊨ l` iff `P ∪ {¬l}` is unsatisfiable, decided by strongly connected components of the implication graph. Labels stay semantic. The labeller is cross-checked against `formula.entails` on every record with ≤ 12 atoms (acceptance test 1).

### 3.5 Sizes and splits

Per (rung, order, k): 600 train pairs, 100 val, 100 test; k = 1…8 gives 9,600 train records per (rung, order), 96K train records total. Splits: ID (all k), EX (train k ≤ 4, test 5…8), and for H7 a shuffled-only test on sorted-trained models.

## 4. Models and budgets

From design review §4.3: budgets 50K, 107K, 400K; pre-norm blocks, GELU MLP, tied embeddings, dropout 0; params matched within ±2% per budget, exact counts logged. Arm 1 uses L = 4 distinct layers at these budgets, d shrunk to fit. Arm 2 is the looped core with convergence exit (KL < τ, T_max = 16), trained with iteration count ~ LogNormal(log 6, 0.5), backprop through the last 4 iterations. Arm 4 (SAFER consistency exit) is optional and runs only on Z2 and S5 at 107K. The FLOPs-matched control (arm 1-FM) is arm 1 with L = round(mean arm-2 iterations on the same rung) distinct layers, params matched by shrinking d; run at 107K. Training per §4.4, with max steps capped at 50K (96K records; patience 10K). One model per (rung, split, arm, budget, seed), trained on both orders mixed. Seeds: 5.

## 5. Measurements and analysis

1. Accuracy vs k per rung, arm and order, Wilson CIs; `k*` per curve by logistic fit, bootstrap CI over seeds.
2. Ordering (H1): Kendall τ between theory rank (R0 < Z2 ≈ Z5 < F20 < S5) and observed k* rank; pairwise Wilcoxon for F20 vs Z5 and S5 vs F20.
3. Iterations-to-halt vs k: OLS slope per rung for arms 2 and 4; Spearman ρ against `steps_sequential`, `depth_parallel`, `depth_theory`; best fit by AIC.
4. Shortcut test (H4): EX accuracy at k = 5…8; shuffled-order transfer on sorted-trained models (H7); accuracy against distractor count at fixed k.
5. FLOPs-matched contrast (H5): arm 1-FM vs arm 2 on ID and EX, paired by seed.
6. Running-product probe (H6): freeze arm 2, take the residual state at the conclusion position after iteration t, fit a linear probe to `partial_products[min(t·c, k)]` for c ∈ {1, 2}, 5-fold by item, chance reported (50% Z2, 20% S5). c = 2 fitting better means the loop composes two links per iteration.
7. Scaling: `k*` against log params per rung and arm (design review §2.5).

## 6. Controls

- Shortcut baseline (P8): logistic regression on bag-of-tokens plus counts (¬ count, ¬ count mod 2, per-letter counts, premise count) must score ≤ 55% on every (rung, k, order) test set.
- Lookup baseline: 1-nearest-neighbour by token Hamming distance over the train set must score ≤ 55% on test.
- Local baseline: a classifier that sees only the last link and the conclusion must score ≤ 55%.
- Distractor-count control: accuracy must not depend on distractor count at fixed k (slope within CI of 0) for any model that passes H2.
- Random premise order: the shuffled condition on every rung, trained and as a transfer test (H7).
- Group-order control: A5 cell (60 elements) at 107K to separate non-solvability from group size.

## 7. Acceptance tests

1. 2-SAT labeller agrees with `entails` on 100% of records with ≤ 12 atoms (all k ≤ 2 group records, all k ≤ 5 Z2 and R0 records).
2. Generated permutation sets have the right closure: Z5 order 5, F20 order 20, A5 order 60, S5 order 120; `is_solvable` returns True for Z5 and F20 and False for A5 and S5.
3. Mutual information between the label and each of {¬ count, ¬ count mod 2, token count, distractor count, conclusion letter} < 0.01 bits per (rung, k).
4. Shortcut, lookup and local baselines ≤ 55% on every split.
5. Every valid conclusion equals the composed product applied to the start; every invalid pair member is not entailed (checked by the labeller and by the group arithmetic independently).
6. Max token length ≤ 256; R0 ≤ 96; Z2 ≤ 143 (k = 8, three distractors; two implications per link).
7. Parameter counts within ±2% at each budget for arms 1, 1-FM, 2, 4.
8. Overfit test: every arm reaches 100% train accuracy on 512 S5 items at 50K.
9. Convergence exit fires before T_max on ≥ 95% of items for arm 2 at 107K on Z2.

## 8. Compute

Group rungs use 256-token contexts, four times design review's 64, and arm 2 runs up to 16 iterations. Per run at ≤ 107K with 50K steps × 256 batch: 5–15 min on one consumer GPU; 400K about 25 min.

Runs: arms 1 and 2 × 3 budgets × 5 rungs × 5 seeds × ID = 150; EX at 107K and 400K = 100; arm 1-FM at 107K, both splits = 50. Total 300 runs, 60–90 GPU-hours. Optional: arm 4 on Z2 and S5 at 107K (20 runs) and the A5 cell (30 runs), +15 GPU-hours. Baselines and probes are CPU, under 2 hours.

## 9. Decision rules

- H1 and H2 pass: algebraic complexity orders required depth and recurrence removes the ceiling. The missing primitive for chained inference is serial depth, not an attention operation. Arm 2 stays the core; SAFER's claim narrows to sample efficiency (P1, P2), tested on `entail`, not on chains.
- H1 passes with Z2 ≈ S5 for arm 1: the bottleneck is learnability, not expressivity, which is the regime where an inductive bias can matter. Follow up with arm 3 (SAFER heads) on Z2 vs Z5, since Z2 is the only rung whose hard part is polarity.
- Z2 flat for arm 1 (P7 dead) but S5 falls: the parity framing in design review M3 is wrong and the group framing is right. Replace P7 with the S5 version.
- Arm 1 flat ID, EX collapses (H4): Liu-style shortcuts. Report k* from EX only.
- Arm 1 flat on ID and EX including S5: fixed depth suffices here; stop investing in looping for chains, keep it for `evaluate` and `fixedpoint`.
- H5: FM arm matches arm 2 on EX: depth is the primitive, weight sharing a convenience; a deeper arm 1 becomes the P1 baseline. FM arm trails: weight sharing drives length generalisation and the looped core is justified beyond compute allocation.
- H3 fails: the loop is not composing one link per iteration; check H6. If H6 also fails, keep the latent curriculum weight > 0 and treat P9 as at risk.
- H3 and H6 pass: iterations are composition steps tracking `steps_sequential`; score arm 4's governor against `depth_theory`.

## 10. Code modules and interfaces

All under `src/latent_logic/`. No third-party dependencies outside `models/`, `train/`, `eval/`, `probes/`.

- `logic/groups.py`: `Perm = tuple[int, ...]`; `compose`, `inverse`, `closure(generators)`, `is_solvable(elements)` (derived series); `GROUPS = {"Z5", "F20", "A5", "S5"}` as generator sets on 5 points; `sample(group, rng)`.
- `logic/twosat.py`: `entails_2cnf(premises, conclusion) -> bool` by implication-graph SCC; raises on a non-2-CNF premise.
- `logic/composition.py`: `composition_chain(rung, k, order, distractors, invalid, rng, pair_id) -> Instance`, with `extra` holding the §3.3 meta; `StageAtom(letter, stage)` renders as `letter stage`; R0 and Z2 reuse `chain`'s skeleton.
- `data/tasks.py`: `composition_records(rungs, ks=range(1, 9), orders=("sorted", "shuffled"), per_cell=600, max_distractors=3, seed=0)` yielding `{id, task: "compose", input, target, meta}` with `meta.depth_parallel`, `meta.steps_sequential`, `meta.depth_theory`, and `meta.min_steps` as alias of `depth_parallel`; registered in `GENERATORS`.
- `data/splits.py`: `extrapolation_split(records, key="k", train_max=4)`, `order_transfer_split`.
- `data/shortcut.py`: `bag_of_tokens_lr`, `knn_lookup`, `local_window_baseline`, `mutual_information`; CLI prints the acceptance table.
- `models/fixed.py` takes `n_layers` so arm 1-FM is a config change; other models per design review §4.6.
- `eval/critical_k.py`: `critical_k(acc_by_k, threshold=0.9) -> (k_star, ci)`; `eval/iterations.py`: slopes and correlations against the three depth fields.
- `probes/running_product.py`: iteration-t states at the conclusion position, linear probes against `meta.partial_products`.
- `configs/exp2_compose.yaml`; run id = hash(config, seed); outputs to `runs/<id>/metrics.jsonl`.
- `tests/test_compose.py`: acceptance tests 1–6.

## 11. Sources

- Barrington 1989, Bounded-width polynomial-size branching programs recognize exactly those languages in NC¹ — [JCSS record](https://www.datalearner.com/academic/journal-papers/0022-0000/volumes-and-issues/126/paper-detail/112093); [lecture notes on the theorem](https://people.cs.umass.edu/~immerman/cs601/BarringtonThmLect.pdf)
- Hahn 2020, Theoretical Limitations of Self-Attention in Neural Sequence Models — [TACL](https://aclanthology.org/2020.tacl-1.11)
- Merrill & Sabharwal 2023, The Parallelism Tradeoff: Limitations of Log-Precision Transformers — [arXiv 2207.00729](https://arxiv.org/abs/2207.00729)
- Merrill & Sabharwal 2024, The Expressive Power of Transformers with Chain of Thought — [arXiv 2310.07923](https://arxiv.org/abs/2310.07923)
- Merrill & Sabharwal 2025, A Little Depth Goes a Long Way: The Expressive Power of Log-Depth Transformers — [arXiv 2503.03961](https://arxiv.org/abs/2503.03961)
- Delétang et al. 2023, Neural Networks and the Chomsky Hierarchy — [arXiv 2207.02098](https://arxiv.org/abs/2207.02098)
- Liu, Ash, Goel, Krishnamurthy, Zhang 2023, Transformers Learn Shortcuts to Automata — [arXiv 2210.10749](https://arxiv.org/abs/2210.10749)
- Marchetti, Kunin, Myers, Acosta, Miolane 2026, Sequential Group Composition: A Window into the Mechanics of Deep Learning — [arXiv 2602.03655](https://arxiv.org/abs/2602.03655)
- Geiping et al. 2025, Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach — [arXiv 2502.05171](https://arxiv.org/abs/2502.05171)
- Zhang, Li, Van den Broeck 2022, On the Paradox of Learning to Reason from Data — [arXiv 2205.11502](https://arxiv.org/abs/2205.11502)

Verified by search on 2026-10-24: Marchetti et al. abstract (k steps recurrent, log k depth, exponential width); Liu et al. Theorems 1–2 (constant-depth shortcuts for solvable semiautomata, log depth for S5 and A5 unless TC⁰ = NC¹, sharp length-generalisation failure); Merrill & Sabharwal 2025 abstract (log depth gives regular languages and connectivity; depth more efficient than width or CoT). Barrington, Hahn and Delétang confirmed by locating the papers; theorem statements from memory.
