# Experiment map

Five designed experiments plus the arm grid from `design review spec` §4, ordered by information per GPU-hour. Two tracks that share a question and nothing else in hardware: the **small-model track** (3K–1.5M parameters, trained from scratch, one consumer GPU) and the **pretrained track** (open 270M–7B models, 24–48 GB GPU).

The question both tracks ask: *which algebraic structures does gradient descent represent linearly, in what basis, and at what cost in width or depth?* The small-model track answers it for logic by construction; the pretrained track asks whether the same structures appear, universally, in models trained on language.

| ID | Experiment | Track | GPU-h | Decides |
| --- | --- | --- | --- | --- |
| [EXP-1](EXP-1-walsh-characters.md) | Walsh characters: do logic models represent Boolean functions in the Fourier basis, universally across seeds? | small | 25–35 | the basis; whether looped iterations raise Fourier degree one level at a time |
| [EXP-2](EXP-2-group-complexity-depth.md) | Group complexity vs depth: a five-rung ladder (Boolean monoid, Z2, Z5, F20, S5) at matched surface | small | 60–90 | whether the missing primitive is depth; underwrites P7 |
| [EXP-3](EXP-3-binding-primitive.md) | Binding primitive: HRR and TPR heads vs SAFER vs plain heads on slot-assignment items | small | ≤ 120 | which head, if any, goes into arms 3 and 4 |
| [Arms](../design review.md#part-4--build-specification) | Arms 1–5 and SAFER ablations on `evaluate`, `entail`, `chain`, `fixedpoint` | small | 150–400 | P1–P9 |
| [EXP-4](EXP-4-compile-periodic-features.md) | Compile the number helix as rotation plus corrector; bypass to skip layers | pretrained | ≈ 50 | whether circuit → closed form saves real compute |
| [EXP-5](EXP-5-universal-constants.md) | Universal constants: commitment depth, residual null space, superposition density, attention entropy regimes, periodic features across 20 models | pretrained | ≈ 240 | which structures are universal and worth building on |

## Order

**Tier 0, CPU, before any training.** Generators and acceptance tests for every experiment: Kripke iteration (`logic/kripke.py`), `entail` with decorrelated surface statistics, 2-SAT entailment for large atom counts (`logic/twosat.py`), the composition ladder (`logic/groups.py`, `logic/composition.py`), `bind` and `bind_light`, `logic/walsh.py`, the HRR bind/unbind unit test, and the shortcut baseline (`data/shortcut.py`) on every split. Nothing trains until the shortcut baseline is ≤ 55% everywhere it is meant to be.

**Tier 1, pilot, ≈ 15 GPU-h.** EXP-1 at 50K and 107K, and EXP-2's Boolean-monoid and Z2 rungs at 107K, arms 1 and 2 only. This checks the training recipe, the convergence exit and the parameter matching, and gives the first reading on whether iterations track depth (P4, P7).

**Tier 2, the three design experiments, ≈ 110–245 GPU-h.** EXP-1 and EXP-2 in full, then EXP-3. They run before the arm grid because they decide what the arms are measuring: EXP-1 says what basis to probe, EXP-2 says whether depth is the whole story, EXP-3 says whether the head in arms 3 and 4 should be SAFER, HRR, or nothing.

**Tier 3, arm grid.** Run with the head EXP-3 selected. If EXP-3's B1–B3 pass, arm 3 becomes looped core + HRR head and arm 4's exit signal becomes unbinding confidence; the SAFER ablation table shrinks to the `+`/`−` and untied controls needed to close P1.

**Pretrained track, in parallel.** EXP-4 first (≈ 50 GPU-h, Llama-3.2-1B as the primary model, since its single-token numerals up to 999 give the cleanest bypass test), then EXP-5. EXP-5's periodic-feature inventory feeds EXP-4's generalisation hypothesis (H-d); its commitment-depth measurement is the layer-level version of the "knows before it says" work and needs no small-model result.

## Decisions taken in integration

These reconcile the five designs with each other and with `design review`. Each is a change to the spec there.

1. **`evaluate` uses 5 atoms, not 3.** EXP-1 needs 32 Walsh characters to separate memorisation from mechanism; 3 atoms gives 8. This also resolves `design review` M5. `entail` stays at ≤ 3 atoms for truth-table labelling; EXP-2's `twosat.py` labels larger instances.
2. **Positional scheme: learned absolute, length 256, for all small-model runs.** EXP-1 needs fixed assignment slots; EXP-2's group rungs need 256 tokens. Length extrapolation results in EXP-2 are therefore confounded by positions, as `design review` §4.2 warned; EXP-2 reruns its extrapolation split with RoPE at 107K as a check.
3. **Z2 rungs carry a random-polarity distractor in every record.** Without it, counting `¬` tokens is a perfect label shortcut (EXP-2 acceptance test 3).
4. **`validity` records gain `meta.slot_only`.** Seven of the eleven rule/fallacy pairs have identical token multisets and differ only in slot assignment; EXP-3 uses this stratification, and it costs no new generator.
5. **One `data/shortcut.py`, one `eval/metrics.py`.** EXP-2 and EXP-3 each specified their own; merge to `bag_of_tokens_lr`, `knn_lookup`, `local_window_baseline`, `mutual_information` and `efficiency_multiplier`, `critical_k`, `participation_ratio`, `iteration_slopes`.
6. **One `models/block.py` with `head_variant ∈ {standard, extra, safer, hrr, tpr, diff}`** and `match_params(cfg, target)`. Arms and EXP-3 variants are configs, not code paths.
7. **EXP-5's kill bar stands:** fewer than two of five candidates coming out learned-universal means the systematic constant hunt is unproductive and EXP-4 becomes a one-off.
8. **Pretrained code lives in separate packages** (`src/compile_probe/`, `src/constants_probe/`) with torch and model-weight dependencies; `latent_logic/logic` and `latent_logic/data` stay dependency-free.

## Shared infrastructure, build once

| Module | Used by |
| --- | --- |
| `models/block.py`, `models/fixed.py`, `models/looped.py`, `models/halting.py`, `models/safer.py`, `models/binding.py` | arms, EXP-1, EXP-2, EXP-3 |
| `data/shortcut.py` | every split's acceptance test |
| `data/splits.py` (+ `formula_split`, `extrapolation_split`, `order_transfer_split`) | all small-model |
| `probes/activations.py`, `probes/linear.py` | EXP-1, EXP-2, EXP-3, arms P9 |
| `eval/metrics.py`, `eval/scaling.py` | all small-model |
| run config → `runs/<hash>/metrics.jsonl` | all |

## Decision cascade

- EXP-2 shows depth alone explains the ladder (arm 2 flat, slopes ordered by group) **and** EXP-3 shows no head beats a plain extra head → the primitive is recurrence; drop arms 3–5 and spend the arm budget on halting and legibility (P4, P9).
- EXP-3 B1–B3 pass → binding is the paid-for operation; SAFER is retired as an operation and kept only as the `+`/`−` control; the programme's architectural claim becomes the HRR head.
- EXP-1 finds a hybrid basis (characters for parity, point basis for AND/OR) → the spectral probes in the arm grid are stratified by connective, and the "primitive from mechanism" argument gains a concrete target: a cheap parity path.
- EXP-4 promotes (bypass saves ≥ 30% FLOPs, ≥ 10% wall-clock at ≤ 1 pt cost) → the circuit-to-closed-form programme is real and the deferred swarm/compiler work has a first module to build around. EXP-4 narrows to a toy → the compile idea stays at the level of EXP-5's inventory.
- EXP-5 finds ≥ 2 learned-universal constants → each feeds its named consumer (periods → EXP-4; commitment depth → early exit; null space and density → width design). Fewer → stop hunting constants systematically.

## Totals

Small-model track: 110–245 GPU-h for EXP-1–3, then 150–400 for the arm grid, prunable by the cascade above. Pretrained track: ≈ 290 GPU-h and ≈ 200 GB of cached covariances and SAE weights. Everything on the small-model track runs on one consumer GPU; EXP-5 wants 48 GB.
