# latent-logic

Small-model experiments testing whether weight-tied looped transformers gain reasoning depth over parameter-matched fixed-depth transformers on propositional-logic tasks where the minimum computation for every item is known exactly.

![Visual abstract](docs/figures/visual-abstract.svg)

**[Open interactive visual abstract →](https://garethclarkephd.github.io/garethclarkephd/visuals/latent-logic/interactive.html)**

This repository restarts the **MiniLang v2** (planned synthetic-grammar control for agreement tracking) and **SAFER** (*Subversion Attention For Efficient Reasoning*) work. Standard transformer attention is purely additive (softmax-weighted sums), so negation, contradiction, and suppression must be built across multiple layers; SAFER is this project's name for a planned attention mechanism that adds a native negation/suppression operation directly to attention. The design rationale is in [`docs/design.md`](docs/design.md); the original briefs are in [`docs/background/`](docs/background/).

## Background

A standard transformer processes each input in a fixed number of layers, which sets theoretical bounds on the serial computation it can execute in one forward pass ([1, 2](docs/results/tier1-synthesis.md#references)), with harder serial tasks requiring more depth or intermediate steps ([3](docs/results/tier1-synthesis.md#references)). Weight-tied recurrence—applying the same transformer block repeatedly with an adaptive exit rule—has been proposed to supply variable depth without adding parameters ([5, 6](docs/results/tier1-synthesis.md#references)), and looped architectures have been reported to generalise to longer or harder algorithmic instances ([7–9](docs/results/tier1-synthesis.md#references)).

Empirical claims on reasoning benchmarks remain difficult to interpret because models can reach high accuracy via surface statistical shortcuts ([11, 12](docs/results/tier1-synthesis.md#references)), accuracy falls as the computation deepens ([13](docs/results/tier1-synthesis.md#references)), and shallow transformers can solve automata tasks in fewer layers than sequential steps through brittle shortcuts that collapse out of distribution ([4](docs/results/tier1-synthesis.md#references)).

## Motivation

In natural-language reasoning benchmarks, the true minimum computation required by an item is rarely known, so depth limits, capacity limits, and dataset shortcuts blur together. This repository strips the problem down to formal logic (propositional formulas, implication chains, Kripke least fixed points, and role-filler binding). Every label is computed by truth table or proof search, never by templates, and every record carries its exact parallel depth (`meta.depth_parallel`, roughly `ceil(log2 k)` for a `k`-link chain; [4](docs/results/tier1-synthesis.md#references)) and sequential step count (`meta.steps_sequential`).

## Pre-Registered Questions

The multi-seed comparison ([`docs/results/tier1-synthesis.md`](docs/results/tier1-synthesis.md)) tests three questions registered before training ([21](docs/results/tier1-synthesis.md#references)):

1. **Adaptive depth tracking:** Under convergence-based exiting (never supervised by `min_steps`), does the looped model's iteration count increase with required task depth?
2. **Fixed-depth ceiling:** Does a parameter-matched fixed-depth transformer (`L = 4`) fail beyond a predictable chain length on polarity-flipping chains (`Z2`) while remaining flat on the no-flip control rung (`R0`)?
3. **Architecture separation after shortcut removal:** Do fixed-depth and looped models differ reliably across 18 seeds per arm once positional and linear shortcuts are excluded?

A clean negative answer is treated as equally informative because weight-tied looping is widely proposed as a route to depth generalisation.

## Falsification Strategy

- **Tier-0 surface-baseline gate:** Every generated dataset must pass five non-reasoning shortcut baselines (order-free bag of tokens, kNN, exact match, local window, and position-blind bigram) before model training. Normalised gain over the majority class must satisfy `g = (acc - majority) / (1 - majority) <= 0.10` (two-sided for binary tasks, flagging systematic anti-predictors as `FAIL (inverted)`). Gate rule recorded as decision D4 in [`docs/plans/2026-10-24-tier0-progress.md`](docs/plans/2026-10-24-tier0-progress.md).
- **Counterfactual position & parity probes:** Linear gates do not catch every positional shortcut. Any positive chain-composition result must survive counterfactual position shifts on trained checkpoints ([14, 15](docs/results/tier1-synthesis.md#references)).
- **Multi-seed distributions:** GPU runs with identical configuration and seed diverge across curriculum stages ([18–20](docs/results/tier1-synthesis.md#references)). A two-seed split cannot reach `p < 0.05` under two-sided Fisher's exact test (best 2-vs-2 split: `p = 0.333`); Phase 2 uses 18 seeds per arm (83.3% power at 0.75 vs 0.25, 95.8% at 0.80 vs 0.20; [22](docs/results/tier1-synthesis.md#references)).
- **No-leakage metadata:** Neither `meta.depth_parallel` nor `meta.steps_sequential` is ever exposed as a halting target.

## Methodology

- **Two matched model arms:** Arm 1 is a pre-norm fixed-depth transformer (`L = 4` layers). Arm 2 applies one weight-tied transformer block repeatedly ([5](docs/results/tier1-synthesis.md#references)) with sampled training iterations and a convergence exit at test time. Total parameters (including position tables) are matched within ±2% across 50K, 107K, and 400K budgets (measured `-0.21%` to `+0.10%` in pilot cells). Arms 3–5 (including SAFER variants) are planned in [`configs/arms.yaml`](configs/arms.yaml).
- **Task suite (12 seeded generators):** `evaluate` / `evaluate_pos` (truth evaluation), `validity` (11 inference rules paired with surface-matched fallacy minimal pairs), `chain` (modus ponens / modus tollens chains), `sat` (joint satisfiability), `fixedpoint` (Kripke classes), `compose` (ladder `R0`, `Z2`, `Z5`, `F20`, `S5`), `entail` / `entail_pos`, `bind` / `bind_light` (role-filler binding with Holographic Reduced Representation and Tensor Product Representation primitives), and `good` (benefit-without-harm comparison across 2–8 parties).
- **Splits & reproducibility:** Supports threshold, compound/CFQ-style, minimal-pair, formula, function, and group splits. All generators are deterministic from `--seed` with zero duplicate `input` values per call; generated JSONL data is gitignored and regenerated from command lines.

## Preliminary Results (Tier 1 Pilot — 94 Runs)

**Results so far are pilot readings at one or two seeds; they do not pass or fail any pre-registered prediction.** Full synthesis, claim-by-claim audit, and verified references live in [`docs/results/tier1-synthesis.md`](docs/results/tier1-synthesis.md); ruled-out hypotheses live in [`docs/results/tier1-ruled-out.md`](docs/results/tier1-ruled-out.md).

- **Surface gate passed, yet shortcut survived:** On the `compose_x5` corpus, models reached 8-step chains using a position-parity cue invisible to linear position-aware baselines (<= `0.524`). Counterfactual position shifts across 12 cells read *partial* (8 cells cue used, 2 partial, 2 unreadable; [`docs/results/z2-parity-check.md`](docs/results/z2-parity-check.md)).
- **After removing the cue (fixed-width literals):** On the [re-pilot](docs/results/compose-repilot.md), the fixed-depth model solved the no-flip control rung (`R0`) across lengths `k = 1..8` (`>= 0.998` on both seeds) and stayed at chance on `Z2`. Across 12 follow-up runs with fixed-width literals, no early stop, and 4x corpus size, **no run composed beyond 2 steps** ([`z2-fixed.md`](docs/results/z2-fixed.md), [`z2-fixed-full.md`](docs/results/z2-fixed-full.md), [`z2-fixed-x4.md`](docs/results/z2-fixed-x4.md)).
- **Corpus-size opening paradox:** With [four times the data](docs/results/z2-fixed-x4.md) and a staged curriculum, 0 of 4 `Z2` runs passed even the 1-link stage over 200,000 steps, while quarter-size subsets of the exact same corpus learned within 5,000 steps on Arm 1 ([`z2-fixed-x4-size-check.md`](docs/results/z2-fixed-x4-size-check.md))—echoing parity-learning plateaus ([16](docs/results/tier1-synthesis.md#references)).
- **GPU non-determinism confirmed:** Identical configs and seeds match to `8.5e-7` over the first 1,000 steps, then diverge across whole curriculum stages.

## Future Directions (Phase 2 — 1,104 Planned Runs)

Gated work packages A–G are specified in [`docs/results/tier1-synthesis.md`](docs/results/tier1-synthesis.md):

- **A. Hardware calibration** (40 short, 8 full runs) before pooling across devices.
- **B. Opening-rate sweep** (480 short runs, 30 seeds/condition) separating item count, exposure per step, and weight decay on `k = 1` polarity flips.
- **C. Three-step generalisation gap** (72 full runs, 18 seeds/arm) testing whether scaling data after opening closes the `k = 3` gap.
- **D–E. Arm contrast at 107K and 400K** (144 full runs each, 18 seeds/arm) separating depth limits from width/capacity limits.
- **F. Longer chains (`k = 16`)** (72 full runs) requiring extended stage tokens and sequence limits.
- **G. Depth split on `evaluate`** (144 full runs) across both parameter budgets.
- **Beyond Phase 2:** Walsh probes on saved checkpoints to test whether residual streams track running parity vs raw negation counts; model arms 3–5 in [`configs/arms.yaml`](configs/arms.yaml) (including SAFER and MiniLang v2); and open-weight pretrained probes on `good` (`src/good_probe/`).

## Quick Start

```powershell
py -3.13 scripts/setup_venv.py        # CUDA venv + editable install + pytest (--cpu for CPU-only)
py scripts/tier0_gate.py --quick      # smoke-run Tier-0 shortcut gate (a few minutes)
py scripts/tier0_gate.py              # full Tier-0 gate (~20 min on 32 cores)
```

Example data generation and splits:

```bash
latent-logic generate compose --rungs R0 Z2 Z5 F20 S5 --ks 1 2 3 4 5 6 7 8 --orders sorted shuffled --per-cell 600 --out data/compose.jsonl
latent-logic generate validity --mode sampled --n-per-rule 500 --max-sub-depth 2 --out data/validity.jsonl
latent-logic stats data/compose.jsonl
```

(Pass `--style ascii` on `evaluate`, `validity`, `chain`, `sat`, `fixedpoint`, and `entail` for ASCII operators. Full CLI list is in [`src/latent_logic/data/cli.py`](src/latent_logic/data/cli.py).)

## Repository Layout

- `src/latent_logic/logic/` — Formula AST, truth tables, inference rules/fallacies, Kripke fixed points, Walsh transform, proof search, groups, 2-SAT, and composition chains.
- `src/latent_logic/data/` — Seeded generators, deduplication, splitters (`threshold_split`, `compound_split`, `pair_split`), shortcut baselines, and CLI.
- `src/latent_logic/models/` — HRR/TPR binding primitives (`binding.py`) and model arms 1–2 (arms 3–5 planned).
- `src/good_probe/` — Zero-training evaluation of pretrained open-weights models on `good` (with optional written working).
- `scripts/` — `setup_venv.py`, `tier0_gate.py`, `good_pilot.py`, `good_probe*.py`.
- `configs/arms.yaml` — Model arm configurations.
- `docs/` — `design.md`, `experiments/`, `plans/` (13 scrubbed Tier 0/1 working plans and decision ledgers), `results/` (including `tier1-synthesis.md` and `tier1-ruled-out.md`), `background/`, and `roadmap.md`.
- `tests/` — Unit and generator verification suites.

## References

Primary references `[1]–[22]` are listed in full in [`docs/results/tier1-synthesis.md`](docs/results/tier1-synthesis.md#references) (verified 2026-11-14 against primary publication pages).

## Licence

Dual-licensed: code is licensed under the [MIT License](LICENSE), and documentation and results are licensed under [CC BY 4.0](LICENSE-DOCS).
