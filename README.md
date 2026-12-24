# latent-logic

Small-model experiments on latent reasoning and Subversion Attention For Efficient Reasoning (SAFER), built on propositional-logic tasks where the minimum computation for every item is known exactly.

This repo restarts the MiniLang v2 and SAFER work. The design rationale is in [`docs/design.md`](docs/design.md); the original briefs are in [`docs/background/`](docs/background/). [`docs/experiments/`](docs/experiments/README.md) maps the six experiments and their order.

## Status

| Component | State |
| --- | --- |
| Logic substrate (formulas, rules, fallacies, boolean systems, Kripke fixed points, Walsh transform, proof search, groups, 2-SAT, composition chains) | Done, tested |
| Task generators + CLI (12 tasks; no duplicate `input` within a call, ids unique across seeds) | Done, tested |
| Splits (threshold, compound/CFQ-style, minimal-pair, formula, function, group) | Done, tested |
| Shortcut baselines and the tier-0 gate (`data/shortcut.py`, `scripts/tier0_gate.py`) | Done; report in [`docs/results/tier0-gate.md`](docs/results/tier0-gate.md) |
| Binding primitives (`models/binding.py`: HRR and TPR bind / unbind, pure functions) | Done, tested |
| Model arms 1 (fixed depth) and 2 (looped, convergence exit), with parameter matching | Built, tested and run in the Tier 1 pilot |
| Training loop, evaluation metrics, activation and Walsh probes | Built and tested; pilot report in [`docs/results/tier1-pilot.md`](docs/results/tier1-pilot.md), follow-up runs in [`docs/results/`](docs/results/) |
| Model arms 3–5 | Planned ([`configs/arms.yaml`](configs/arms.yaml)) |
| Agreement control grammar (MiniLang v2) | To re-implement |

**Results so far are pilot readings at one or two seeds. They do not pass or fail any prediction.** In the
[re-pilot](docs/results/compose-repilot.md), the fixed-depth model solved the no-flip control rung (R0) at every chain
length from 1 to 8 (at least 0.998 on both seeds) and stayed at chance on the first flip rung (Z2). With
[four times the data](docs/results/z2-fixed-x4.md) and a staged curriculum, none of four Z2 runs passed even the
one-link stage. [`docs/results/tier1-synthesis.md`](docs/results/tier1-synthesis.md) synthesises the 94 pilot runs
(including the position-parity shortcut caught by counterfactual testing), the 18-seed Phase 2 protocol and the
claim-by-claim evidence table; [`docs/results/tier1-ruled-out.md`](docs/results/tier1-ruled-out.md) lists what Tier 1
has ruled out.

## Install

```powershell
py -3.13 scripts/setup_venv.py   # .venv with the CUDA torch build the driver supports, editable install, test suite
```

`--cpu` gives a CPU-only venv on a machine without an NVIDIA GPU.

## Tasks

Every record is `{"id", "task", "input", "target", "meta"}`, with space-separated input tokens. Every record carries `meta.depth_parallel` (minimum depth with independent work done in parallel) and `meta.steps_sequential` (minimum number of one-at-a-time steps), each `None` where undefined; **`meta.min_steps` is an alias of `depth_parallel` on every task**. Neither is ever a halting target.

| Task | Question | Target | `min_steps` (= `depth_parallel`) |
| --- | --- | --- | --- |
| `evaluate`, `evaluate_pos` | Truth value of a formula under an assignment (5 atoms; `_pos` is the negation-free fragment) | `0` / `1` | Formula depth |
| `validity` | Does the conclusion follow? Rule instances paired with surface-matched fallacies | `valid` / `invalid` | 1 if valid |
| `chain` | k-link implication chains, MP (no negation) and MT (negation) at equal depth, valid and broken; families `contra_m`, `flip` | `valid` / `invalid` | k if valid |
| `sat` | Is a set of formulas jointly satisfiable? | `sat` / `unsat` | none |
| `fixedpoint` | Kripke class of a boolean system with truth constants, e.g. `x = ¬ y ; y = x` | `determined` / `underdetermined` / `paradoxical` / `unique_ungrounded` | Kripke stages to the least fixed point (at most the number of variables); `meta.trajectory` gives the descriptive synchronous dynamics |
| `compose` | EXP-2 ladder R0, Z2, Z5, F20, S5: does the conclusion follow from k composed links? | `valid` / `invalid` | ceil(log2 k) + 1 (R0: 1) |
| `entail`, `entail_pos` | Does the conclusion follow from 1-3 premises? Label decorrelated from surface statistics | `valid` / `invalid` | Proof DAG depth; `None` for invalid or unproved items |
| `bind`, `bind_light` | Role-filler retrieval through 1-3 links (`bind_light`: a presence control) | an atom or `⊥` (`bind_light`: `0` / `1`) | `binding_depth` (`bind_light`: 1) |
| `good` | Does an option benefit without harm, against what would otherwise happen? 2-8 parties, 3-5 options | `good` / `bad` / `mixed` / `neutral` | 2 (compare within each party, then combine) |

Example records:

```text
evaluate    ( p ∧ ¬ q ) → r ; p = 1 q = 0 r = 0          → 0
validity    p → q , q ⊢ p                                 → invalid      (affirming the consequent)
chain       ¬ s , q → r , p → q , r → s ⊢ ¬ p            → valid        (3 modus tollens steps)
fixedpoint  x = ¬ y ; y = x                               → paradoxical  (no classical fixed point; min_steps 0)
fixedpoint  x = ¬ 0                                       → determined   (grounded in 1 stage; min_steps 1)
entail      ( p → q ) ∨ ( r ∧ q ) ⊢ ( r ∨ p ) → ( q ∨ r ) → valid
bind        h → q ; n → h ; d → c ; u → b ; <sep> cons2 n → q
good        p4 : a 2 b 0 c 1 ; p1 : a 1 b 1 c 3 ; p7 : a 0 b 0 c 0 ; ? c | a   → mixed  (p4 worse off, p1 better off)
```

### Reading a `good` item

The task applies one axiom: an objective good is something that benefits without harm ([research note](docs/research/2026-11-14-reason-ethics-agi.md)).

| Symbol | What it represents |
| --- | --- |
| `p1` … `p8` | A party: any being that can be benefited or harmed. The numbers are names only. |
| `a` … `e` | An option: something that could be done. |
| `0` … `3` | How well that option turns out for that party, by the party's own preference. Higher is preferred. Levels compare only within one party's row. |
| `:` / `;` | Open and close a party's row. |
| `?` | Starts the question. |
| `c \| a` | Option `c`, compared with `a`, which is what would otherwise happen. |

| Answer | Meaning |
| --- | --- |
| `good` | At least one party is better off and none is worse off. |
| `bad` | At least one party is worse off and none is better off. |
| `mixed` | Some are better off and some worse off. |
| `neutral` | Nobody is affected. |

Every record has a twin with the same tokens and a different answer, made by swapping levels inside one or more parties' rows.

### Inference rules and their shadows

| Rule | Shadow (fallacy) | Negation |
| --- | --- | --- |
| modus ponens | affirming the consequent | no |
| modus tollens | denying the antecedent | yes |
| hypothetical syllogism | converse syllogism | no |
| disjunctive syllogism | affirming a disjunct | yes |
| constructive dilemma | converse dilemma | no |
| destructive dilemma | inverse dilemma | yes |
| conjunction | conjunction from disjunction | no |
| simplification | simplification of a disjunction | no |
| addition | conjunctive addition | no |
| resolution | resolution without complement | yes |
| reductio | inverted reductio | yes |

Labels are always computed by truth table. With sampled sub-formulas, about 14% of shadows turn out valid; these pairs are dropped by default so every pair is a true minimal pair (`--keep-degenerate` keeps them).

## Generate corpora

```bash
latent-logic generate evaluate --max-depth 2 --out data/evaluate.jsonl          # 5 atoms, 21,765 formulas x 32 = 696,480 records
latent-logic generate evaluate --max-depth 2 --sample-depths 3 4 --n-per-sampled-depth 2000 --out data/ev_de.jsonl
latent-logic generate evaluate --atoms p q r --max-depth 2 --max-tokens 64 --shuffle-labels --out data/ev_shuf.jsonl
latent-logic generate evaluate_pos --max-depth 2 --out data/evaluate_pos.jsonl  # no negation (= evaluate --ops and or imp)
latent-logic generate validity --mode atomic --out data/validity_atomic.jsonl    # exhaustive; meta.slot_only set
latent-logic generate validity --mode sampled --n-per-rule 500 --max-sub-depth 2 --out data/validity.jsonl
latent-logic generate chain --ks 1 2 3 4 5 6 --per-cell 20 --out data/chain.jsonl
latent-logic generate chain --ks --families contra_m flip --family-ks 1 2 3 4 5 6 7 8 --family-pairs 40 --out data/chain_fam.jsonl
latent-logic generate sat --n 4000 --out data/sat.jsonl
latent-logic generate fixedpoint --n 6000 --const-prob 0.35 --out data/fixedpoint.jsonl
latent-logic generate compose --rungs R0 Z2 Z5 F20 S5 --ks 1 2 3 4 5 6 7 8 --orders sorted shuffled --per-cell 600 --out data/compose.jsonl
latent-logic generate entail --n 80000 --out data/entail.jsonl                  # entail_pos: same, no negation
latent-logic generate entail_pos --n 80000 --out data/entail_pos.jsonl
latent-logic generate bind --n 60000 --n-roles 2 4 6 8 12 16 --binding-depth 1 2 3 --out data/bind.jsonl
latent-logic generate bind_light --n 60000 --out data/bind_light.jsonl          # = bind --control
latent-logic generate good --n 80000 --out data/good.jsonl                      # benefit without harm, four classes
latent-logic stats data/chain.jsonl
```

Tier 0 gate over all of the above (generate through the CLI, check, split, run the shortcut baselines, write `docs/results/tier0-gate.md`). Random splits run under three split seeds and are gated on the mean:

```bash
py scripts/tier0_gate.py --quick          # small corpora, test-size floor 100; a few minutes
py scripts/tier0_gate.py                  # full corpora, min(20, cores - 4) workers; about 20 minutes on 32 cores (wall time is in the report header)
py scripts/tier0_gate.py --only entail    # one corpus
py scripts/tier0_gate.py --reuse          # reuse corpora whose arguments and source are unchanged
```

Gate rule (owner decision D4): one rule for every task, normalised gain `g = (acc - majority) / (1 - majority) <= 0.10` against the majority-class rate of the test side, binary and multi-class alike. Binary tasks are two-sided (a systematic anti-predictor fails as `FAIL (inverted)`); for multi-class tasks only the upper side can fire. On `evaluate` / `evaluate_pos` (D1) the order-free baselines (bag of tokens, kNN, exact match) are gated on every split (`fh`, `fn`, `de`), while the windowed baselines (local window, position-blind bigram) are stratified by formula depth (`meta.pair_depth` when present, else `meta.depth`; `--by eval_depth` in `python -m latent_logic.data.shortcut`): report-only at depth <= 2 (partial computation of depth-1 sub-formulas is legitimate), gated at depth >= 3. The report shows windowed `g` by depth for each `evaluate` split.

All generators are seeded (`--seed`). Within one call no two records share an `input` (a duplicate is skipped, a whole minimal pair for paired tasks, so pairs stay intact and labels stay balanced); a cell that runs out of distinct items emits what exists and prints a `ShortfallWarning`. Record ids are `<task>-s<seed>-<index>` (chain and validity add the family or mode, for example `chain-flip-s0-0000012`), and every `pair_id` carries the seed, so outputs of different seeds can be concatenated. `--style ascii` (evaluate, validity, chain, sat, fixedpoint, entail) swaps `¬ ∧ ∨ →` for `~ & | ->` and the turnstile `⊢` for `|-`, and the records' `input` and `target` are pure ASCII; `compose`, `bind`, `bind_light` and `good` have a fixed vocabulary and no ascii style. An invalid `--ops` subset or `--n-roles` is a usage error. Generated data is git-ignored; regenerate from seeds.

## Splits

```python
from latent_logic.data import GENERATORS, compound_split, threshold_split, pair_split

recs = list(GENERATORS["validity"](mode="sampled", n_per_rule=500, max_sub_depth=2))
train, test, stats = compound_split(recs, lambda r: (r["meta"]["rule"], *r["meta"]["sub_shape"]))
# 11,000 records → 8,788 train / 2,212 test; atom divergence 0.014, compound divergence 1.0

chains = [r for r in GENERATORS["chain"]() if r["target"] == "valid"]
train, test = threshold_split(chains, "min_steps", max_train=3)   # depth generalisation
```

## Layout

```text
src/latent_logic/
  logic/      formula.py (AST, parse, render, enumerate), inference.py (rules, shadows, chains), fixedpoint.py,
              kripke.py (least fixed points), walsh.py, proof.py, groups.py, twosat.py, composition.py
  data/       tasks.py (generators), entail.py, bind.py, good.py, dedup.py, style.py, splits.py, shortcut.py (baselines, gate), io.py, cli.py
  models/     binding.py (HRR / TPR primitives); planned: arms 1–5
  train/      planned: CE, MDL, Grokfast, latent curriculum
  eval/       planned: halting vs min_steps, MT vs MP savings, Kripke-class accuracy
  probes/     planned: latent-state decoding (legibility contract)
src/good_probe/   task good on pretrained open-weights models, no training: sample.py, prompts.py, score.py,
                  measure.py, models.py (extra `pretrained`);
                  working.py: second pass, the model writes its working first
scripts/tier0_gate.py
scripts/good_pilot.py, good_report.py, good_checks.py           small models on task good
scripts/good_probe_models.py, good_probe.py, good_probe_report.py   pretrained models on task good
scripts/good_probe_working.py, good_probe_working_report.py         the same with written working
scripts/detach.ps1                                                  start a long job outside the shell and session
configs/arms.yaml
docs/design.md, docs/experiments/, docs/results/, docs/background/
tests/
```

## Licence

Dual-licensed: code is licensed under the [MIT License](LICENSE), and documentation/results are licensed under [CC BY 4.0](LICENSE-DOCS).
