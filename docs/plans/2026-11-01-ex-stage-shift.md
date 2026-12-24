# EX with stage shift and length padding (T1-D13)

**Goal.** Make the `compose` EX split test chain length alone. The first EX batch ([2026-11-01-z2-extrapolation.md](2026-11-01-z2-extrapolation.md), report [z2-extrapolation.md](../results/z2-extrapolation.md)) could not be read for depth, for two reasons:
- **Unseen tokens.** A stage is its own token (`x 5`). Training on k ≤ 4 never shows `5`–`8`, and every test item holds one. The R0 control scored 0.40–0.46 at k = 5…8 after 1.000 on validation.
- **Positions.** Without offsets, test items (up to 143 tokens) are read out at positions training never reached. With random offsets (T1-D12), no Z2 run passed stage 1.

Decision (2026-11-01), T1-D13: "Stage shift + padding". This is a data-only change: training chains start at a random stage base, so every stage token is trained; distractors pad training items so their lengths cover the test range; position offsets are off. The R0 control runs first.

**Specs.** EXP-2 lines 19, 21, 39, 136, 139 and H3/H4, as in the first EX plan. The training recipe is that plan's decision 1, unchanged.

**Verify.**
- `.venv\Scripts\python -m pytest` (whole suite).
- `py scripts/tier0_gate.py` on the new corpus (both split seeds).
- `.venv\Scripts\python scripts/compose_ex.py --variant shift --dry-run`.

## Decisions fixed up front

1. **Stage base.** A chain of k links uses stages b…b+k, with b uniform on 0…8−k, drawn once per pair, so both members share it. Distractor stages move with the chain (b + `randrange(k)`). The premise is `x b`, and the conclusion is at stage b+k. Records carry `meta.stage_base`. At k ≤ 4, training then shows every stage token 0–8. At test, k = 8 has b = 0, and k = 5 has b in 0…3.
2. **Length padding.** Each rung has a length target T, the longest item the current rule allows (k = 8, 3 distractors, worst case: 143 tokens on Z2; R0's own figure). Per pair, a target length is drawn uniformly between the 1-distractor length and T, and distractors are added while the item stays within it. Lengths at every k then spread up to T, and n_distractors falls as k rises. The label does not depend on distractors (both members share them), and the gate checks that.
3. **Opt-in, old corpora unchanged.** The generator gets `stage_base="zero"|"random"` and `distractors="uniform"|"fill"`, defaults as today. With the defaults no extra rng draw is made, so `compose_x5` regenerates byte-identical. `models/`, `train/` and `eval/` are not edited. *Corrected during task 1:* the corpus fingerprint hashes the `logic/` and `data/` sources, so new run ids change anyway; frozen stages stay readable through their manifests.
4. **New corpus.** `compose_shift` in the gate: R0 and Z2, 3,000 pairs per (rung, order, k) cell (as `compose_x5`), `--stage-base random --distractors fill`, `COMPOSE_SPLITS`.
5. **Coverage check before any run.** For the `ex` split of each rung, both must hold, or the runner refuses to start:
   - every token in a test input occurs in some training input;
   - the longest training input is at least as long as the longest test input.

   The check lives in the runner (`scripts/`), not in `train/`, so the code fingerprint does not move.
6. **Cells.**
   - Smoke: 2,000 steps, Z2, both arms, seed 0, `pos_offset` off. The first batch's no-offset diagnostic reached 0.909 at 2K steps; heavier distractors may slow that.
   - EX: R0 (first) and Z2, arms fixed and looped, seeds 0 and 1, 107K, curriculum k = 1…4 (`stop` 4), `pos_offset` off. That is 8 runs, one at a time, on `compose_shift`.
7. **Pre-registered reading.** As the first EX plan's decision 6, (0) to (iv), with one addition:
   - **(s)** If no Z2 smoke run reaches stage-1 validation ≥ 0.70 by 2K steps, record it before the long runs, and note that the distractor load may cost Z2 stage 1.
   - Exit by k (iii) runs on these looped runs, next to the ID tables.
   - If the control (0) still fails with tokens and lengths covered, the failure is length generalisation itself, and that is recorded as an open decision.
8. **What the control can show (added 2026-11-01, while the first R0 run was training).** R0 can pass on the digit comparison inside one link (spec issue 5; on this corpus the exempt bigram baseline scores 0.90–0.99 at k = 5…8). So an R0 pass shows that tokens, length and position no longer block the model. It does not show that a model can follow a long chain.
9. **ID baseline on `compose_shift` (added 2026-11-01, decided: "Yes, add them"; before any Z2 EX result).** EXP-2 line 136 compares ID with EX, and the first ID runs are on `compose_x5`, which has fewer distractors and no stage shift. A fall from those rows could come from the harder corpus. So if at least one Z2 EX run passes stage 4:
   - run Z2 `id` on `compose_shift`, arms fixed and looped, seeds 0 and 1, 107K, the same recipe with the curriculum over k = 1…8 (`stop` 8), offsets off: 4 runs;
   - read line 136 against these rows, with the `compose_x5` ID rows as context;
   - read nothing as a line 136 collapse until they exist.

   If no Z2 EX run passes stage 4, these runs are not needed.
10. **Layout test on the finished ID checkpoints (added 2026-11-01, decided: "Yes, add them"; no training).** The ledger inferred that the ID Z2 solution leaned on absolute layout, because offsets blocked training. This tests it directly. Load the 4 ID curriculum runs from `docs/results/z2-curriculum-runs.json`, take their `id` test items at k = 1…4, and score them with every position shifted by d = 0, 1, 2, 4, 8, 16 and 32, using `pos_offset` in the forward pass. Only items that still fit in the table are scored, with n reported. Pre-registered, on the runs that passed the matching stage:
    - **Layout-dependent:** accuracy within 0.02 of d = 0 at no d ≥ 4, and at or below 0.60 at d = 32.
    - **Not layout-dependent:** accuracy within 0.02 of d = 0 at every d.
    - **Partial:** anything else, reported as measured.

    A collapse shows dependence on absolute position. It does not say which feature the model reads there.

    *Corrected while building task 6, before the full run:* this decision said shifted readouts stay on trained positions. That holds for the three runs that reached stage 8, not for looped s0 (`a8afb55a338c`), which stopped in stage 2 and trained on inputs up to 61 tokens. A cell that reaches past a run's longest trained input is shown, marked †, and not read, because those position rows never trained. A 200-item look on the CPU, to check the script, is not the reading; the reading is the full run on the queue's finish.

## Compute

The first batch took 2 h 16 min, with Z2 stopping early at chance. If Z2 trains to stage 4 and then for 20K patience steps, the runs are longer: about 4 runs at the curriculum's rates (29–157 min each) plus R0 (10–26 min each), so 3–6 h.

## Tasks

### 1. Generator

- [x] Files: `logic/composition.py` (`composition_chain(..., base=0, fill_to=None)`, `fill_target(rung)`), `data/tasks.py` (`compose_records(..., stage_base, distractors)`), `data/cli.py` (`--stage-base`, `--distractors`); tests in `tests/test_tasks.py` and `tests/test_composition.py` (or where the compose tests live).
- [x] Test first:
  - defaults reproduce today's records exactly (quick corpus, both rungs);
  - `stage_base` random: stages lie in b…b+k with b+k ≤ 8, members of a pair share b, and distractors and conclusion sit in range;
  - fill: every item ≤ T, lengths at k = 1 reach within a distractor of T, and members share their distractors;
  - labels still agree with 2-SAT (the existing assertion runs on every item);
  - schema and leak tests as for any compose change.

### 2. Corpus and gate

- [x] `compose_shift` in `scripts/tier0_gate.py`; `latent-logic generate compose ...` flags documented.
- [x] Gate on `compose_shift` (both split seeds, pair-safe splits) passes; shortcut baselines recorded in the ledger. CLAUDE.md: a changed generator is not done until this has run.
- [x] Coverage check (decision 5) passes for R0 and Z2 `ex`; figures in the ledger.

### 3. Runner and report

- [x] `scripts/compose_ex.py --variant shift`: corpus `compose_shift`, `pos_offset` off, logs `runs/_ex_shift/`, configs `configs/ex_shift/`, manifest `docs/results/z2-ex-shift-runs.json`; the coverage check runs before the first stage. The default variant is unchanged.
- [x] `scripts/ex_report.py`: corpus, offsets and title come from the manifest's configs, not fixed text; `--output docs/results/z2-ex-shift.md`.
- [x] Test first: `::test_ex_shift_cells` (8 unique run ids, R0 first, corpus `compose_shift`, no `pos_offset`, no id shared with the first batch), `::test_ex_coverage_refuses` (a fixture with an unseen test token, or a longer test input, stops the runner), and the report renders for both variants.

### 4. Run

- [x] Background: `.venv\Scripts\python scripts/compose_ex.py --variant shift`.
- [x] Done: 2 smoke and 8 EX runs with `done.json`; manifest frozen and committed; (s) recorded after the smoke, then corrected: it did not fire.

### 5. Reading

- [x] Run: `.venv\Scripts\python scripts/ex_report.py --manifest docs/results/z2-ex-shift-runs.json --output docs/results/z2-ex-shift.md`.
- [x] Done: decision 7's readings in order in the report and ledger; roadmap updated. The control holds; no Z2 run passes stage 1.

### 6. Layout test (no training)

- [x] Files: new `scripts/layout_check.py`, writing `docs/results/z2-layout-check.md`; a test in `tests/test_pilot.py` with synthetic per-offset accuracies for the three readings of decision 10. It does not touch `models/`, `train/` or `eval/`, so no run id changes.
- [x] Run it once the EX queue has finished, before the outcome is recorded as an open decision, since it bears on what a Z2 failure at stage 1 means.
- [x] Done: decision 10's reading in the ledger: partial (10 of 12 readable cells layout-dependent, 2 partial).

### 7. ID baseline (only if a Z2 EX run passes stage 4)

Not run: no Z2 EX run passed stage 1.

- [ ] Files: `scripts/compose_ex.py` gains a stage or variant for decision 9's cells, with manifest `docs/results/z2-id-shift-runs.json`.
- [ ] Test first: 4 unique run ids, split `id`, corpus `compose_shift`, `stop` 8, no `pos_offset`, none shared with the EX or curriculum runs.
- [ ] Run, then re-run the report with `--id-manifest docs/results/z2-id-shift-runs.json`.
- [ ] Done: line 136 read against these rows in the report and ledger. The ceiling is the curriculum's 4.5 h for 4 runs, and heavier items may take longer.

## Risks

- **Distractor load on Z2 stage 1.** k = 1 items carry up to about 10 distractors instead of 1–3. Reading (s) catches it early.
- **Shift as a cue.** A high stage base marks a short chain. The label is independent of b within a pair, and the gate checks it.
- **R0's digit-comparison rule** (spec issue 5, exempt in the gate) still works under a shift. R0 is a control for length, not for depth, so this is accepted.
