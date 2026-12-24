# Z2 without the cue, with no early stop (T1-D16)

**Goal.** Find out whether the T1-D15 stops hid progress. On `compose_fixed`, k_reached was 0, 0 on arm 1 and 1, 2 on arm 2 ([z2-fixed.md](../results/z2-fixed.md)). Those stops do not show a limit: patience counts new bests of validation over all k, which is mostly noise while a stage is open, and arm 2 s0 outlasted a plateau of the kind arm 1 stopped on. Arm 1 falling by k, the question T1-D15 set out to answer, stays open until a run reaches stage 8.

Decision (2026-11-02), T1-D16: "No early stop".

**Specs.** The T1-D15 plan's cells and readings ([2026-11-01-fixed-width-literals.md](2026-11-01-fixed-width-literals.md)), with one change, below.

**Verify.**
- `.venv\Scripts\python -m pytest` (whole suite).
- `.venv\Scripts\python scripts/compose_curriculum.py --variant fixed_full --dry-run`.

## Decisions fixed up front

1. **One change: `patience` 0.** Every run goes to 200,000 steps. Corpus, arms, seeds, budget, lr and its schedule, and the 0.95 threshold stay as they were. Nothing under `logic/`, `data/`, `models/`, `train/` or `eval/` changes, so the code fingerprint stays e62f0cc3e776770c and the T1-D15 runs stay directly comparable.
2. **Cells.** Z2 `id` on `compose_fixed`, arms fixed and looped, seeds 0 and 1, 107K, one at a time. 4 runs, manifest `docs/results/z2-fixed-full-runs.json`. No smoke stage: the T1-D15 smoke runs already cover this recipe.
3. **Pre-registered reading, in order.**
   - **(i) Does Z2 learn without the cue?** The T1-D15 rule on k_reached. **Learns:** at least 3 of 4 runs reach stage 8. **Does not learn past k = 1:** every run stops at k_reached ≤ 1. **Mixed:** anything else.
   - **(ii) Did the stops hide progress?** Each run against its patience 20,000 run with the same arm and seed (0, 0, 1, 2). **Hid progress:** k_reached is higher on all 4. **Hid nothing:** higher on none. **On some runs:** anything else.
   - **(iii) Does arm 1 leave stage 1?** **Leaves:** both seeds pass stage 1. **Stays:** neither does. **Split:** one does.
   - **(iv) For runs that reach stage 8, the arms.** As T1-D15 decision 6 (ii). **Arm 1:** flat means ≥ 0.95 at every k = 1…8, anything else is a fall. **Arm 2:** exit by k and fixed-T accuracy, the slope read against 0.7–1.3 per `depth_parallel` level and 0.5–1.0 per link; still about 2 iterations means T = 2 ≥ 0.98 at every k.
   - **(v) Parity pattern.** As T1-D15 decision 6 (iii), at d = 1…8 and 16: **gone** if every readable cell at d = 1, 3, 5 is ≥ 0.45, **persists** if every one is below, **partial** otherwise. T1-D13 decision 10's offsets run too and read separately. Any recovery at multiples of 8 is reported as measured.
   - **(vi) Limits.** Readings at 2 seeds, under a curriculum, at one budget: not passes or kills. The rate follows one cosine down to 1e-4 at 200,000 steps, so a run still in a stage at the end shows the limit of this schedule, not of the arm. Arm order is reported from these runs and is not called a capacity difference unless every seed of one arm passes a stage that no seed of the other does; even then it is a reading at 2 seeds.
4. **A check, not a gate.** Config aside, each run should repeat its patience 20,000 run up to where that one stopped. The report gives the largest difference in stage validation over the shared steps. A difference is reported and does not stop the reading, since GPU training is not guaranteed bit-exact.
5. **`best.pt` keeps its rule.** The saved checkpoint is still the best on validation over all k, as in every earlier run, so test accuracy by k stays comparable.
6. **What each outcome leads to,** recorded as readings.
   - **Arm 1 reaches stage 8 and falls:** the cue was hiding depth; the ID split starts to separate the arms, and EX on this rendering is the next question.
   - **Arm 1 reaches stage 8 and stays flat:** the cue was not needed for flatness. Longer chains or the Walsh probes come next.
   - **Arm 1 stays in stage 1 while arm 2 moves on:** a reading of an arm difference at this recipe; more seeds on both arms before anything is built on it.
   - **No run gets further than before:** the stops were not the limit. The next lever is the budget or the data.

## Compute

T1-D15 ran at 25–47 steps/s on arm 1 and 24–29 on arm 2, so about 1.2–2.2 h and 1.9–2.4 h per run, and about 6–9 h in all. Later stages hold longer items and run slower, so this could overrun.

## Tasks

### 1. Runner and report

- [x] `scripts/compose_curriculum.py --variant fixed_full` (logs `runs/_fixed_full/`, configs `configs/fixed_full/`, the manifest above). Test: 4 unique run ids with `patience` 0 on `compose_fixed`, none shared with the T1-D15 runs, no smoke stage.
- [x] `scripts/curriculum_report.py`: decision 3's readings and decision 4's check when the manifest's patience is 0, so that `--manifest docs/results/z2-fixed-full-runs.json --repilot-manifest docs/results/z2-fixed-runs.json --output docs/results/z2-fixed-full.md` compares with the T1-D15 runs. Tests for readings (ii) and (iii) and for the check.

### 2. Run and read

- [x] Background: `.venv\Scripts\python scripts/compose_curriculum.py --variant fixed_full`.
- [x] Report, `exit_by_k.py`, `ex_stage1.py --manifest` and `layout_check.py` at both sets of offsets, all with prefix `z2-fixed-full`.
- [x] Done: decision 3's readings in the report and ledger; roadmap and memory updated; the next step recorded as an open decision. Readings: (i) mixed (k_reached 2, 1, 2, 1); (ii) hid progress on some runs by the rule, though the runs do not repeat and a replay of the rule on each run shows the stops cost nothing; (iii) leaves; (iv) does not apply; (v) gone over 18 cells.

## Risks

- **Length is still confounded with the cue.** The marker lengthens every input, and this plan does not separate the two.
- **A long plateau can end at a low rate or not at all.** Decision 3 (vi) keeps that from being read as a ceiling.
- **The laptop must stay awake for up to about 9 h.** The queue is resumable, but a run that is interrupted starts again from step 0.
