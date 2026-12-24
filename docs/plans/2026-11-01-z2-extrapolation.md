# Z2 extrapolation plan (roadmap item 1)

**Goal.** Find out whether either arm extends past the chain lengths it trained on. Train Z2 on k ≤ 4 with the curriculum and test on k = 5…8 (EXP-2's EX split). Measure the looped arm's exit iteration by k on the finished ID runs and on these runs. Decision (2026-11-01): "Put all three in the roadmap and start with the extrapolation split with exit iteration measured per k" ([roadmap](../roadmap.md)).

**Why.** [z2-curriculum.md](../results/z2-curriculum.md) and the Tier 1 ledger, section "Z2 curriculum":
- Under the curriculum, arm 1 is flat on ID to k = 8 on both seeds (test ≥ 0.998). ID trains and tests on the same k, so it cannot tell a depth-limited arm from one that found a shallow route. EXP-2 line 136 names this case: "Arm 1 flat ID, EX collapses (H4): Liu-style shortcuts. Report k* from EX only."
- Arm 2 seed 1's exit iteration does rise with depth, but slowly. In its `done.json`, the slope is 0.25 iterations per `depth_parallel` level [0.24, 0.26] (ρ 0.61) and 0.10 per link (`steps_sequential` = k) [0.10, 0.11]. EXP-2 H3 asks 0.5–1.0 per link for Z2, and CLAUDE.md 0.7–1.3 per `depth_parallel` level. The ledger has pooled figures only, not a per-k table.

**Specs.**
- [EXP-2](../experiments/EXP-2-group-complexity-depth.md):
  - line 19: k* and slope;
  - line 21: EX trains on k ≤ 4 and tests on k = 5…8;
  - H3: iteration slopes;
  - H4: EX at k = 8, arm 1 Z2 ≤ 60%, arm 2 Z2 ≥ 85%;
  - lines 136 and 139: what an EX collapse and an H3 failure mean.
- Z2 curriculum plan [2026-10-31-z2-curriculum.md](2026-10-31-z2-curriculum.md): the training recipe, unchanged here except the split and `stop`.

**Verify.**
- `.venv\Scripts\python -m pytest` (whole suite).
- `.venv\Scripts\python scripts/compose_ex.py --dry-run` (cells and run ids).

## Decisions fixed up front

1. **Recipe.** As the Z2 curriculum: corpus `compose_x5`, 107K, lr 1e-3, `max_steps` 200,000, `patience` 20,000 from the last new best or stage passed, threshold 0.95. Only two things change: the split is `ex`, and the curriculum runs k = 1…4 (`stop` 4), since training holds only k ≤ 4. Validation is cut from the training side, so `best.pt` and the stage rule see k ≤ 4 only and never the test lengths. EXP-2 trains EX on k ≤ 4 jointly, so every reading is a reading under a curriculum, as for ID.
2. **Random position offsets (T1-D12, decided: "Random offsets + R0").** Training items are at most 87 tokens at k ≤ 4. Test items average 90–132, up to 143, so the `<sep>` readout would sit on untrained position embeddings. With `pos_offset: random`, each training row starts at a position drawn uniformly from those that keep it inside the table. The table holds the longest item in the rung, so parameter counts do not change. Validation and test run at offset 0. This is a `train/` and `models/` change, so the code fingerprint becomes e62f0cc3e776770c and every run id changes; the frozen manifests keep earlier stages readable. Exit by k is measured by a script that loads `best.pt`, not by a new `done.json` field.
3. **Cells.**
   - First a 2,000-step smoke on Z2, both arms, seed 0, which tests the offsets on the real corpus.
   - Then R0 (the control, run first) and Z2, `ex` on `compose_x5`, arms fixed and looped, 107K, seeds 0 and 1: 8 runs, one at a time. R0 is a monoid both arms solve flat on ID. If R0 does not extrapolate, the failure is about length or position, and Z2's EX says nothing about depth.
   - Gate pre-check for Z2 (2026-11-01, `gate_check` on both split seeds): passed, 48,000 train and 48,000 test records. R0 is checked by each run's own gate re-check.
4. **Depth on the test side.**
   - Training covers `depth_parallel` 1–3 and `steps_sequential` 1–4.
   - The test lengths k = 5…8 are all `depth_parallel` 4, and `steps_sequential` 5–8.
   - So EX goes one parallel level and one to four sequential steps past training. The report says this next to every slope.
5. **Exit by k (`scripts/exit_by_k.py`).** For each looped run, on its test items, under the run's tuned τ:
   - per k: n, mean exit iteration, the exit histogram, accuracy at the exit, and accuracy at each fixed T = 1…T_max (16);
   - over correctly solved items: `iteration_fit` against `depth_parallel` and against `steps_sequential`, as `score()` does.

   Fixed-T accuracy shows whether a longer chain needs, or could use, more iterations than the exit gives it. It runs on the two ID curriculum looped runs now (task 1) and on the EX looped runs after task 4.
6. **Pre-registered reading (set before any EX run):**
   - **(0) Control.** R0's EX accuracy at k = 5…8. If R0 is not ≥ 0.95 at every k = 5…8 on both arms, the offsets did not remove the length problem. Z2 is then reported but not read for depth, and the next lever is an open decision.
   - **(i) Primary.** Every run passes stage 4 (validation on k ≤ 4 ≥ 0.95). A run that does not gets no extrapolation reading.
   - **(ii) For runs that pass (i):**
     - test accuracy at k = 5…8 per run, read against H4 at k = 8 (arm 1 ≤ 0.60, arm 2 ≥ 0.85);
     - for arm 1, line 136: if it is flat on ID but EX falls, that is a shortcut, and arm 1's Z2 k* is reported from EX only;
     - for arm 2, accuracy at the exit and at T_max, and whether accuracy at k = 5…8 rises with T past the iterations its exits use;
     - readings at 2 seeds, under a curriculum, not passes or kills.
   - **(iii) Always.**
     - Exit by k (decision 5) for the looped runs, ID and EX side by side, against H3 (0.5–1.0 per link) and CLAUDE.md's 0.7–1.3 per `depth_parallel` level.
     - Stage timeline, regime and minimal-pair split rates by k.
   - **(iv) If (i) fails on every run,** that contradicts the ID runs, which passed k ≤ 4 on 3 of 4 runs. Debug it before reading anything.

## Compute

The ID curriculum runs took 4.5 h for 4 runs (47, 37, 29 and 157 min). EX training items are k ≤ 4, which are shorter than the ID mix, so a step is no slower. The ceiling is 4 runs to 200K steps at the ID full-mix rates: 9.5 h. Early stopping ends a run 20K steps after its last best.

## Tasks

### 1. Exit by k

- [x] Files: new `scripts/exit_by_k.py`; tests in `tests/test_pilot.py`.
- [x] Change:
  - `exit_by_k(probs, labels, records, tau, key="k") -> dict` (probs `[T, N, 2]`, as `probs_by_iter` returns) gives decision 5's per-k rows and the two fits;
  - `render(...)` writes a Markdown table;
  - the CLI takes one or more `--manifest`, scores the looped runs on their test items, and writes `docs/results/z2-exit-by-k.md`.
- [x] Test first: `::test_exit_by_k_rows` (synthetic probs whose exit depends on k: per-k mean exit, histogram, accuracy at exit, fixed-T accuracy) and `::test_exit_by_k_fit` (the slope against `depth_parallel` matches `iteration_fit` on the same items).
- [x] Run on the curriculum manifest; the ledger records the ID table.

### 2. Runner

- [x] Files: new `scripts/compose_ex.py` (reusing `compose_repilot.run_queue` and `tier1_pilot.py`'s `Cell` and `expand`); `configs/ex/*.yaml`.
- [x] Change: stages `smoke` (2 runs) and `ex` (8 runs, R0 first), jobs 1, logs under `runs/_ex/`, manifest `docs/results/z2-ex-runs.json`, exit 4 after a code change. Plus `RunConfig.pos_offset`, `SeqModel.embed(ids, pos_offset)` in both arms, and `loop.random_offsets` (decision 2).
- [x] Test first: `::test_ex_cells` (8 unique run ids, R0 first; split `ex`, corpus `compose_x5`, curriculum `stop` 4, `pos_offset` random, recipe as decision 1; no run id shared with the smoke or curriculum cells), `::test_ex_resumes`, `::test_ex_queue_refuses_after_code_change`; `test_models.py::test_pos_offset_shifts_position_embeddings`, `test_train_data.py::test_runconfig_pos_offset_validated`, `test_train_loop.py::test_random_pos_offset_in_training_only`.

### 3. Report

- [x] Files: new `scripts/ex_report.py` (reusing `curriculum_report.py`, `repilot_report.py`, `tier1_report.py`, `tier1_digs.pair_splits` with a `split` argument, and task 1); writes `docs/results/z2-extrapolation.md`.
- [x] Change: decision 6 (0)–(iv) in order, the ID curriculum rows beside the EX rows, and exit by k for both.
- [x] Test first: `::test_ex_control_reading` (one R0 run below 0.95 at a k, or a missing arm, fails the control), `::test_ex_primary_reading` (a run that stops before stage 4 is named, and its EX reading is withheld) and `::test_ex_report_renders` (fixture runs, no model loads; a failed control withholds the Z2 reading).

### 4. Run

- [x] Run in the background: `.venv\Scripts\python scripts/compose_ex.py` (started 2026-11-01 11:03).
- [x] Done: 2 smoke and 8 EX runs with `done.json` (finished 13:19, 2 h 16 min); manifest `docs/results/z2-ex-runs.json` committed.

### 5. Reading

- [x] Run: `.venv\Scripts\python scripts/ex_report.py`.
- [x] Done: the report states decision 6's readings in order; the ledger records the outcome, and the roadmap is updated.

**Outcome (2026-11-01).** The control fails: R0 scores 0.40–0.46 at k = 5…8 on all 4 runs, because every test item holds a stage token (`5`–`8`) that training never shows. No Z2 run passes stage 1 under random offsets. EX as built says nothing about depth yet; the next lever is an open decision. Details: Tier 1 ledger, section "Z2 extrapolation".

## Risks

- **Unseen stage tokens (found after the runs).** Stage numbers are tokens, so test items at k = 5…8 hold tokens `5`–`8` that k ≤ 4 training never shows. Not listed here before the runs; it is what failed the control.

- **Positions.** Decision 2 trains every position, but the last positions of the table are reached less often (only by short items with large offsets). R0, decision 6 (0), is the check.
- **Offsets slow Z2's first stage.** At the 2K-step smoke, Z2 stayed at chance with offsets and reached 0.909 without (ledger, task 4). If Z2 never passes stage 1 under offsets, the ID runs' Z2 solution leaned on absolute layout. That is a reading, recorded and recorded as an open decision.
- **Stage 4 is passed, then the loss drifts.** After stage 4 the run trains on the full k ≤ 4 mix until patience ends it, the same as ID after stage 8.
