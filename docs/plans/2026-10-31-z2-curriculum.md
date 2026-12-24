# Z2 curriculum plan (T1-D11)

**Goal.** Get Z2 to fit, so that P7, EXP-2 H1 and H2 can be read at all. Decision T1-D11 (2026-10-31, answer "Curriculum over k"): Z2 trains from k = 1 and adds the next k once validation on the current mix reaches 0.95, so each arm's furthest k is what P7, H1 and H2 read.

**Why.** [compose-repilot.md](../results/compose-repilot.md):
- (i) holds. Arm 1 is flat on R0 (≥ 0.998 at every k, both seeds), so the training regime can carry a k = 8 chain when the task is a monoid.
- (ii) No Z2 run fits. Train loss is 0.6932 from 5K steps to the end on all four runs and validation never leaves 0.50, so early stopping ended them at 21K–39K of 200K steps. Even k = 1 is at chance, where the pilot (13.8K items, memorising) reached 0.79–0.84.
- The corpus is clean: 96,000 distinct inputs, no conflicting labels, balanced classes, gate passes.

So the mixed k = 1–8 loss gives no gradient signal the models can follow. A curriculum supplies the short chains first.

**Specs.**
- [EXP-2](../experiments/EXP-2-group-complexity-depth.md): line 19 ("flat" and k*), line 21 (L = 4, ID trains k = 1…8 jointly), H1, H2 and P7.
- fable-review line 176: recipe; its "latent curriculum" is a different thing (an auxiliary proof-step loss), not used here.
- Tier 1 ledger: T1-D8, T1-D11; section "Compose re-pilot".

**Verify.**
- `.venv\Scripts\python -m pytest` (whole suite).
- `.venv\Scripts\python scripts/compose_curriculum.py --dry-run` (cells and run ids).
- `.venv\Scripts\python scripts/repilot_report.py` and `scripts/tier1_report.py` regenerate their reports identically except the date line after the `train/` change.

## Decisions fixed up front

1. **Deviation from the spec, stated.** EXP-2 line 21 trains ID on k = 1…8 jointly. The curriculum changes the training distribution, so its Z2 readings are readings under a curriculum. The report says so beside every reading. Nothing else in the recipe changes from the re-pilot: corpus `compose_x5`, 107K, lr 1e-3, batch 256, warmup 1K, `max_steps` 200,000, one cosine over the whole run (not restarted per stage), `patience` 20,000.
2. **Stages.** Stage s trains on every training item with k ≤ s (cumulative, so earlier k are not forgotten; items per k are equal, so the mix is uniform over k ≤ s). Stage 1 is k = 1. After stage 8 the mix is the whole training side, the same as the re-pilot.
3. **Advancing.** At each periodic eval (every 1K steps), the stage advances by one when validation accuracy on the items with k ≤ s is ≥ 0.95 (point estimate; about 950 validation items per k). For arm 2 this is accuracy at T_max, the same quantity early stopping already uses. At most one advance per eval.
4. **Checkpoint and stopping.**
   - `best.pt` stays the best validation accuracy over all k. Under the curriculum it rises with each k learned, so the best checkpoint is the one that reached furthest.
   - Patience counts from the last eval that set a new best **or** advanced the stage. Otherwise a stage could be cut off by the steps the previous stage spent improving.
   - The test side is scored on `best.pt` at every k as before.
5. **Config.** `RunConfig.curriculum: dict | None`, `{"key": "k", "start": 1, "stop": 8, "threshold": 0.95}`. None (the default) is dropped from `canonical()` and leaves training exactly as now. `key` names a `meta` field read into a new `Encoded.level` tensor (−1 where missing), so the mechanism is not compose-specific.
6. **Cells.** Z2 `id` on `compose_x5`, arms fixed and looped, 107K, seeds 0 and 1: 4 runs, one at a time (re-pilot task 4: pair gain 0.78). R0 is not rerun: (i) already holds without a curriculum.
7. **Pre-registered reading (set before any run):**
   - **(i) Primary.** Every run passes stage 1 (k = 1 validation ≥ 0.95). If a run does not, the single Z2 step is not learned at this scale and data, and nothing about depth is read from that run.
   - **(ii) For runs that pass (i).**
     - `k_reached` is the largest k whose stage was passed (8 if the whole curriculum was passed and the final mix stays ≥ 0.95).
     - Test accuracy by k and k* (EXP-2 line 19) are read against:
       - P7: arm 1 stops near k ≈ L + 2 = 6, arm 2 reaches 8;
       - H1: arm 1 Z2 k* ∈ [4, 7];
       - H2: arm 2 flat.
     - Readings at 2 seeds, under a curriculum (decision 1), not passes or kills.
   - **(iii) Always.**
     - Each run's stage timeline: the step at which it entered and passed each stage, and where it stopped and why.
     - Regime (fits / memorises / does not fit, re-pilot thresholds) and minimal-pair split rates by k.
     - The re-pilot's Z2 rows beside these.
   - **(iv) If (i) fails on every run,** the next lever is an open decision (k = 1 data size, lr, or the architecture), recorded in the ledger.
8. **Run ids.** The `train/` change gives every run a new id. The re-pilot is frozen in `docs/results/compose-repilot-runs.json`. `compose_repilot.py` gets the same refusal `tier1_pilot.py` has: exit 4 when the code fingerprint differs from its manifest's (task 1), so the re-pilot cannot be retrained by accident.

## Compute

| Quantity | Figure | Source |
| --- | --- | --- |
| Z2 107K steps/s alone on `compose_x5`, arm 1 / arm 2 | 35.6 / 17.4 | Tier 1 ledger, re-pilot task 4 |
| One run at 200K steps, arm 1 / arm 2 | 5,618 s / 11,494 s | 200,000 ÷ the line above |
| 4 runs, serial, every run to 200K | 34,224 s ≈ 9.5 h | 2 seeds × (5,618 + 11,494) |

9.5 h is a ceiling. Batches pad to their longest item, and early stages hold only short chains (k = 1 is about 27 tokens against 145 at k = 8), so they run faster. Early stopping ends any run that stalls on a stage for 20K steps. Task 3 measures stage-1 throughput.

## Tasks

### 1. Guard the re-pilot

- [x] Files: `scripts/compose_repilot.py`, `tests/test_pilot.py`.
- [x] Change: after taking the lock, `compose_repilot.py` exits 4 with a message when `--manifest` exists and its `code_fingerprint` differs from `code_fingerprint()` (reuse `tier1_pilot.py`'s check). Factor the queue loop of `main` into a function the curriculum runner reuses (task 4).
- [x] Test first: `::test_repilot_refuses_after_code_change` (a manifest with another fingerprint → exit 4, nothing queued).
- [x] Done: suite green.

### 2. Curriculum in the training loop

- [x] Files: `src/latent_logic/train/config.py`, `src/latent_logic/train/data.py`, `src/latent_logic/train/loop.py`; tests in `tests/test_train_data.py` and `tests/test_train_loop.py`. One code change, so run ids break once.
- [x] Change:
  - `RunConfig.curriculum` as in decision 5. It is validated: keys exactly `key`, `start`, `stop`, `threshold`; `start ≤ stop`; `0 < threshold ≤ 1`. It is dropped from `canonical()` when None.
  - `encode_records(..., level_key=None)` fills `Encoded.level` ([N] int64, −1 where the meta field is missing). `_subset` and every `Encoded(...)` construction carry it. `load_task` passes the key through.
  - `train()`:
    - draws batches from the train rows with `level ≤ stage`, rebuilding the shuffled stream on each advance (seeded by run seed and stage);
    - computes the current-stage validation accuracy from the same validation pass (no second forward pass) and advances per decision 3;
    - applies decision 4's patience rule.
  - Each `metrics.jsonl` line gains `stage` and `stage_val_acc`. `done.json` gains `curriculum: {"stages": [{"k", "entered", "passed"}], "k_reached", "final_stage"}`. Without a curriculum, neither file changes.
- [x] Test first:
  - `test_train_data.py::test_encode_records_level` (levels from `meta.k`; −1 when the key is missing; `_subset` keeps them);
  - `test_train_data.py::test_runconfig_curriculum_validated` (bad keys, `start > stop` and threshold 0 or > 1 raise; None is not in `canonical()`);
  - `test_train_loop.py::test_curriculum_stream_only_draws_open_stages` (every batch at stage s has `level ≤ s`);
  - `test_train_loop.py::test_curriculum_advances_and_records_stages` (quick compose, `skip_gate`; threshold 1e-9 advances once per eval, from `start` to `stop`; `done.json` lists the stages in order; `metrics.jsonl` carries `stage`);
  - `test_train_loop.py::test_stage_advance_resets_patience` (a run whose all-k validation does not improve but which advances is not early-stopped at the advance);
  - `test_train_loop.py::test_no_curriculum_unchanged` (a fixed tiny run without `curriculum` writes the same metrics as the same run with the code path disabled; neither file gains the new fields).
- [x] Done:
  - suite green;
  - `repilot_report.py` and `tier1_report.py` regenerate identically except the date line (they read frozen runs; models still load);
  - the ledger records the new code fingerprint.

### 3. Smoke and stage-1 throughput

- [x] Run: a 2,000-step curriculum run on `compose_x5` Z2, both arms, seed 0, one at a time, `patience` 0.
- [x] Done: the ledger records stage-1 steps/s for each arm, whether either arm passed stage 1 within 2K steps (a hint, not a reading), and the revised ceiling.

### 4. Runner

- [x] Files: new `scripts/compose_curriculum.py` (reusing `tier1_pilot.py`'s `Cell`, `expand`, `status`, `run_jobs`, `acquire_lock`, `freeze`, keep-awake and the queue loop from task 1); `configs/curriculum/*.yaml`.
- [x] Change: one stage, 4 runs, `--jobs` 1, logs under `runs/_curriculum/`. When every run has `done.json`, it writes `docs/results/z2-curriculum-runs.json`. Same exit-4 refusal as task 1.
- [x] Test first: `tests/test_pilot.py::test_curriculum_cells` (4 unique run ids; corpus `compose_x5`, rung Z2, split `id`, arms fixed/looped, seeds 0/1, `max_steps` 200,000, `patience` 20,000, lr 1e-3, curriculum as decision 5) and `::test_curriculum_resumes`.
- [x] Done: `--dry-run` lists the 4 runs; configs committed.

### 5. Report

- [x] Files: new `scripts/curriculum_report.py` (reuses `repilot_report.py`'s `regime_table`, `fit_note`, `flat_check` and `tier1_report.compose_table`, plus `tier1_digs.pair_splits`); output `docs/results/z2-curriculum.md`.
- [x] Change: renders decision 7 in order:
  - (i) stage 1 per run;
  - (ii) `k_reached`, accuracy by k and k* against P7, H1 and H2, only for runs that pass (i);
  - (iii) the stage timeline table, regimes, minimal pairs, the re-pilot Z2 rows beside these;
  - (iv) when (i) fails on every run.
- [x] Test first, in `tests/test_pilot.py`:
  - `::test_k_reached` (from `done.json` stages: none passed → 0; passed 1–5 → 5; all 8 passed and final mix ≥ 0.95 → 8);
  - `::test_curriculum_primary_reading` (one run failing stage 1 is named, and its depth readings are withheld).
- [x] Done: the report renders from fixture runs; suite green.

### 6. Run

- [x] Run in the background: `.venv\Scripts\python scripts/compose_curriculum.py`.
- [x] Done: 4 runs with `done.json` (a gate failure is final and reported); manifest frozen and committed.

### 7. Reading

- [x] Run: `.venv\Scripts\python scripts/curriculum_report.py`.
- [x] Done:
  - the report states decision 7's readings in order, each marked as under a curriculum;
  - the ledger records the outcome; if (i) fails on every run, the next lever is an open decision.

## Risks

- **Stage 1 does not fit either.** That would mean the single Z2 step is not learned from about 8,600 k = 1 items at 107K. This is informative in itself (decision 7 (iv)), and costs at most 20K steps per run before patience ends it.
- **Stages pass by memorising.** Validation is held out by pair, so a stage passes only on items not trained on. Minimal-pair split rates (iii) show whether a pass rests on the chain or on surface cues.
- **Forgetting at later stages.** Cumulative mixing should prevent it. The test side reports every k on `best.pt`, so a drop at small k is visible.
- **The curriculum flatters arm 2 or arm 1.** Both arms get the same schedule and rule. The reading is the gap between them under one regime, with the spec deviation stated (decision 1).
- **T1-D9 and T1-D10 (`evaluate` split work) also touch `train/data.py`.** Each batch of `train/` edits breaks run ids once. The manifests keep finished stages readable, so the order does not matter. Batch them if both are ready at once.
