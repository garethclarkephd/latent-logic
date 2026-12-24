# Compose re-pilot plan (T1-D8)

**Goal.** Find out whether compose fails in the Tier 1 pilot because of the training regime or because of the architecture, before P7 or EXP-2 H1–H3 is read. Decision T1-D8 (2026-10-31, answer "More data + longer"): R0 and Z2 `id` at 107K, arms 1 and 2, seeds 0 and 1, with ×5 pairs per (rung, order, k) cell (3,000) and fable-review's step allowance (max 200K, patience 20K). Nothing is read off Z2 unless arm 1 is flat on R0 to k = 8.

**Why.** [tier1-observations.md](../results/tier1-observations.md):
- O16: compose memorised; train loss reached about 0 while validation stalled.
- O17: looped Z2 never fit its training set before patience ended it.
- O18: R0, which EXP-2 H1 expects flat with k* = 8, fell to k* = 3 for both arms. So the pilot's Z2 failure cannot be attributed to parity or depth.

**Specs.**
- [EXP-2](../experiments/EXP-2-group-complexity-depth.md): line 19 ("Flat" means ≥ 95% at every k ≤ 8), line 25 (H1), §3.5 (sizes), §5 items 1 and 3.
- fable-review line 176 (recipe: max 200K, patience 20K).
- Tier 1 ledger: T1-D2, T1-D4, T1-D8; spec issues 6 and 7.

**Verify.**
- `.venv\Scripts\python -m pytest` (whole suite).
- `.venv\Scripts\python scripts/compose_repilot.py --dry-run` (cells and run ids).
- `py scripts/tier0_gate.py --only compose_x5 --report docs/results/compose-x5-gate.md` (the gate on the new corpus).

## Decisions fixed up front

1. **Corpus.** A new gate corpus `compose_x5` is added: `generate compose --rungs R0 Z2 --per-cell 3000`, seed 0, with the same `compose_id` / `compose_ex` splits as `compose`. That is 3,000 pairs per (rung, order, k), 96,000 records per rung, against the pilot's 19,200; after the split, about 69K training records per rung instead of 13,824. Z5, F20 and S5 are left out because T1-D8 names R0 and Z2 only. The Tier 0 `compose` corpus is not changed.
2. **Recipe.** As the pilot, except:
   - `max_steps` 200,000 and `patience` 20,000;
   - the cosine schedule runs over the 200K steps (`lr_at` reads `max_steps`).
   - lr stays at the 107K `evaluate` pick, 1e-3, for both arms. T1-D8 chose data and steps, not lr tuning, so the two changes are tested without a third one.
3. **Cells.** `compose` `id`, rungs R0 and Z2, arms fixed and looped, budget 107K, seeds 0 and 1 (`split_seed` = seed): 8 runs. `ex` is not run (O21; N4 deprioritised the extrapolation split).
4. **Pre-registered reading (set before any run):**
   - **(i) Primary, the T1-D8 condition.** Arm 1 on R0 `id` scores ≥ 0.95 at every k = 1…8, on each seed separately (EXP-2's "flat", line 19).
   - **(ii) Only if (i) holds:** Z2 is read for P7 (arm 1 at chance by k ≈ 6, arm 2 flat), H1 (arm 1 Z2 k* ∈ [4, 7]) and H2 (arm 2 flat). As in the pilot, these are readings at 2 seeds, not passes or kills.
   - **(iii) Whatever (i) shows**, these are reported:
     - train and validation curves, and whether each run fits its training set (final train loss < 0.05) or memorises (validation below 0.9 while train loss < 0.05);
     - minimal-pair split rates by k (`tier1_digs.py` §6);
     - the step of best validation, and whether early stopping fired.
   - **(iv) If (i) fails,** Z2 is not read. The report says which regime the R0 runs ended in. The next lever (lr and weight decay tuned on compose, more data again, or another change) becomes an open decision.
5. **Concurrency.** Compose at 144 tokens is GPU-bound. In the pilot, three concurrent Z2 runs trained at 8.5–8.6 steps/s (arm 1) and 4.3–4.7 (arm 2) each, while one run alone did 35.5 and 17.2. Three at once gave less total throughput than one alone. The runner's `--jobs` is set from task 4's measurement. Expect 1 for Z2, possibly 2 for R0.
6. **Run ids.** Every change under `models/`, `train/` and `eval/` gives new run ids. So before any such change, the pilot's 28 run ids are frozen in a committed manifest, and everything that reads the pilot reads the manifest (task 1). The changes that are due anyway go into the same code change as the corpus variant, so ids break once:
   - the deferred memory fix in `train/loop.py`;
   - the stale `models/`, `train/` and `eval/` `__init__.py` docstrings;
   - the τ grid extended above 0.01, from N2 (every pilot run picked the grid's top).

## Compute

| Quantity | Figure | Source |
| --- | --- | --- |
| Z2 107K steps/s alone, arm 1 / arm 2 | 35.5 / 17.2 | Tier 1 ledger, "Pilot throughput and schedule" |
| One run at 200K steps, arm 1 / arm 2 | 5,634 s / 11,628 s | 200,000 ÷ the line above |
| 8 runs, serial, every run to 200K, R0 charged at Z2's rates | 69,048 s ≈ 19.2 h | 2 rungs × 2 seeds × (5,634 + 11,628) |
| Periodic validation | ≈ 0.4 s (arm 1) and 2.0 s (arm 2) per eval, 200 evals | pilot `eval_s` × 5 (validation 7,680 items) |

19.2 h is a ceiling:
- R0's inputs are at most 79 tokens against Z2's 144. In the pilot, concurrent R0 ran 3× faster than concurrent Z2 (25–29 against 8.5 steps/s for arm 1).
- Early stopping with patience 20K ends any run whose validation stops improving.

Task 4 replaces these figures with measurements on the new corpus. The run goes in the background with the OS lock and keep-awake of `tier1_pilot.py`.

## Tasks

### 1. Freeze the Tier 1 pilot

- [x] Files: new `docs/results/tier1-pilot-runs.json`; `scripts/tier1_pilot.py`, `scripts/tier1_report.py`, `scripts/tier1_handread.py`, `scripts/tier1_digs.py`, `scripts/tier1_e2e.py`, `tests/test_acceptance_tier1.py`, `tests/test_pilot.py`.
- [x] Change:
  - The manifest holds:
    - the 28 pilot run ids with their cell, seed and stage;
    - the throughput and lr run ids;
    - the lr picks;
    - `code_fingerprint()`, `split_fingerprint` per task, and the commit they were trained at.
  - `tier1_pilot.py --freeze` writes the manifest. `tier1_pilot.py` refuses to queue (exit 4, with a message) when the current code fingerprint differs from the manifest's, so a later code change cannot retrain the pilot.
  - The report, hand-read and digs scripts and the exit acceptance test read the run list from the manifest instead of recomputing run ids.
  - `tier1_e2e.py` clones at the manifest's commit.
  - The manifest machinery is generic (`manifest(stage) -> run ids`), so the re-pilot gets its own manifest the same way.
- [x] Test first: `tests/test_pilot.py::test_report_reads_manifest` (fixture runs listed in a fixture manifest; a run directory not in it is ignored) and `::test_queue_refuses_after_code_change` (a manifest with another fingerprint → exit 4, nothing queued).
- [x] Done: `tier1_report.py` regenerates `docs/results/tier1-pilot.md` identical except the date line; the exit acceptance test is green; suite green.

### 2. Corpus variant and the batched code change

- [x] Files: `scripts/tier0_gate.py` (`Corpus("compose_x5", ...)`); `src/latent_logic/train/config.py` (`RunConfig.corpus: str | None = None`, default = the task's own gate corpus); `src/latent_logic/train/data.py`; `src/latent_logic/train/loop.py`; `src/latent_logic/models/halting.py`; the `models/`, `train/` and `eval/` `__init__.py` docstrings.
- [x] Change:
  - Every lookup from task to gate corpus takes the corpus name instead: `corpus_argv`, `corpus_fingerprint`, `split_fingerprint`, the `generate_corpus` cache name, `read_corpus`, `load_records`/`load_task`, and `gate_check`'s `CORPORA[...]`, `read_corpus` and cache key.
  - `SPLITS`, `unit_of`, `_strata` and the split builders still key on the task, so `compose_x5` gets compose's splits and strata unchanged.
  - The memory fix: `train()` drops the corpus records once the splits are encoded, keeping only the test records it scores.
  - `DEFAULT_GRID` gains 3e-2 and 1e-1.
  - The docstrings describe the built modules.
- [x] Test first, in `tests/test_train_data.py`:
  - `::test_corpus_variant_uses_its_arguments` (`compose_x5` quick generates with its own `--per-cell` and fingerprint, while splits and strata equal compose's);
  - `::test_default_corpus_unchanged` (`corpus=None` gives the same records and split fingerprint as before the change).
  - In `tests/test_halting.py`, `::test_grid_extends_above_1e-2`.
- [x] Done:
  - suite green;
  - `scripts/param_table.py` prints `compose_x5` R0 and Z2 at 107K within ±2% (the position table may grow from 144 to 145: spec issue 7 notes 145 occurs at about 107 per 30,000 k = 8 records), with the dimensions recorded in the ledger;
  - peak memory of one `evaluate` run measured before and after the fix.

### 3. Gate the new corpus

- [x] Run: `py scripts/tier0_gate.py --only compose_x5 --report docs/results/compose-x5-gate.md` (time it; the Tier 0 full gate took 49.6 min for every corpus).
- [x] Done:
  - every gated row passes on split seeds 0–2 for `id` (R0, Z2), and each run's own re-check passes on seeds 0 and 1;
  - a failing row is fixed in the data, not by moving a threshold (the pattern of spec issue 6), and recorded as a spec issue.

### 4. Throughput and schedule

- [x] Run: 2,000-step cells on `compose_x5`, R0 and Z2 × both arms, one at a time, then the Z2 pair together.
- [x] Done: the ledger records steps/s alone and together, the `--jobs` choice (the largest value whose total throughput beats running alone by ≥ 1.3×), and the expected and worst-case wall time at 200K.

### 5. Runner

- [x] Files: new `scripts/compose_repilot.py`, reusing `tier1_pilot.py`'s `Cell`, `expand`, `status`, `run_jobs`, `acquire_lock`, keep-awake and manifest code; `configs/repilot/*.yaml`.
- [x] Change:
  - one stage, 8 runs, logs under `runs/_repilot/`;
  - `--jobs` from task 4;
  - `--freeze` writes `docs/results/compose-repilot-runs.json` when every run has `done.json`.
- [x] Test first: `tests/test_pilot.py::test_repilot_cells` (8 unique run ids; corpus `compose_x5`, `max_steps` 200,000, `patience` 20,000, lr 1e-3, rungs R0/Z2, split `id`, seeds 0/1) and `::test_repilot_resumes`.
- [x] Done: `--dry-run` lists the 8 runs; the configs are committed.

### 6. Run

- [x] Run in the background: `.venv\Scripts\python scripts/compose_repilot.py`.
- [x] Done: 8 runs with `done.json` (or a gate failure, which is final and reported); manifest frozen and committed. 8/8 done, no gate failures, 3.5 h.

### 7. Report and reading

- [x] Files (built as `scripts/repilot_report.py`, which reuses both scripts' tables instead of adding flags to them):
  - `scripts/tier1_report.py` and `scripts/tier1_digs.py` take `--manifest` and `--output`, so they render any stage;
  - output `docs/results/compose-repilot.md`: tables (a), (b), (d), (f), (h), compose (c), and digs §1 and §6;
  - ledger.
- [x] Done: (i) holds; Z2 is at chance on every run because no Z2 run fits its training set; next lever is decision T1-D11 (ledger).
  - the report states decision 4's readings against their pre-registered conditions: (i) first, then (ii) only if (i) holds, (iii) always;
  - side by side with the pilot's compose `id` rows, so the effect of data and steps is visible;
  - the ledger records the outcome, and if (i) fails, the next lever as an open decision.

## Risks

- **The gate fails on the larger corpus.** More data shrinks the per-seed sampling noise behind spec issue 6, so this is less likely, not impossible. Task 3 runs before any training for this reason.
- **R0 is still not flat at 200K.** That is a result. Decision 4 (iv) says what follows.
- **Compute.** The ceiling is about 19 h of serial GPU time. Early stopping and R0's shorter inputs should bring it well under, and task 4 replaces the estimate.
- **T1-D9 and T1-D10 (the `evaluate` split changes) touch `train/data.py` again** and give new run ids again. With the manifests from task 1, that no longer disturbs finished stages. They are planned separately.
