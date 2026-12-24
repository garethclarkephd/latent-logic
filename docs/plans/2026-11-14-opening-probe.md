# Why pool size blocks the first step (T1-D18)

**Status: approved 2026-11-14 (approved: "Approve and build"). Harness built (commit d92f79d); no probe run has started. Paused 2026-11-14 evening (2026-11-14); on 2026-11-21 kept paused ("Leave paused; adopt all but EX"): nothing starts until resumed. To resume: the smoke runs and pair check of task 1 and 2, then `scripts/corpus_size_check.py --probe`, once the GPU is free.**

**Goal.** Find out what stops Z2 from leaving chance at k = 1 when the training pool is large. On `compose_fixed_x4` no run left chance in 200,000 steps (T1-D17), while quarter-size subsets of the same corpus open by step 5,000 ([z2-fixed-x4-size-check.md](../results/z2-fixed-x4-size-check.md)). Every later experiment needs both arms to open reliably, and how the k = 3 test is built depends on which of three things blocks the opening: the number of distinct items, how often each item is seen per step, or weight decay holding the plateau.

Decision (2026-11-14), T1-D18: plan the opening probe.

**Specs.** The T1-D17 recipe (Z2 `id`, 107K, lr 1e-3, curriculum over k from 1, threshold 0.95, `patience` 0), arm 1 only, on pools cut from `compose_fixed_x4`. Readings are rates over 10 seeds per cell; no run is paired with another (T1-D16).

**Verify.**
- `.venv\Scripts\python -m pytest` (whole suite).
- `.venv\Scripts\python scripts/corpus_size_check.py --probe --dry-run` lists 60 runs, 6 cells by 10 seeds, none finished.
- `.venv\Scripts\python scripts/corpus_size_check.py --probe --report` writes `docs/results/z2-opening-probe.md`.

## Decisions fixed up front

1. **Six cells, each one change from an anchor.** Seeds 0–9, arm 1, 20,000 steps.

   | Cell | Pool, pairs per cell | k = 1 training items | Batch | Weight decay | k = 1 views per item per 1,000 steps | One change from |
   |---|---:|---:|---:|---:|---:|---|
   | S | 3,000 (first) | about 8,650 | 256 | 0.1 | 30 | small anchor |
   | L | 12,000 (all) | about 34,500 | 256 | 0.1 | 7 | large anchor |
   | H | 6,000 (first) | about 17,300 | 256 | 0.1 | 15 | pool size, between the anchors |
   | L-b1024 | 12,000 | about 34,500 | 1,024 | 0.1 | 30 | L, batch |
   | S-b64 | 3,000 | about 8,650 | 64 | 0.1 | 7 | S, batch |
   | L-wd0 | 12,000 | about 34,500 | 256 | 0 | 7 | L, weight decay |

   S and L are the two conditions already seen (6 of 6 open, 0 of 9 open). The batch cells swap the views per item between the anchors while the item count stays put. lr is not re-tuned for the batch.
2. **Schedule.** `max_steps` 20,000, so the cosine runs over 20,000 steps: lr is 0.95e-3 at step 4,000 and 0.59e-3 at 10,000 (`lr_at`), against 1.00e-3 at both in the 200,000-step runs. T1-D17's collapse came by step 4,000, where the two schedules are within 6%; a run that opens later than that does so at a lower rate than it would have had, which is a limit of the probe. The size check's 5,000-step cosine (0.23e-3 at 4,000) is not repeated.
3. **Code.** Nothing under `src/` changes. The harness is `scripts/corpus_size_check.py`, which calls the real `train()` on a filtered pool with the gate re-check stubbed, since a subset is not a gate corpus. The code fingerprint is now `db6c3389cdd68d7d`, not T1-D17's `e62f0cc3e776770c`: commit 49f150c edited `train/` to register task `good`. The anchors therefore also test whether both behaviours survive that edit.
4. **What a run and a cell are called.**
   - A run **opens** if stage validation reaches 0.60 at any evaluation. It **collapses** if train loss is within 0.0005 of ln 2 at three evaluations in a row and it never opens. Anything else is **slow**.
   - A cell **opens** if at least 8 of 10 runs open, **collapses** if at most 2 do, and is **mixed** otherwise. Eight against two is p = 0.023 by Fisher's exact test; a true opening rate of 0.9 gives at least 8 of 10 with probability 0.93.
5. **Pre-registered reading, in order.**
   - **(i) Anchors.** S opens and L collapses. If S does not open, readings (iii) for S-b64 and (ii) are void. If L does not collapse, readings (iii) for L-b1024 and (iv) are void. Either failure is a finding and is recorded as an open decision: the T1-D17 picture then depends on the seed or on the code edit.
   - **(ii) Dose.** H **opens:** the half-size failure in the size check was its short schedule, and the threshold lies above 6,000 pairs. H **collapses:** the threshold lies between 3,000 and 6,000 pairs. **Mixed:** the transition is gradual, reported with its rate.
   - **(iii) Item count or exposure per step.** Read L-b1024 and S-b64 together.
     - **Exposure:** L-b1024 opens and S-b64 collapses. What blocks the opening is how much of each item a step carries, not how many items exist.
     - **Count:** L-b1024 collapses and S-b64 opens. The number of distinct items blocks it, whatever the batch.
     - **Batch rescues only:** both open. A large batch is enough on a large pool, and a small batch does not hurt a small one.
     - **Both block:** both collapse.
     - **Not separated:** either cell is mixed.
   - **(iv) Weight decay.** L-wd0 **opens:** decay holds the plateau. L-wd0 **collapses:** it does not. **Mixed** otherwise.
   - **(v) Measured, not read.** At every evaluation the harness also logs the norm of the tied readout's answer difference and the standard deviation of the logit difference over the open stage's validation items. The report gives, per cell, the step of collapse, the step of opening, the step stage 1 is passed, and both measures at steps 1,000, 4,000 and 20,000. T1-D17 found the answer difference at 3–6% of its initial norm on two plateau checkpoints; this says whether that holds across seeds and cells.
   - **(vi) Limits.** Arm 1 only: arm 2 collapsed too in T1-D17, and is tested once a lever is known. Exposure is not separated from gradient noise: a larger batch raises views per item and lowers noise together, and both predict the "exposure" outcome. The fix they point to is the same. Subsets are of `compose_fixed_x4`, not `compose_fixed` itself: most shuffled pairs differ between the two. lr is not re-tuned per batch. A 20,000-step cosine, decision 2. Ten seeds: Fisher's exact test has 96% power for 0.9 against 0.1 and 64% for 0.8 against 0.2.
6. **Not pre-registered.** Whether two arm 1 runs at once finish at least 1.3 times sooner than one after the other, measured on 2,000 steps before the queue starts. The queue runs two at once only if so. T1-D8 found 0.78 for an arm 1 and arm 2 pair.
7. **What each outcome leads to,** recorded as readings.
   - **Exposure, or batch rescues only:** the k = 3 test runs on `compose_fixed_x4` at batch 1,024, after a check that arm 2 opens there. No change under `src/`.
   - **Count:** only a small stage-1 pool opens. The k = 3 test draws stage 1 from 3,000 pairs per cell and later stages from all 12,000, which needs a change to `curriculum_stream` and so a new code fingerprint, batched with any other edit.
   - **Weight decay holds the plateau:** a recipe lever against Tier 1 decision 10, to be decided. The T1-D17 cells at weight decay 0 come before anything else, since the comparison runs must share the recipe.
   - **Both block, or not separated:** the block is not in these three levers. Next is the tied readout itself or the learning rate, as a new probe.
   - **An anchor fails:** stop and report before reading anything else.

## Compute

60 runs, one at a time. A 20,000-step arm 1 run at batch 256 is about 10 minutes at 35 steps/s, plus loading; task 1 caches each pool once so loading is under a minute. Batch 1,024 is unmeasured, guessed at 2 to 4 times the step time; batch 64 is assumed no slower than 256. About 9 hours for the 50 runs at batch 256 and 64, and 3 to 7 hours for the batch 1,024 cell: 12 to 16 hours in all, or two nights. The pair check in decision 6 could shorten it. The laptop must stay awake.

## Tasks

### 1. Harness, queue and report

- [x] `scripts/corpus_size_check.py`: `--batch-size` and `--weight-decay` on `--run`; each filtered pool written once to `runs/_opening_probe/_pools/` and read from there; a wrapper around `loop._val_metrics` that adds `readout_gap` and `logit_gap_std` to each metrics row, with no edit under `src/`. Test: the two measures on a tiny model against values computed by hand.
- [x] `--probe`: the six cells of decision 1 by seeds 0–9, resumable (a run with `done.json` is skipped), output in `runs/_opening_probe/<cell>-s<seed>/`, `--dry-run`, and a manifest `docs/results/z2-opening-probe-runs.json` (cell, seed, run directory, code fingerprint, commit) written at the end. Test: 60 unique labels, the cell table equals decision 1.
- [x] `--probe --report`: per-run status (opens, collapses, slow) and per-cell reading by decision 4; the four readings of decision 5 printed from functions with tests for every branch; the measures of (v).
- [ ] Smoke, not read: one 1,000-step run each at batch 1,024, batch 64 and weight decay 0, to check the metrics rows carry the new fields.

### 2. Run and read

- [ ] Pair check, decision 6.
- [ ] Background: `.venv\Scripts\python scripts/corpus_size_check.py --probe`.
- [ ] Report, then decision 5's readings in the ledger; roadmap and memory updated; the next step recorded as an open decision.

## Risks

- **An anchor may not reproduce.** The code under `train/` has changed since T1-D17, and seeds 2–9 are new on L. Decision 5 (i) makes that a finding, not a silent failure.
- **Batch changes more than exposure.** Decision 5 (vi) says what the probe cannot separate.
- **Arm 2 is not covered.** A lever found on arm 1 is not yet a recipe both arms open on.
- **Two nights of laptop time.** A run interrupted by sleep starts again from step 0; the queue is resumable by run.
