# Z2 without the position cue: fixed-width literals (T1-D15)

**Goal.** Find out whether Z2 can be learned when `¬` moves nothing, and what the arms do then. The T1-D14 test ([z2-parity-check.md](../results/z2-parity-check.md)) took the 3 ID runs that reached stage 8 to chance (0.487–0.504 at k = 1…4) when position parity was removed, while keeping it, with tokens moved further, gave 0.543–0.941. So the flat arm 1 and arm 2's 2 iterations may rest on reading each link's flip through position.

Decision (2026-11-01), T1-D15: "Fixed-width literals".

**Specs.** The Z2 curriculum recipe ([2026-10-31-z2-curriculum.md](2026-10-31-z2-curriculum.md)), unchanged. H3, H4, P7 and CLAUDE.md's expected slopes, read as they were on `compose_x5`.

**Verify.**
- `.venv\Scripts\python -m pytest` (whole suite).
- `py scripts/tier0_gate.py --only compose_fixed` (both split seeds).
- `.venv\Scripts\python scripts/compose_curriculum.py --variant fixed --dry-run`.

## Decisions fixed up front

1. **Rendering only.** `literal_width="fixed"` gives each positive literal a marker token, `+ x 0`, so every literal takes 3 tokens. `¬` and `+` then substitute for each other in place, and no token's position depends on a sign. It changes the rendering of the same draws, so the items are `compose_x5`'s items with markers: same pairs, labels and splits, and the comparison with the ID curriculum runs is item for item. The default stays byte-identical (the existing golden hash), though editing `logic/` and `data/` changes new run ids, as before; frozen stages stay readable through their manifests.
2. **Fill is refused with it.** `distractors="fill"` raises under `literal_width="fixed"`: its target lengths assume today's rendering. If a later EX run needs both, that is a new decision.
3. **Length.** A Z2 item is 7 + 16k + 8d tokens at worst, 159 at k = 8 with 3 distractors, inside `MAX_TOKENS` (256). The position table grows with the longest item, so `build` re-matches the budget; exact counts are logged and must stay within ±2%.
4. **New corpus.** `compose_fixed` in the gate: R0 and Z2, 3,000 pairs per cell, `--literal-width fixed`, `COMPOSE_SPLITS`. The gate is not relaxed; a failing row is a finding, and is recorded as an open decision.
5. **Cells.** The curriculum's, on `compose_fixed`. Smoke: 2,000 steps, Z2, both arms, seed 0. Curriculum: Z2 `id`, arms fixed and looped, seeds 0 and 1, 107K, k = 1…8, threshold 0.95, up to 200,000 steps, patience 20,000, lr 1e-3, one at a time. 4 runs, manifest `docs/results/z2-fixed-runs.json`. No R0 runs: this split has no control question.
6. **Pre-registered reading, in order.**
   - **(s) Smoke, a hint only.** `stage_val_acc` at 1K and 2K, against 0.844 and 0.909 on `compose_x5`'s arm 1 smoke (the unpadded diagnostic's figures, same recipe).
   - **(i) Does Z2 learn without the cue?** Per run, `k_reached` against the `compose_x5` runs (arm 1: 8, 8; arm 2: 8, 1).
     - **Learns:** at least 3 of 4 runs reach stage 8.
     - **Does not learn past k = 1:** every run stops at k_reached ≤ 1.
     - **Mixed:** anything else, reported as measured.
   - **(ii) For runs that reach stage 8, the arms.**
     - **Arm 1:** accuracy by k and k\\*. Flat means ≥ 0.95 at every k = 1…8; anything else is a fall, which is what "arm 1 fails at k ≳ L + 2" predicted and `compose_x5` did not show.
     - **Arm 2:** exit by k and fixed-T accuracy (`exit_by_k.py`). The slope is read against 0.7–1.3 per `depth_parallel` level and 0.5–1.0 per link. **Still about 2 iterations:** T = 2 ≥ 0.98 at every k, as on `compose_x5`.
   - **(iii) Is the parity pattern gone?** `layout_check.py` on these runs, for runs that passed the matching stage, at d = 1…8 and 16.
     - **Gone:** every cell at d = 1, 3 and 5 is ≥ 0.45.
     - **Persists:** every such cell is < 0.45.
     - **Partial:** anything else.

     Position dependence may remain without this cue, so the pre-registered offsets of T1-D13 decision 10 run too and read separately. Clause length is now 8 tokens, so any recovery near d = 8 is reported as measured.
   - **(iv) Readings at 2 seeds, under a curriculum,** at one budget: not passes or kills.
7. **What each outcome leads to,** recorded as readings.
   - **Learns, arm 1 falls:** the cue was hiding depth; the ID split then starts to separate the arms, and EX on this rendering is the next question.
   - **Learns, arm 1 flat:** the cue was not needed for flatness. Longer chains (roadmap item 3) or the Walsh probes become the next question.
   - **Does not learn past k = 1:** the cue was what made k ≥ 2 learnable under this recipe. The next lever is open: the recipe, the budget or the data.

## Compute

Gate 2.4 min as run. Curriculum runs took 29–157 min each on `compose_x5`, so about 4.5 h at most for that rate; longer items run a little slower, and early stops shorten it.

## Tasks

### 1. Generator and corpus

- [x] Files: `logic/composition.py` (`render_tokens(f, marker)`, `render_instance(inst, marker)`), `data/tasks.py` (`composition_records(..., literal_width)`), `data/cli.py` (`--literal-width`), `scripts/tier0_gate.py`; tests in `tests/test_compose.py`.
- [x] Test first:
  - stripping `+` from the fixed records gives the default records exactly, ids and labels included, with `meta.n_tokens` the only other difference;
  - every literal is 3 tokens, and the members of a pair have the same length and differ only by `¬` and `+` swapped in place;
  - fill with fixed width raises; the default golden hash still holds.
- [x] Gate on `compose_fixed` passes; figures in the ledger.

### 2. Runner and report

- [x] `scripts/compose_curriculum.py --variant fixed` (logs `runs/_fixed/`, configs `configs/fixed/`, manifest above; the default variant unchanged). Test: 4 unique run ids on `compose_fixed`, none shared with the `compose_x5` runs.
- [x] `scripts/curriculum_report.py`: corpus, plan link and comparison label come from the manifests, so that `--manifest docs/results/z2-fixed-runs.json --repilot-manifest docs/results/z2-curriculum-runs.json --output docs/results/z2-fixed.md` compares with the `compose_x5` curriculum runs.

### 3. Run and read

- [x] Background: `.venv\Scripts\python scripts/compose_curriculum.py --variant fixed`.
- [x] Report, `exit_by_k.py --manifest ... --output docs/results/z2-fixed-exit-by-k.md`, and `layout_check.py --manifest ...` at both sets of offsets.
- [x] Done: decision 6's readings in the report and ledger; roadmap and memory updated; the next step recorded as an open decision. Readings: (i) mixed (k_reached 0, 0, 1, 2); (ii) does not apply; (iii) gone over 9 cells.

## Risks

- **Other positional cues.** Fixed width removes the sign's effect on position; it does nothing about absolute layout, and distractor count still moves later tokens. Reading (iii) reports what remains.
- **The marker is a new token.** It could carry something the gate does not see. The gate runs on it, and pairs stay substitution-only by test.
- **A harder task may simply take longer.** Patience is unchanged; if runs stop while still improving, that is reported, not re-run under a new threshold.
