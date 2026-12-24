# Does position parity carry a Z2 cue? (T1-D14)

**Goal.** Find out whether the Z2 ID solutions read the placement of `¬` through the parity of absolute positions, with no training. On the three ID runs that reached stage 8, every cell at d = 1, 3 and 5 scores below chance (0.11–0.43) and every cell at d = 2, 4 and 6 above it (0.60–0.94) ([z2-layout-parity.md](../results/z2-layout-parity.md)). That pattern was not pre-registered. If a cue exists, it comes before any other lever, because the fix would change the corpus.

Decision (2026-11-01), T1-D14: "Test parity cue", with the EXP-2 wording left until a corpus takes Z2 past stage 4 ("Wait for a Z2 corpus").

**The first form of the hypothesis was wrong.** The ledger said position parity might carry a running count of negations. It cannot: every link holds exactly two `¬` in both families, so the parity returns to its start at the end of each link. A plain XOR of `¬` positions, over all of them or the chain's, scores exactly 0.500 on sorted items at every k, and 0.45–0.52 on shuffled ones, because both members of a sorted pair share its value (a look at the `compose_x5` data, before this plan). The form that survives is local: from the generator, the parity of the `¬` count in a link's first-listed implication equals that link's flip, so the position of the implication after it shows the flip without the model comparing any tokens. That information is what the task asks for, so this is not a leak in itself. The question is whether the models read it through position, which would tie the solution to absolute position and could explain the layout result.

**Verify.** `.venv\Scripts\python -m pytest tests/test_pilot.py -k parity`, then the whole suite before the commit. `scripts/parity_check.py` edits nothing under `logic/`, `data/`, `models/`, `train/` or `eval/`, so no run id or corpus fingerprint changes.

## Decisions fixed up front

1. **Generator fact.** On sorted Z2 items of `compose_x5`, check per link that the `¬` parity of the first-listed implication equals `meta.flips[i]`. It must hold on every link; if it does not, this plan's premise is wrong and the rest does not run.
2. **Position-aware baselines.** The gate's baselines are order-free or position-blind, so none can see this. Two new logistic regressions, fitted on the `id` train side of `compose_x5` Z2 (split seeds 0 and 1, at most 20,000 items, pair-safe as for the gate):
   - `parity_bigram`: each adjacent token pair, crossed with the parity of its position.
   - `abspos_token`: each token crossed with its absolute position.

   Scored per (k, order) on the test side, using the gate's bar. **Visible:** best of (acc, 1 − acc) above 0.55 on any row in both split seeds. **Not visible:** otherwise. These stay in `scripts/`, because editing `data/shortcut.py` would change the corpus fingerprint.
3. **Checkpoint intervention.** The three ID curriculum runs that reached stage 8 (`500db4f54bc1`, `c2d69739216d`, `3fa4e8dc97e4`), their `id` test items at k = 1…4, accuracy at the exit. With n_i the number of `¬` before token i, every token gets position:
   - **baseline:** i. It must reproduce `done.json` per k.
   - **parity removed (R):** i + n_i. Each `¬` now moves later tokens by an even amount, so their parity no longer depends on the `¬` before them.
   - **parity kept (K):** i + 2·n_i. Parity is exactly as at baseline, and tokens move further than under R, so position magnitude works against the hypothesis.

   Only items that fit the position table are scored, with n reported.
4. **Pre-registered reading, per run and k:**
   - **Not readable:** K ≤ 0.60. The move itself destroys the solution, so the comparison says nothing.
   - **Cue used:** K − R ≥ 0.15 and R ≤ 0.65.
   - **No cue:** K − R ≤ 0.05.
   - **Partial:** anything else.

   Overall: one reading if every cell agrees, otherwise partial, reported as measured. This run's data are a read of three runs at 107K, with no pass or kill attached.
5. **What each outcome leads to.**
   - **Cue used:** it is recorded as an open decision with a drafted corpus change: every literal takes the same number of tokens (for instance a positive marker), so `¬` no longer moves anything. That needs a generator option, a gate run and new ID runs.
   - **No cue:** the hypothesis is dropped, and the below-chance pattern is reported as unexplained. Otherwise revisit the other levers (separating shift from fill, ramping the padding, or more data).
   - **Partial or not readable:** reported as measured and recorded as an open decision.

## Tasks

### 1. Script

- [x] `scripts/parity_check.py`: decisions 1–4, writing `docs/results/z2-parity-check.md`. `model.embed` is replaced on the loaded instance, so `models/` is untouched.
- [x] Test first in `tests/test_pilot.py`: the reading's four outcomes and overall rule on synthetic accuracies; positions for a small id tensor under R and K (parity removed and kept, padding ignored); the flip check on a real generated item; the baseline features.

### 2. Run and read

- [x] Run; verify decision 3's baseline against `done.json` (the script stops if it differs).
- [x] Done: decision 4's reading in the ledger, the roadmap and memory updated, and the next step recorded as an open decision. Reading: partial (8 cue used, 2 partial, 2 not readable, 0 no cue); baselines not visible.

## Risks

- **Three runs, one budget.** A reading here describes these checkpoints, not Z2 in general.
- **R and K are not the only possible parity mechanism.** A model could read parity some other way, so "no cue" drops this form of the hypothesis only.
- **R and K move positions by different amounts.** K moves further, which works against "cue used", and the K ≤ 0.60 rule catches the case where the move alone breaks the solution.
