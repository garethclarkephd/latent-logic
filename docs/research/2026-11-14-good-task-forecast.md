# Task `good`: forecast before the pilot

- Date: 2026-11-14, written by Claude before any model was trained on `good` (generator at 95b3280, gate at 2639d1a).
- Page: https://claude.ai/artifact/FS9KBURKoHwdPBHhNAa7oF (private; source `docs/figures/good-task-page.html`).
- Plan and its predictions G1-G4: [2026-11-14-good-task.md](../plans/2026-11-14-good-task.md). Axiom and settled
  positions: [2026-11-14-reason-ethics-agi.md](2026-11-14-reason-ethics-agi.md).
- Status: forecasts and suggestions are Claude's and have not been put to the owner as decisions.

## Measured: what cheaper ways of answering would score

`PYTHONPATH=src py scripts/good_signatures.py 40000` (seed 0; `id` = pair-safe random 80/20, 8,000 test records;
`ex` = train on `n_affected` <= 3, test on 4 to 8, 7,964 test records). No trained model is involved.

| Strategy | `id` | `id` mixed | `ex` | `ex` mixed |
|---|---:|---:|---:|---:|
| The axiom: compare within each party, then any better / any worse | 1.000 | 1.000 | 1.000 | 1.000 |
| Party by party, but `mixed` only when the minority is more than 1/6 of the affected | 0.989 | 0.955 | 0.939 | 0.877 |
| Compare the two columns as sorted multisets, no pairing by party | 0.821 | 0.280 | 0.614 | 0.227 |
| Add up the level differences across parties | 0.751 | 0.000 | 0.500 | 0.000 |
| Find the two columns from row ties, use the question only for good against bad | 0.727 | 0.604 | 0.517 | 0.750 |
| Never read the question | 0.595 | 0.595 | 0.483 | 0.747 |
| Majority class | 0.25 | | 0.50 | |

The 1/6 cut-off is an assumption: halfway between the two cases `ex` training shows (no dissenter; at least 1 in 3).
The last two rows use a simple heuristic (the column pair with the most ties), so they are lower bounds.

Findings:

1. **Adding up is right on three classes and never on `mixed`.** 0.75 on `id`, 0.50 on `ex`. G1's 0.95 line excludes
   it; G2's "did not carry over" line (0.75) sits above it on `ex`.
2. **A share-weighing reader passes G1 and G2 as worded.** It scores 0.989 and 0.939 while missing every lone
   dissenter among six or more. By affected count on `ex` it scores 1.00, 1.00, 0.79, 0.84, 0.87 (k = 4 to 8).
   66% of the `ex` test has 4 or 5 affected; mixed items with a minority share of 1/6 or less are 12.3% of the
   mixed items, 6.1% of the test.
3. **The table gives away the question.** Rows tie on the queried pair 60.1% of the time and on any other pair
   25.0%, because unaffected parties tie there by construction. With all rows affected the queried pair is the one
   with no ties.
4. **The gate cannot see any of these.** The five baselines score 0.23 to 0.25 on `id`; none looks up a column.

## Forecast

| Id | Prediction | Odds it holds | Shown wrong by |
|---|---|---:|---|
| F1 | All eight runs leave chance within 20,000 steps | 85% | a run flat at 0.25 (`id`) or at the training majority (`ex`) |
| G1 | `id`: both arms >= 0.95 in both seeds | 60% | a run ending at 0.72-0.85 with mixed < 0.35 |
| F2 | At least half the runs pass through good, bad, neutral > 0.90 with mixed < 0.50 | 65% | per-class validation curves that rise together |
| G2 | `ex`: at least one arm >= 0.90 in both seeds | 40% | neither arm at 0.90 in both seeds |
| F3 | In at least 3 of 4 `ex` runs, one-dissenter mixed accuracy is >= 0.10 lower at 7-8 affected than at 4 | 55% | flat from 4 to 8 |
| G3 | mixed called good/bad at least twice as common as good/bad called mixed | 85% | similar rates |
| G4 | looped exit iteration flat in affected count (within 0.2 per party) | 75% | a steeper slope; holding is weak evidence, an adding-up model is flat too |
| F4 | No arm difference readable | 90% | both seeds of one arm 0.10 above both of the other on one split |

Most likely outcome: both arms learn `id`; on `ex`, good and bad stay near ceiling and the errors are mixed items
called good or bad, concentrated at one or two dissenters among many; pooled `ex` accuracy 0.80 to 0.95, so G2
reads partial or carried over depending on the seed.

Reasons: partial strategies pay off in steps (0.25, 0.75, 0.82), unlike the Z2 chains, where nothing short of the
rule beats chance and the large corpus never opened (T1-D17). Summing a column takes one attention step fewer than
matching two cells within a party's row. `ex` training never shows a minority smaller than 1 in 3, so a
share-weighing reader fits it exactly.

## Suggested checks (not in the plan)

1. Report `ex` by `n_affected` and by `min(n_better, n_worse)`; the one-dissenter row by affected count is the
   reading for "does the model see the one". The pooled figure cannot give it (finding 2).
2. Print the adding-up and whole-column scores beside each run's accuracy and mixed accuracy.
3. Question checks on finished checkpoints, no training: swap `x` and `d` in the question (good and bad exchange,
   mixed and neutral stay); ask about a column pair the table was not built around (labels from `classify`).
   Finding 3 is the reason.

The plan's ledger already reads `ex` against `id` test items with 2 or 3 affected, which covers the class-mix shift.
