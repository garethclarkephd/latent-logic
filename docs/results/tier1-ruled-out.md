# What Tier 1 has ruled out

Written 2026-11-14, after the T1-D17 reading. Interpretation, not a pre-registered reading. Sources: the Tier 1 ledger ([2026-10-26-tier1-progress.md](../plans/2026-10-26-tier1-progress.md)) and the reports it links. Almost everything ruled out is an explanation of a failure or of a false success; nothing about the two arms or about depth is ruled out or confirmed.

## The research goals the last column refers to

- **G1, looped depth.** Arm 2's iterations track `depth_parallel` with slope 0.7–1.3 per level.
- **G2, fixed-depth limit.** Arm 1 fails Z2 chains at k ≳ L + 2 = 6 while the no-flip control rung stays flat.
- **G3, the programme question.** Is recurrence the missing primitive, so that the arms differ on depth?
- **Tier 2.** SAFER, binding and fixed points. Not started; the `bind` and `fixedpoint` corpora have passed the gate only.

## Ruled out

| Claim ruled out | Evidence | Strength | So what? | For the research goals |
|---|---|---|---|---|
| The k = 8 chains on `compose_x5` were composition | With position parity removed, all 12 cells score 0.487–0.504 (T1-D14) | Strong; pre-registered reading is "partial" | There is no positive chain result. The curriculum runs cannot be cited for either depth prediction. | G1 and G2 have no run behind them. Arm 1 flat to k = 8 looked like a kill of G2, and the 0.25 slope like a miss of G1; both readings are void, so both goals are open. |
| A gate pass means no shortcut | `compose_x5` passed the gate and carried that cue; position-aware baselines reach 0.524 at most | Strong | Every new corpus needs a shift or parity test on trained checkpoints before a result counts as composition. | No pass or kill of G1 or G2 will stand without that test. The Tier 2 corpora have the gate only, so the same applies to them. |
| The parity cue survives fixed-width literals | 18 cells at odd shifts score 0.483–0.513 (T1-D16) | Strong | `compose_fixed` is the rendering to keep building on. Its failures are not that cue. | G1 and G2 can be tested on this rendering once runs reach k ≥ 6. The solutions still read absolute position, so a success there needs the shift test too. |
| Early stopping hid progress on `compose_fixed` | The patience rule replayed on each run costs no stage (T1-D16) | These four runs only | More steps are not the lever. Patience can go back on and save roughly a third of each run. | No goal is waiting on longer runs. The compute goes to seeds. |
| Arm 1 cannot learn one Z2 step without the cue | Arm 1 passes stage 1 by step 10,000, with 1.000 and 0.989 on unseen items (T1-D16) | Strong at 3,000 pairs | The single step is learnable at 107K. The block is in scaling up, not in the primitive. | G2's precondition holds: arm 1 can do one step, so a later failure near k = 6 would be about depth, not about the step. |
| Arm 2 beats arm 1 without the cue | T1-D15's reversal did not repeat; both arms read 2, 1 (T1-D16) | It was noise | No arm difference can be read from two seeds. Four per arm is the minimum; 15 give 68% power for a 0.75 against 0.25 difference by Fisher's exact test, and 18 give 83%. | G3 has no evidence either way from chains. The arms are indistinguishable so far, which at two seeds says nothing. |
| The same config and seed give the same run | Runs diverge by whole stages after 1,000 matching steps (T1-D16) | Strong | Runs cannot be paired by seed. Every comparison is between distributions, so seeds per cell are the unit of evidence. | Each goal has to be restated as a rate or a distribution over seeds: the share of runs reaching k, the spread of slopes. That sets the compute, which ICHEC class C covers. |
| The models cannot follow chains at all | The no-flip control rung stays at 0.998 or above at every k, both arms | Strong | The difficulty is the polarity flip, not chain-following. The control rung should stay in every design. | The control half of G2 holds so far. It is the only part of any goal with support. |
| Depth failure on `evaluate` is a length or position artefact | Depth 3–4 is at chance on inputs no longer than training inputs (O9) | Strong | It is a real negative for both arms. Testing depth there needs a split that trains across depths, which T1-D9 already chose. | Weak evidence against G3: the looped arm fails exactly as the fixed arm does, and 7 of 8 slopes miss G1's band. Two seeds, two budgets, and test sets with almost no depth range. |
| The large corpus failed through bad labels, encoding or config | 0 mismatches of 34,522 items; config differs only in corpus and name (T1-D17) | Strong | The flat runs are a finding about training. There is no data fix to make. | A null on a goal can be read as a null. The harness is not the suspect. |
| It failed because of which items it contains | First, last and random quarter subsets all open, 6 of 6 (size check) | Arm 1, short runs | Pool size is the variable. A stage-1 pool of 3,000 pairs per cell is a known-working start for the k = 3 test. | A route to G1 and G2: open on a small pool, then widen. Pool size is also a hidden variable in any arm comparison, so both arms must share it. |
| It failed through fewer passes per item | Items were seen about 1,480 times; the collapse comes by step 4,000 at any size | Strong | Opening is decided early. Runs of 20,000 steps can measure it, which makes ten seeds per cell cheap. | The precondition for every goal, that both arms open reliably, can be measured on the laptop in an afternoon. |
| Weight decay alone shrank the readout | Decay leaves 55–67% of the initial norm; the checkpoints hold 3–6% | Two checkpoints | The collapse is driven by the gradient. Decay may still hold the plateau in place, so it earns one probe cell, not a recipe change. | Every goal is conditional on the recipe. Both arms share it, so it blocks the arm comparison without biasing it. |

## Not ruled out

| Open point | Why it is open | For the research goals |
|---|---|---|
| Data as the limit on the k = 3 gap | No run on the large corpus reached k = 3 (T1-D17) | Until runs pass k = 3 neither G1 nor G2 can be read; G2 needs k ≥ 6. |
| The budget | Every cue-free run is at 107K | G2 is stated per depth L, not per budget, so a larger budget is a fair way to get there. |
| Any difference between the arms | No cue-free run gets deep enough, at two seeds | G3 is untouched. |
| Why pool size blocks the opening | Views per item, item count and the role of weight decay are all candidates | Decides how the route to G1 and G2 is built. |
| Length as a cue | The marker still lengthens every input | A success on `compose_fixed` would still carry this confound. |
| Absolute position in the cue-free solutions | Any shift of 1–7 tokens gives chance; one cell at a shift of 16 is below chance, unexplained | The solutions found so far are not the composition G1 and G2 are about. |

## Where each goal stands

| Goal | Status |
|---|---|
| G1, looped depth | Untested. No cue-free looped run solves chains past k = 2. |
| G2, fixed-depth limit | Control half holds. The failure point is untested, and the apparent counterexample was the cue. |
| G3, recurrence | No evidence from chains. Weak evidence against from `evaluate`. |
| Tier 2 | Not started. |
