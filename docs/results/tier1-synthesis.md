# Tier 1 synthesis and multi-seed design

Synthesises the 94-run Tier 1 pilot and specifies the 18-seed comparison design for testing whether weight-tied recurrence buys reasoning depth in small transformers trained on propositional logic.

## Summary

A transformer computes each answer in a fixed number of layers, which bounds the serial reasoning it can do in one pass [1, 2]. Weight-tied looped transformers are proposed as a remedy [5, 8]. This project tests that proposal where it can be checked exactly. Very small transformers (about 50,000 to 400,000 parameters) train on propositional-logic tasks for which the minimum computation of every item is known by construction. A fixed-depth model and a weight-tied looped model are matched in parameters to within 2% and compared on chains of inference of increasing length. The predictions were registered before training [21]: the looped model's iterations should track the depth each item needs, and the fixed-depth model should fail beyond a chain length set by its number of layers.

A pilot of 94 runs on one consumer GPU built and validated the tooling. It also showed that surface-baseline gates do not catch every positional shortcut, and that runs of identical configuration differ widely in outcome on GPU—so conclusions require distributions over many seeds per condition rather than paired two-seed runs. The Phase 2 schedule specifies 1,104 short and full single-GPU runs across gated work packages, using 18 seeds per arm on every hypothesis-testing comparison.

## 1. Context and pilot findings

Whether transformers compose inference steps or pattern-match around them is an open question. Theory bounds what a fixed-depth transformer can compute in one pass [1, 2], and shows that problems needing more serial steps require more depth or intermediate steps [3]. Recurrence with shared weights and adaptive halting was proposed to supply that depth [5, 6], and looped transformers are reported to generalise to longer and harder problems [7, 8, 9].

The evidence from trained models is hard to read. Transformers have been reported to generalise to deeper reasoning chains than they were trained on [10]. Yet a model can reach near-perfect accuracy on logic problems by learning statistical features of the data rather than the reasoning [11, 12], shallow transformers can learn shortcut solutions that use fewer layers than steps and break out of distribution [4], and accuracy falls as the computation deepens [13]. In most benchmarks the computation an item needs is not known, so these effects cannot be separated.

This project uses propositional logic because both problems can be controlled. Labels come from truth tables, never from templates. Every item carries its sequential step count and its parallel depth, about $\log_2 k$ for a chain of $k$ links [4]. Every dataset must pass a gate of five surface baselines before any model trains on it.

The 94-run pilot produced two findings that shape the multi-seed protocol (see [`tier1-ruled-out.md`](tier1-ruled-out.md) for the full ruled-out matrix):

- **A surface gate is necessary and not sufficient.** The one condition in which models solved chains of eight steps (`compose_x5`) relied on a position-parity cue that no linear baseline saw (pre-registered counterfactual reading across 12 cells: *partial*, with the cue used in 8 of 12 cells, partial in 2, and not readable in 2; [`z2-parity-check.md`](z2-parity-check.md)). Positional information is a known source of failure in length generalisation [14]. The cue was exposed by a counterfactual position shift on the trained checkpoints, in the spirit of contrast sets [15], and removed by re-rendering literals at fixed width (`compose_fixed`). With the cue removed, no run has composed more than two steps ([`z2-fixed-full.md`](z2-fixed-full.md)).
- **GPU runs do not repeat.** The same configuration and seed diverge on GPU across whole curriculum stages after matching for the first 1,000 steps ([`z2-fixed-full.md`](z2-fixed-full.md)). Tooling nondeterminism is documented [19, 20], and seed variance is known to change benchmark conclusions [18]. With two seeds per arm, no outcome can reach $p < 0.05$ under Fisher's exact test (best 2-against-2 split: $p = 0.333$). Eighteen seeds per arm give 83% power to detect success rates of 0.75 against 0.25, and 96% for 0.80 against 0.20 [22].

The multi-seed study targets an answer, positive or negative, to three registered questions: whether looped iterations track required depth; whether a fixed-depth model fails at a predictable chain length while a no-flip control task stays flat; and whether the two architectures differ once shortcuts are excluded. A negative answer matters as much as a positive one, because looping is proposed as a route to length and depth generalisation [8, 9]. Code, deterministic generators and run manifests live in this repository (code under MIT, documentation and results under CC BY 4.0).

## 2. Multi-seed methodology and work packages

**Models.** Two arms. Arm 1 is a pre-norm transformer with $L = 4$ layers. Arm 2 applies one weight-tied block repeatedly [5], with the number of iterations sampled during training and a convergence-based exit at test time; halting is never supervised by the known step count. Parameter budgets (107K and 400K; 50K also checked in the pilot) are matched across arms within ±2%, counting every parameter including the position table.

**Tasks.** `compose`: chains of $k$ implications over a control rung (`R0`) with no polarity flips and a `Z2` rung where each link may flip polarity, $k = 1 \dots 8$ and later $16$, trained with a curriculum over $k$ [17]. `evaluate`: the truth value of a formula under an assignment, stratified by formula depth. Generators are deterministic from a seed, so corpora are regenerated from command lines and verified by fingerprint.

**Protocol.** Each experiment specifies its reading rules before runs execute [21]. Outcomes are rates and distributions over seeds rather than single-seed point estimates. Any positive composition result must survive counterfactual position and parity tests on the trained checkpoints [15]. Finished runs are frozen in JSON manifests by run identifier, code fingerprint and Git commit.

**Work packages (1,104 runs across A–G).** Packages C to G use 18 seeds per arm, the smallest sample size achieving at least 80% power at 0.75 against 0.25 under two-sided Fisher's exact test ($\alpha = 0.05$). Later packages run only if earlier ones pass their preconditions: B gates C, and C gates D to F.

- **A. Hardware calibration (40 short, 8 full runs).** Measure step rate and multi-run GPU packing, and repeat one local baseline condition on target cluster nodes before pooling any results across hardware.
- **B. Opening rates (480 short runs).** Sweep training-set size, batch size and weight decay for reliable single-step learning ($k = 1$). A single polarity flip is parity-like, the regime in which gradient descent shows a long plateau before sudden learning [16]. In the pilot, that plateau became permanent over 200,000 steps when the corpus was quadrupled (`compose_fixed_x4`), whereas quarter-size subsets of the exact same corpus opened within 5,000 steps ([`z2-fixed-x4-size-check.md`](z2-fixed-x4-size-check.md)). Runs of 20,000 steps, 30 seeds per condition.
- **C. The three-step gap (72 full runs).** Test whether data scaling after opening closes the generalisation gap between training fit and unseen chains at $k = 3$. Full 200,000-step runs, 18 seeds per arm, two data settings.
- **D. Arm contrast at 107K (144 full runs).** Both arms on the `R0` control and `Z2` rungs, in-distribution and extrapolating in $k$, 18 seeds per arm.
- **E. Arm contrast at 400K (144 full runs).** Same design at 400K matched parameters to separate depth limits from width/capacity limits.
- **F. Longer chains, $k = 16$ (72 full runs).** Extend `compose` to $k = 16$, where a one-pass count is harder for an $L = 4$ model, with 18 seeds per arm.
- **G. Depth split on `evaluate` (144 full runs).** Both arms across two parameter budgets on formula evaluation trained across depths, 18 seeds per arm.

## 3. Claim-by-claim evidence audit

Literature references `[1]`–`[22]` were verified on 2026-11-14 against primary publication pages (proceedings, ACL Anthology, arXiv or publisher). Empirical rows link directly to the corresponding code and generated reports in this repository.

| Claim | Support | Note |
|---|---|---|
| A fixed number of layers bounds what a transformer computes in one pass | [1], [2] | Theory results, under their stated precision assumptions |
| Problems needing more serial steps need more depth or intermediate steps | [3] | |
| Weight-tied recurrence and adaptive halting are proposed for depth | [5], [6] | |
| Looped transformers reported to help on algorithmic and length generalisation | [7], [8], [9] | [7] concerns in-context parameter efficiency rather than chain depth |
| Transformers reported to generalise to deeper chains than trained on | [10] | |
| High accuracy on logic reached through statistical features | [11], [12] | [11] is the closest prior result to this project |
| Shallow transformers find shortcuts using fewer layers than steps, brittle out of distribution | [4] | Also the source for parallel chain depth of about $\log_2 k$ |
| Accuracy falls as the computation gets deeper | [13] | |
| Positional information affects length generalisation | [14] | Background for the position cue, not evidence of it |
| Counterfactual edits expose what standard tests miss | [15] | |
| A parity-like step shows a plateau, then sudden learning | [16] | Sparse parities in MLPs and transformers; analogy, stated as such |
| Curriculum over $k$ | [17] | |
| Seed and tooling variance change conclusions; GPU runs are not bit-reproducible | [18], [19], [20] | |
| Pre-registration separates testing from exploration | [21] | |
| Parameter budgets matched within ±2% | [`tier1-pilot.md`](tier1-pilot.md) (§a) | Measured −0.21% to +0.10% across 50K and 107K cells |
| 94 Tier 1 pilot runs | Eight Tier 1 manifests: [`tier1-pilot-runs.json`](tier1-pilot-runs.json) (40), [`compose-repilot-runs.json`](compose-repilot-runs.json) (14), [`z2-curriculum-runs.json`](z2-curriculum-runs.json) (6), [`z2-ex-runs.json`](z2-ex-runs.json) (10), [`z2-ex-shift-runs.json`](z2-ex-shift-runs.json) (10), [`z2-fixed-runs.json`](z2-fixed-runs.json) (6), [`z2-fixed-full-runs.json`](z2-fixed-full-runs.json) (4), [`z2-fixed-x4-runs.json`](z2-fixed-x4-runs.json) (4) | Includes learning-rate, throughput and smoke runs |
| Five shortcut baselines gate every dataset | [`src/latent_logic/data/shortcut.py`](../../src/latent_logic/data/shortcut.py); [`tier0-gate.md`](tier0-gate.md) | Normalised gain over majority $\le 0.10$ |
| Eight-step `compose_x5` result relied on a position-parity cue no linear baseline saw | [`z2-parity-check.md`](z2-parity-check.md) | Pre-registered reading across 12 cells is *partial*: 8 cue used, 2 partial, 2 not readable; position-aware linear baselines $\le 0.524$ |
| With the cue removed, no run composed more than two steps | [`z2-fixed.md`](z2-fixed.md); [`z2-fixed-full.md`](z2-fixed-full.md); [`z2-fixed-x4.md`](z2-fixed-x4.md) | 12 runs across fixed-width, no-early-stop and 4× corpus checks |
| On four times the data no run learned one step; quarter-size subsets did | [`z2-fixed-x4.md`](z2-fixed-x4.md); [`z2-fixed-x4-size-check.md`](z2-fixed-x4-size-check.md) | Subsets tested on arm 1 only |
| Same configuration and seed diverge across curriculum stages on GPU | [`z2-fixed-full.md`](z2-fixed-full.md) (§ii); [`tier1-ruled-out.md`](tier1-ruled-out.md) | Losses match to $8.5 \times 10^{-7}$ over the first 1,000 steps and diverge thereafter; expected under [19], [20] |
| Two seeds per arm cannot reach $p < 0.05$; 18 give 83% power at 0.75 against 0.25 | Exact enumeration of Fisher's exact test, two-sided $\alpha = 0.05$ [22] | Best 2-against-2 split gives $p = 0.333$; power at $n = 18$ is $0.833$, and $0.958$ for $0.80$ against $0.20$ (at $n = 15$: $0.675$ and $0.872$, correcting an earlier 15-seed normal approximation) |

## References

1. M. Hahn. Theoretical limitations of self-attention in neural sequence models. *TACL* 8:156–171, 2020.
2. W. Merrill, A. Sabharwal. The parallelism tradeoff: limitations of log-precision transformers. *TACL* 11:531–545, 2023.
3. G. Feng, B. Zhang, Y. Gu, H. Ye, D. He, L. Wang. Towards revealing the mystery behind chain of thought: a theoretical perspective. *NeurIPS* 2023.
4. B. Liu, J. T. Ash, S. Goel, A. Krishnamurthy, C. Zhang. Transformers learn shortcuts to automata. *ICLR* 2023.
5. M. Dehghani, S. Gouws, O. Vinyals, J. Uszkoreit, Ł. Kaiser. Universal transformers. *ICLR* 2019.
6. A. Graves. Adaptive computation time for recurrent neural networks. arXiv:1603.08983, 2016.
7. L. Yang, K. Lee, R. Nowak, D. Papailiopoulos. Looped transformers are better at learning learning algorithms. *ICLR* 2024.
8. Y. Fan, Y. Du, K. Ramchandran, K. Lee. Looped transformers for length generalization. *ICLR* 2025.
9. A. Bansal, A. Schwarzschild, E. Borgnia, Z. Emam, F. Huang, M. Goldblum, T. Goldstein. End-to-end algorithm synthesis with recurrent networks: extrapolation without overthinking. *NeurIPS* 2022.
10. P. Clark, O. Tafjord, K. Richardson. Transformers as soft reasoners over language. *IJCAI* 2020, 3882–3890.
11. H. Zhang, L. H. Li, T. Meng, K.-W. Chang, G. Van den Broeck. On the paradox of learning to reason from data. *IJCAI* 2023, 3365–3373.
12. R. Geirhos, J.-H. Jacobsen, C. Michaelis, R. Zemel, W. Brendel, M. Bethge, F. A. Wichmann. Shortcut learning in deep neural networks. *Nature Machine Intelligence*, 2020. doi:10.1038/s42256-020-00257-z.
13. N. Dziri et al. Faith and fate: limits of transformers on compositionality. *NeurIPS* 2023.
14. A. Kazemnejad, I. Padhi, K. N. Ramamurthy, P. Das, S. Reddy. The impact of positional encoding on length generalization in transformers. *NeurIPS* 2023.
15. M. Gardner et al. Evaluating models' local decision boundaries via contrast sets. *Findings of EMNLP* 2020, 1307–1323.
16. B. Barak, B. L. Edelman, S. Goel, S. Kakade, E. Malach, C. Zhang. Hidden progress in deep learning: SGD learns parities near the computational limit. *NeurIPS* 2022.
17. Y. Bengio, J. Louradour, R. Collobert, J. Weston. Curriculum learning. *ICML* 2009, 41–48.
18. X. Bouthillier et al. Accounting for variance in machine learning benchmarks. *MLSys* 2021.
19. D. Zhuang, X. Zhang, S. L. Song, S. Hooker. Randomness in neural network training: characterizing the impact of tooling. *MLSys* 2022.
20. PyTorch documentation. Reproducibility. https://docs.pytorch.org/docs/stable/notes/randomness.html
21. B. A. Nosek, C. R. Ebersole, A. C. DeHaven, D. T. Mellor. The preregistration revolution. *PNAS* 115(11):2600–2606, 2018.
22. J. L. Fleiss, B. Levin, M. C. Paik. *Statistical Methods for Rates and Proportions*, 3rd edition. Wiley-Interscience, 2003.
