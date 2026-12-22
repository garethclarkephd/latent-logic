# ICHEC National Service, Class C application: draft

Drafted 2026-11-14 against the interim-service project page (Context and Outcome, Methodology, Justification; 2–3 pages; 2,500 normalised node hours, 1,000 GB, 12 months). Everything above the line below is for the owner and is removed before submitting.

**Before submitting**
- [ ] Fill every `[OWNER: …]` field.
- [ ] Confirm with the ICHEC Helpdesk that an adjunct appointment meets the applicant wording (Group Leader, Professor, Lecturer, Post-doc, Graduate Student).
- [ ] Active ICHEC account for the PI; LuxProvide Terms of Use signed by the PI.
- [ ] Proposal and abstract exported as two PDFs; apply at register.ichec.ie.
- [ ] Check the page count in the PDF. With 23 references the proposal may pass 3 pages; set the reference list in small type or cut references 9, 10 and 14 first.
- [ ] Re-check the figures marked "assumed" once the laptop probe has run.

**Owner's answers (2026-11-14):** "1,800 as drafted", then "Move to 18, 2,116 h" once the power figure was corrected; "Unfunded", "No, first project", "Public with the results".

### Each claim and what supports it

References were checked on 2026-11-14 against a primary page (proceedings, ACL Anthology, arXiv, publisher). Numbers in square brackets are the reference list at the end. Project records are paths in this repository.

| Claim in the proposal | Support | Note |
|---|---|---|
| A fixed number of layers bounds what a transformer computes in one pass | [1], [2] | Theory results, under their stated precision assumptions |
| Problems needing more serial steps need more depth or intermediate steps | [3] | |
| Weight-tied recurrence and adaptive halting are proposed for depth | [5], [6] | |
| Looped transformers reported to help on algorithmic and length generalisation | [7], [8], [9] | [7] is about parameter efficiency in context, not depth |
| Transformers reported to generalise to deeper chains than trained on | [10] | |
| High accuracy on logic reached through statistical features | [11], [12] | [11] is the closest prior result to this project |
| Shallow transformers find shortcuts using fewer layers than steps, brittle out of distribution | [4] | Also the source for parallel depth of about log2 k |
| Accuracy falls as the computation gets deeper | [13] | |
| Positional information affects length generalisation | [14] | Background for the position cue, not evidence of it |
| Counterfactual edits expose what standard tests miss | [15] | |
| A parity-like step shows a plateau, then sudden learning | [16] | Sparse parities in MLPs and transformers; analogy, stated as such |
| Curriculum over k | [17] | |
| Seed and tooling variance change conclusions; GPU runs are not bit-reproducible | [18], [19], [20] | |
| Pre-registration separates testing from exploration | [21] | |
| Budgets matched within 2% | `docs/results/tier1-pilot.md:11`; ledger table at `docs/plans/2026-10-26-tier1-progress.md:82` | Measured −0.21% to +0.10% |
| 94 pilot runs | the eight manifests `docs/results/*-runs.json` (40 + 14 + 6 + 10 + 10 + 4 + 6 + 4) | Includes learning-rate, throughput and smoke runs |
| Five shortcut baselines gate every dataset | `src/latent_logic/data/shortcut.py:741`; `docs/results/tier0-gate.md` | |
| The eight-step result was a position cue no linear baseline saw | ledger T1-D14, `docs/plans/2026-10-26-tier1-progress.md:326`–329; `docs/results/z2-parity-check.md` | Pre-registered reading is "partial": 8 of 12 cells cue used. Proposal says "largely explained" |
| With the cue removed, no run composed more than two steps | ledger T1-D16, `…tier1-progress.md:348`; `docs/results/z2-fixed-full.md` | 12 runs over T1-D15 to T1-D17 |
| On four times the data no run learned one step; quarter-size subsets did | ledger T1-D17, `…tier1-progress.md:362`; `docs/results/z2-fixed-x4-size-check.md` | Subsets tested on arm 1 only |
| Same configuration and seed diverge by whole stages | ledger T1-D16 (ii), `…tier1-progress.md:349` | Cause not isolated; [19], [20] make it expected |
| Two seeds per arm cannot reach p < 0.05; 18 give 83% power at 0.75 against 0.25 | Exact enumeration of Fisher's test, two-sided 0.05: best 2-against-2 split p = 0.333; power at n = 18 is 0.833, and 0.958 for 0.8 against 0.2 (at n = 15: 0.675 and 0.872); [22] for the test | **Corrected.** The earlier "15 seeds, 80% power" was a normal approximation. The design now uses 18 |
| Step rates, GPU share, memory per run | ledger, `…tier1-progress.md:148`–159 and 222–227 | Laptop only |
| MeluXina GPU node: 4 A100 40 GB, 64 cores, 512 GB | [23] | |
| 400K and k = 16 run times | none | Assumptions, marked in the table |

**Seeds.** Packages C to G use 18 seeds per arm, the smallest count with at least 80% power at 0.75 against 0.25. The request is 2,116 of the 2,500 allowed, so 384 normalised node hours of headroom remain beyond the 25% contingency.

---

## Title

Does recurrence buy reasoning depth in small transformers trained on propositional logic

## Basic information

| Field | Entry |
|---|---|
| Project class | C |
| PI | [OWNER: name, post, department, institution, address, email] |
| Scientific area | Computer science: machine learning, interpretability |
| Funding source | Unfunded |
| Grant number | n/a |
| Proposed start | [OWNER: date] |
| Duration | 12 months |
| Resources | 2,116 normalised node hours (610 GPU node hours, 60 CPU node hours); 100 GB storage; under 16 GB of RAM per run |

## Abstract

A transformer computes each answer in a fixed number of layers, which bounds the serial reasoning it can do in one pass [1, 2]. Weight-tied looped transformers are proposed as a remedy [5, 8]. This project tests that proposal where it can be checked exactly. We train very small transformers (about 100,000 to 400,000 parameters) on propositional-logic tasks for which the minimum computation of every item is known by construction. A fixed-depth model and a weight-tied looped model are matched in parameters to within 2% and compared on chains of inference of increasing length. The predictions were registered before training [21]: the looped model's iterations should track the depth each item needs, and the fixed-depth model should fail beyond a chain length set by its number of layers. A pilot of 94 runs on one consumer GPU built and validated the tooling. It also showed that runs of identical configuration differ widely in outcome, so conclusions need many seeds per condition. The compute requested supplies those seeds: about 1,100 short and full training runs, each on one GPU, run in parallel.

## 1. Context and outcome

Whether transformers compose inference steps or pattern-match around them is an open question. Theory bounds what a fixed-depth transformer can compute in one pass [1, 2], and shows that problems needing more serial steps require more depth or intermediate steps [3]. Recurrence with shared weights and adaptive halting was proposed to supply that depth [5, 6], and looped transformers are reported to generalise to longer and harder problems [7, 8, 9].

The evidence from trained models is hard to read. Transformers have been reported to generalise to deeper reasoning chains than they were trained on [10]. Yet a model can reach near-perfect accuracy on logic problems by learning statistical features of the data and not the reasoning [11, 12], shallow transformers can learn shortcut solutions that use fewer layers than steps and break out of distribution [4], and accuracy falls as the computation deepens [13]. In most benchmarks the computation an item needs is not known, so these cannot be separated.

This project uses propositional logic because both problems can be controlled. Labels come from truth tables, never from templates. Every item carries its sequential step count and its parallel depth, about log2 k for a chain of k links [4]. Every dataset must pass a gate of five surface baselines before any model trains on it.

The pilot produced two results that shape this request.

- **A gate is necessary and not sufficient.** The one condition in which models solved chains of eight steps was largely explained by a position cue that no linear baseline saw. Positional information is a known source of failure in length generalisation [14]. The cue was found by a counterfactual test on the trained models, in the spirit of contrast sets [15], and removed by re-rendering the data. With it removed, no run has composed more than two steps.
- **Runs do not repeat.** The same configuration and seed diverge on GPU by whole curriculum stages. Tooling nondeterminism is documented [19, 20], and seed variance is known to change benchmark conclusions [18]. With two seeds per arm, no outcome can reach p < 0.05 under Fisher's exact test. Eighteen seeds per arm give 83% power to detect success rates of 0.75 against 0.25, and 96% for 0.8 against 0.2 [22].

The outcome is an answer, positive or negative, to three registered questions: whether looped iterations track required depth; whether a fixed-depth model fails at a predictable chain length while a control task stays flat; and whether the two architectures differ at all. A negative answer matters as much as a positive one, because looping is being proposed as the route to length and depth generalisation [8, 9]. Code, data generators, pre-registered plans and all run records are kept in one version-controlled repository under the MIT licence. The repository will be made public with the results.

## 2. Methodology

**Models.** Two arms. Arm 1 is a pre-norm transformer with L = 4 layers. Arm 2 applies one weight-tied block repeatedly [5], with the number of iterations sampled in training and a convergence-based exit at test time; halting is never supervised by the known step count. Budgets are 107K and 400K parameters, matched across arms.

**Tasks.** `compose`: chains of k implications over a control rung with no polarity flips and a Z2 rung where each link may flip a sign, k = 1 to 8 and later 16, trained with a curriculum over k [17]. `evaluate`: the truth value of a formula under an assignment, split by formula depth. Generators are deterministic from a seed, so datasets are regenerated on the cluster and checked by fingerprint.

**Protocol.** Each experiment has a written plan with its reading rules fixed before the runs [21]. Outcomes are rates and distributions over seeds. Any positive result must also survive a counterfactual position test on the trained checkpoints [15]. Finished runs are frozen in manifests by run identifier, code fingerprint and commit.

**Software.** Python 3.10 or later and PyTorch 2 with CUDA, installed in a virtual environment from wheels. No compilers, MPI or licensed software. Jobs are SLURM arrays of independent single-GPU runs, four per GPU node, one GPU each. There is no multi-node job and no scaling behaviour to study: the models are tiny and the need is throughput in seeds.

**Work packages.**

- A. Calibration: step rate on the GPU nodes, runs per GPU, and one condition repeated on local hardware and on MeluXina before any results are pooled.
- B. Opening rates: which training-set size, batch size and weight-decay settings let both arms learn a single step reliably. A single polarity flip is parity-like, the setting in which gradient descent shows a long plateau before learning [16]. In the pilot the plateau became permanent when the training set was made four times larger, while quarter-size subsets of the same data learned. Short runs of 20,000 steps, 30 seeds per condition.
- C. The three-step gap: whether more data closes the gap between training and unseen chains at k = 3. Full runs, 18 seeds per arm, two data settings.
- D and E. The arm contrast: both arms on the control and Z2 rungs, in distribution and extrapolating in k, 18 seeds per arm, at 107K and then 400K.
- F. Longer chains: k = 16, where a one-pass count is harder for a four-layer model.
- G. Depth split on `evaluate`: both arms, two budgets, 18 seeds per arm.

Later packages run only if the earlier ones succeed; B gates C, and C gates D to F.

## 3. Justification

Run times are measured on an RTX 4080 laptop: 35 steps/s for arm 1 and 17 to 24 for arm 2 at 107K, so a full run of 200,000 steps takes 1.6 to 3.3 hours, 2.4 on average, and a 20,000-step run about a quarter of an hour. Training is limited by per-step launch overhead on one CPU thread, not by GPU arithmetic, so we assume the same times on a MeluXina GPU node (four A100 40 GB, 64 cores, 512 GB [23]) and correct them in package A. This is the applicant's first ICHEC project, and no figure here has been measured on MeluXina. Each run uses under 1 GB of GPU memory and under 16 GB of RAM.

| Package | Runs | Hours per run | GPU hours | GPU node hours (4 runs per node) |
|---|---:|---:|---:|---:|
| A. Calibration | 40 short, 8 full | measured there | 40.0 | 10.0 |
| B. Opening rates | 480 short | 0.26 | 125.0 | 31.2 |
| C. Three-step gap | 72 | 2.4 | 172.8 | 43.2 |
| D. Arm contrast, 107K | 144 | 2.4 | 345.6 | 86.4 |
| E. Arm contrast, 400K | 144 | 4.8 (assumed twice 107K) | 691.2 | 172.8 |
| F. Longer chains, k = 16 | 72 | 5.0 (assumed) | 360.0 | 90.0 |
| G. Depth split on `evaluate` | 144 | 1.5 | 216.0 | 54.0 |
| Subtotal | 1,104 | | 1,950.6 | 487.6 |
| Contingency, 25% | | | | 121.9 |
| **GPU node hours** | | | | **610** |

Normalised request: 610 GPU node hours × 3.37 = 2,056, plus 60 CPU node hours for dataset generation, the shortcut gate and reports, giving **2,116 normalised node hours**.

Jobs are single-node, with a wall time of 6 hours or less, and at most four nodes in use at once. Storage: datasets are regenerated in scratch and total under 50 GB; outputs per run are a metrics file and a checkpoint of under 1 MB. We request 100 GB.

The contingency covers the two assumed run times and the possibility that the nodes' CPUs are slower per step than the laptop's. If package A shows that one GPU carries several runs at once, the same plan uses fewer node hours and the remainder is returned.

## References

1. M. Hahn. Theoretical limitations of self-attention in neural sequence models. TACL 8:156–171, 2020.
2. W. Merrill, A. Sabharwal. The parallelism tradeoff: limitations of log-precision transformers. TACL 11:531–545, 2023.
3. G. Feng, B. Zhang, Y. Gu, H. Ye, D. He, L. Wang. Towards revealing the mystery behind chain of thought: a theoretical perspective. NeurIPS 2023.
4. B. Liu, J. T. Ash, S. Goel, A. Krishnamurthy, C. Zhang. Transformers learn shortcuts to automata. ICLR 2023.
5. M. Dehghani, S. Gouws, O. Vinyals, J. Uszkoreit, Ł. Kaiser. Universal transformers. ICLR 2019.
6. A. Graves. Adaptive computation time for recurrent neural networks. arXiv:1603.08983, 2016.
7. L. Yang, K. Lee, R. Nowak, D. Papailiopoulos. Looped transformers are better at learning learning algorithms. ICLR 2024.
8. Y. Fan, Y. Du, K. Ramchandran, K. Lee. Looped transformers for length generalization. ICLR 2025.
9. A. Bansal, A. Schwarzschild, E. Borgnia, Z. Emam, F. Huang, M. Goldblum, T. Goldstein. End-to-end algorithm synthesis with recurrent networks: extrapolation without overthinking. NeurIPS 2022.
10. P. Clark, O. Tafjord, K. Richardson. Transformers as soft reasoners over language. IJCAI 2020, 3882–3890.
11. H. Zhang, L. H. Li, T. Meng, K.-W. Chang, G. Van den Broeck. On the paradox of learning to reason from data. IJCAI 2023, 3365–3373.
12. R. Geirhos, J.-H. Jacobsen, C. Michaelis, R. Zemel, W. Brendel, M. Bethge, F. A. Wichmann. Shortcut learning in deep neural networks. Nature Machine Intelligence, 2020. doi:10.1038/s42256-020-00257-z.
13. N. Dziri et al. Faith and fate: limits of transformers on compositionality. NeurIPS 2023.
14. A. Kazemnejad, I. Padhi, K. N. Ramamurthy, P. Das, S. Reddy. The impact of positional encoding on length generalization in transformers. NeurIPS 2023.
15. M. Gardner et al. Evaluating models' local decision boundaries via contrast sets. Findings of EMNLP 2020, 1307–1323.
16. B. Barak, B. L. Edelman, S. Goel, S. Kakade, E. Malach, C. Zhang. Hidden progress in deep learning: SGD learns parities near the computational limit. NeurIPS 2022.
17. Y. Bengio, J. Louradour, R. Collobert, J. Weston. Curriculum learning. ICML 2009, 41–48.
18. X. Bouthillier et al. Accounting for variance in machine learning benchmarks. MLSys 2021.
19. D. Zhuang, X. Zhang, S. L. Song, S. Hooker. Randomness in neural network training: characterizing the impact of tooling. MLSys 2022.
20. PyTorch documentation. Reproducibility. https://docs.pytorch.org/docs/stable/notes/randomness.html
21. B. A. Nosek, C. R. Ebersole, A. C. DeHaven, D. T. Mellor. The preregistration revolution. PNAS 115(11):2600–2606, 2018.
22. J. L. Fleiss, B. Levin, M. C. Paik. Statistical Methods for Rates and Proportions, 3rd edition. Wiley-Interscience, 2003.
23. LuxProvide. MeluXina user documentation, system overview. https://docs.lxp.lu/system/overview/
