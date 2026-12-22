# EXP-5 — Universal constants: a measurement campaign across open models

Status: design, 2026-10-24. Standards as in `design review spec` Part 1: every claim carries a confidence (**H/M/L**), every candidate carries a kill criterion. No model is trained in this experiment except controls and small SAEs.

## 1. Purpose

The Quake III inverse square root (`0x5f3759df`) works on every machine because the IEEE-754 bit layout is the same everywhere; one constant, derived once, replaces a Newton iteration ([analytical treatment](https://www.arxiv.org/pdf/1603.04483)). The LLM analogue is structure that independently trained models share without anyone designing it. Five such constants are already in production: the RoPE base frequency, which [YaRN](https://arxiv.org/pdf/2309.00071) rescales to extend context; the first-token attention sink, which [StreamingLLM](https://arxiv.org/pdf/2309.17453) keeps as 4 sink tokens; massive activations in a handful of fixed residual dimensions ([Sun et al. 2024](https://arxiv.org/pdf/2402.17762)); [SmoothQuant](https://arxiv.org/pdf/2211.10438)'s migration strength α = 0.5; and low-rank keys and values, which [DeepSeek-V2's MLA](https://arxiv.org/pdf/2405.04434) compresses into a latent. [Speculative decoding](https://arxiv.org/pdf/2211.17192) is the Newton step itself: cheap draft, exact correction. Each was found by someone noticing a regularity, then exploited. None was found by looking for regularities systematically. This experiment does that for five candidates.

**Operational definition.** A measured quantity q is a *universal constant* when, across the panel in §2, after normalising for depth (layer index / L) and width (d_model), its cross-family coefficient of variation satisfies

```
CV_family = std(q over families at matched size) / mean(q)  ≤  0.15
and  CV_family ≤ 2 × CV_seed
```

where CV_seed is the same quantity across Pythia seed replicates (same data, same architecture, different initialisation). The 0.15 threshold is chosen because the exploited constants above sit well inside it (sink token count is exactly 1 at the first position in every model tested by StreamingLLM; SmoothQuant's α works in 0.4–0.6 across OPT, BLOOM and GLM, a CV of ≈ 0.14 around 0.5). The 2× CV_seed rule prevents calling a quantity universal when seed noise alone is large enough to hide family differences. A quantity passing on CV but failing the control in §5 (same value in random-init models) is an **architectural constant**, still useful, filed separately from a **learned constant**.

Why it matters: a learned universal constant is something every training run rediscovers, so a mechanism built around it transfers across models without retraining, which is the only kind of inference trick worth building for a two-person group. A constant that varies by family is a per-model tuning knob and is out of scope.

## 2. Model panel

Families chosen for coverage of architecture (GPT-NeoX, GPT-2, Gemma, Qwen, Llama, OLMo), training data (Pile, WebText, undisclosed, Dolma — open), and tooling (SAEs, seeds, checkpoints). All ≤ 7B so the whole campaign runs on one 48 GB GPU.

| Family | Sizes | Why | SAEs |
| --- | --- | --- | --- |
| Pythia (deduped) | 70M, 160M, 410M, 1B, 1.4B, 2.8B | 154 checkpoints each; [PolyPythias](https://arxiv.org/pdf/2503.09543) gives 9 seeds at 14M–410M | EleutherAI `sae-pythia-70m/160m`; ours at 410M |
| GPT-2 | 124M, 355M, 774M, 1.5B | oldest architecture in panel; learned absolute positions (RoPE confound) | OpenAI 2406.04093 for small; ours at medium |
| Gemma 3 | 270M, 1B, 4B (PT and IT) | [Gemma Scope 2](https://huggingface.co/google/gemma-scope-2-4b-it): SAEs and transcoders at every layer, widths 16k–1m | full |
| Qwen3 | 0.6B, 1.7B, 4B (base) | different tokenizer and data regime | none; train 16k at 4 layers |
| Llama 3.2 | 1B, 3B | most-used architecture | none at these sizes |
| OLMo 2 | 1B, 7B | [open training data](https://arxiv.org/abs/2501.00656v3) (Dolma/Dolmino) and checkpoints | none; train 16k at 4 layers |

Matched-size slice for the family CV: Pythia-1B, Gemma3-1B, Qwen3-0.6B and 1.7B, Llama-3.2-1B, OLMo-2-1B, GPT-2-XL. Six families, 20 models, plus 9 Pythia-160M seeds and 10 Pythia checkpoints (steps 0, 1k, 2k, 4k, 8k, 16k, 32k, 64k, 100k, 143k) at 160M and 1B.

## 3. The five candidates

### 3.1 Commitment depth

**Measure.** Train a [tuned lens](https://arxiv.org/abs/2303.08112v4) per model (affine translator per layer, 10M tokens of held-out Pile/C4). For a prompt whose final-layer top-1 token is correct, define

```
ℓ* = min { ℓ : argmax lens_ℓ'(h_ℓ') = argmax p_L  for all ℓ' ≥ ℓ }
c  = ℓ* / L
```

Also record `c_KL`, the first layer after which `KL(p_L ‖ lens_ℓ) < 0.1` nats stays true. Report the median and the full distribution of c per model × task.

**Prompts.** 2,000 each of four types: copying (repeated random token sequences, answer is the induction target), factual recall (country→capital, entity→year), two-digit addition, and natural next-token on held-out text restricted to tokens the model gets right. The black-box version of this question is already answered: [Wang & Zhu 2026](https://www.emergentmind.com/papers/2604.06613) find 52–88% of CoT tokens are generated after the answer is recoverable, and [Reasoning Theater](https://arxiv.org/pdf/2603.05488) separates belief from stated chain. EXP-5 measures the layer-level analogue.

**Predictions.** Natural text: median c = 0.75 ± 0.08 across families (**M**). Task ordering copying < factual < arithmetic, with copying ≈ 0.5 and arithmetic ≈ 0.85 (**M**). CV_family on natural-text c ≤ 0.15 (**M**). If not universal: c tracks family, with Gemma (wide, shallow) later than Pythia (narrow, deep).

**Cheap computation enabled.** Static per-task early exit: skip the top (1 − c) of layers on tokens classified as easy by the tuned lens at layer ℓ*, with the final layers run only on disagreement. At c = 0.75 the saving is 25% of layer FLOPs on exits, before overhead. Feeds the early-exit/waste-mapping programme deferred in design review M7.

### 3.2 Residual null space

**Measure.** For unembedding `W_U ∈ ℝ^{d×V}` (V ≫ d, so the exact null space is trivial), use the soft version. SVD `W_U = U Σ Vᵀ`; the *dark subspace* at tolerance ε is

```
D_ε(W_U) = span{ u_i : σ_i < ε · σ_1 },   ε = 0.01
```

For layer ℓ, the *never-read-again* subspace is `D_ε` of the stacked downstream read matrix `R_ℓ = [W_U ; W_Q^{ℓ'}; W_K^{ℓ'}; W_V^{ℓ'}; W_in^{ℓ'}]` for all ℓ' > ℓ (after folding LayerNorm scale). Collect the residual covariance `C_ℓ` from 200k tokens (online, mean-centred, no caching). Report

```
f_ℓ = tr(P_ℓ C_ℓ P_ℓ) / tr(C_ℓ)          P_ℓ = projector onto D_ε(R_ℓ)
r_U = effective rank of W_U at 99% energy, as a fraction of d
```

and whether the massive-activation dimensions of Sun et al. fall inside `D_ε(W_U)`.

**Predictions.** `r_U` ∈ [0.6, 0.85] with CV_family ≤ 0.15 (**M**). `f_ℓ` rises through the middle third to 0.2–0.4 then drops below 0.05 at the last layer (**M**). Massive-activation dimensions lie in the dark subspace of `W_U` in every model that has them (**H**): a bias-like constant that reached the logits would corrupt them. If not universal: `f_ℓ` differs by more than 2× between tied-embedding (Gemma, Pythia-small) and untied families.

**Cheap computation enabled.** Width compression: a per-layer low-rank reparametrisation of the residual into `read ⊕ dark` lets the dark part be stored at lower precision or skipped in the KV path, the MLA argument applied to the whole stream. Feeds architecture design (PRISM's slot question in reverse: the model already partitions its stream; measure the partition rather than impose it).

### 3.3 Superposition density

**Measure.** For dictionary width m, count alive features (firing frequency > 10⁻⁶ on 10M tokens):

```
ρ_ℓ(m) = n_alive(m) / d
ρ_ℓ^∞   = ρ_ℓ(m*)   where m* is the first width with  Δρ/Δlog₂m < 0.05 ρ
```

Gemma Scope 2 provides m ∈ {16k, 64k, 256k, 1m} at every layer. For Pythia 70M–410M and GPT-2 small/medium, train TopK SAEs at m = 8d, 32d, 128d on four layers at 25/50/65/85% depth (matching Gemma Scope's sparse layer set), 500M tokens each. Geometry: pairwise cosines of decoder directions; nearest-neighbour |cos| against the Welch bound `√((m−d)/(d(m−1)))` for m unit vectors in ℝ^d, the lower bound an equiangular tight frame attains ([Papyan, Han & Donoho 2020](https://arxiv.org/abs/2008.08186)). Report the ratio `g = median NN |cos| / Welch`, with g = 1 meaning ETF-like packing and g ≫ 1 meaning clustered features as in [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/).

**Predictions.** Plateau exists: `ρ^∞` is reached by m = 64d in every model (**M**). `ρ^∞` at mid-depth is 20–60 features/dim and scales with width at exponent α where `n_alive ∝ d^α`, α ∈ [0.9, 1.2] (**M–L**): density is a function of depth fraction, not of width. g ∈ [1.5, 3] everywhere (**L**): features cluster, no ETF. If not universal: no plateau, counts grow with m indefinitely, and the quantity is a property of the SAE.

**Cheap computation enabled.** A known features-per-dimension schedule gives a width-for-capacity rule and the interference noise floor that sets the minimum bits per activation for quantisation. Feeds architecture design.

### 3.4 Attention entropy regimes

**Measure.** Fixed sequence length T = 512, Pile and C4 text, 2,000 sequences. For head (ℓ, h) at query position t ≥ 256:

```
H̃ = −Σ_i a_i log a_i / log t              ∈ [0, 1]
s  = a_0 (+ a_BOS)                         sink mass
π  = a_{t−1}                               previous-token mass
```

Per head: median and IQR of H̃, median s, median π, and the induction score of [Olsson et al.](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/) on repeated random tokens. Pool all heads across the panel; fit a Gaussian mixture on (H̃, s, π, induction), k chosen by BIC; name the components post hoc (expected: sharp copier/induction, previous-token, sink-dominated, diffuse mixer). Universality statistic: the vector of regime proportions per model, and the depth profile of each regime.

**Predictions.** k = 4 by BIC in every family (**M**). Sink-dominated heads are 30–50% of all heads and concentrate in the middle and late thirds (**H**, consistent with StreamingLLM and massive activations); sharp heads 15–25%; proportions agree within 0.1 absolute across families, CV ≤ 0.15 on the sink fraction (**M**). Entropy *values* within a regime are universal (sink regime median H̃ < 0.15) (**M**). If not universal: GPT-2's learned positions give a different sink structure from the RoPE families.

**Cheap computation enabled.** Per-head kernel selection: sink-dominated heads compute sink + local window (StreamingLLM per head); sharp heads use top-k sparse attention; diffuse heads use a low-rank or linear approximation. Expected FLOP saving on attention = Σ_regimes proportion × per-regime saving; at the predicted proportions this is 40–60% of attention FLOPs at T = 4k with no retraining.

### 3.5 Periodic / Fourier feature inventory

**Measure.** Quantities: integers 0–999 (single-token), days of week, months, years 1800–2100, letters a–z, hours 0–23. Residual at the quantity token, every layer, 1,000 contexts per quantity. For candidate period P, fit the mean-centred residual by least squares on `[cos(2πx/P), sin(2πx/P)]` and record `R²_P`; the null is `R²` under 1,000 permutations of x. A period is **present** at layer ℓ when `R²_P − R²_null > 0.05` with permutation p < 0.001. Also fit the full helix of [Kantamneni & Tegmark](https://arxiv.org/pdf/2502.00873) (linear + periods {2, 5, 10, 100}) and report its R² against a PCA baseline with the same number of components. Circular days and months follow [Engels et al.](https://arxiv.org/abs/2405.14860v3).

**Predictions.** Integers: {2, 5, 10, 100} plus linear present in every model ≥ 1B (**H**); 10 and 100 present at 70M–400M, 2 and 5 absent below 400M (**M**). Days P = 7 and months P = 12 present everywhere (**H**). Years: P = 10 and 100 present, P = 4 absent (**M**). Letters: no period, alphabetical order is linear at best (**L**). Hours: P = 12 present in English-heavy models, P = 24 absent (**L**). If not universal: the period set tracks tokenizer digit chunking.

**Cheap computation enabled.** A universal period set makes addition a phase rotation in each Fourier component, the Clock algorithm. EXP-4 (compiled arithmetic as rotation) takes the period set from here and builds the compiled module; EXP-5 supplies the inventory and the layers at which each period is readable.

## 4. Cross-cutting analysis: task statistics or architecture?

Three levers separate the two.

1. **Seeds.** Pythia-160M seeds 0–8 share data and architecture. Their spread is CV_seed. Anything with CV_family ≈ CV_seed is universal; anything with CV_family ≫ CV_seed is family-specific.
2. **Checkpoints.** Run every candidate on Pythia-160M and 1B at the 10 checkpoints. A constant present at step 0 or 1k is architectural. One that appears when loss crosses a value and then holds is learned. Record the step at which each candidate first enters its final ±10% band; compare to the loss curve.
3. **Training data.** OLMo 2 lets us compute token statistics from Dolma: digit n-gram frequencies, day/month frequencies, mean document length. Regress each candidate's value on the matching statistic across OLMo checkpoints. The repo's own logic-task models (3K–1.5M, design review §4.3) see no language; any candidate that takes the same value there is architectural.

Matched-size comparison across the six families is the main CV_family measurement. Report per candidate a 3-way label: architectural / learned-universal / family-specific.

## 5. Controls

- **Random initialisation**, same shape, for every panel model (instantiate the HF config, no weights). Gives the architectural baseline for 3.2 (dark fraction of random `W_U`), 3.4 (entropy of random attention ≈ 1), 3.5 (R² should equal null).
- **Pythia step 0 and step 1k** as the empirical early-training control; shuffled-data training is unavailable at these scales, so this stands in for it.
- **Shuffled-label probes** for 3.1: tuned lens trained on permuted targets must give c with no structure (median c ≈ 1, since only the final layer predicts anything).
- **Permutation nulls** for 3.5 as above; **shuffled-position sequences** for 3.4 (random token order destroys induction and previous-token structure; sink mass must survive, which separates sink from content heads).

## 6. Acceptance tests and known pitfalls

1. Tuned lens reaches ≤ 1.1× final-layer perplexity at the penultimate layer on held-out text, otherwise the lens is undertrained. Logit lens is not used for ℓ < 0.5 L: it is unreliable on early layers, which is why the tuned lens exists.
2. SAE density is reported as `ρ(m)` across all widths with the plateau criterion stated; a model with no plateau gets `ρ^∞ = NaN`, no value is imputed.
3. Dead-latent fraction of own-trained SAEs < 10%; reconstruction explains ≥ 80% of variance; otherwise retrain before counting.
4. Attention entropy is measured only at T = 512 and positions ≥ 256; a second run at T = 2048 on 200 sequences checks that regime assignment is unchanged for ≥ 90% of heads.
5. Null-space fraction is reported at ε ∈ {0.003, 0.01, 0.03}; a result that flips between tolerances is not reported as a constant.
6. Random-init control runs on every candidate before any panel number is quoted.
7. Every statistic carries a bootstrap 95% CI over prompts (n = 1,000 resamples).

Pitfalls recorded: tokenizer differences change which integers are single tokens (restrict to the intersection); IT models shift sink behaviour (report PT and IT separately); Gemma's embedding scaling by √d must be folded before SVD; tied embeddings make `W_U` and `W_E` one matrix, which is itself a confound for 3.2 and is tagged in the output.

## 7. Compute and storage

Forward passes: 20 models × (200k tokens covariance + 2k × 512 attention + 16k probe prompts + 2k lens-eval prompts) ≈ 1–3 GPU-hours per model at ≤ 4B, 6 for OLMo-7B: ≈ 50 GPU-h. Tuned lenses: 10M tokens each, 0.5–3 GPU-h: ≈ 35 GPU-h. Own SAEs: 5 models × 4 layers × 3 widths = 60 SAEs × 500M tokens ≈ 2 GPU-h each: 120 GPU-h. Checkpoints and seeds (19 extra small models, no SAEs): 20 GPU-h. Random-init controls: 10 GPU-h. **Total ≈ 240 GPU-h** on one 48 GB card, about 10 days wall-clock.

Storage: per-layer covariances only (d² × 4 B × L; 1.4 GB for Gemma-4B, 0.1 GB for Pythia-160M) ≈ 15 GB panel-wide; probe-prompt residuals in fp16 (6 quantities × 1k items × L × d) ≈ 2.6 GB for the 4B models, ≈ 40 GB panel-wide; attention summaries per head ≈ 1 GB; SAE weights ≈ 120 GB; lenses ≈ 5 GB. **≈ 200 GB total.** No full activation dumps.

## 8. Decision rules

| Candidate | Magic number if | Feeds |
| --- | --- | --- |
| 3.1 commitment depth | natural-text median c has CV_family ≤ 0.15 and the task ordering holds in every family | early-exit / waste-mapping programme; a per-task exit table is the deliverable |
| 3.2 null space | `f_ℓ` mid-depth CV ≤ 0.15 and massive-activation dims sit in `D_ε(W_U)` in every model that has them | architecture design: read/dark split of the residual; PRISM post-mortem |
| 3.3 superposition | plateau exists in every model and α ∈ [0.9, 1.2] | architecture design: width-for-capacity rule and quantisation floor |
| 3.4 entropy regimes | k = 4 in all families, sink fraction CV ≤ 0.15 | per-head kernel selection prototype, first on Pythia-1B |
| 3.5 periods | {2, 5, 10, 100} present in every model ≥ 1B and days/months periods everywhere | EXP-4 compiled arithmetic as rotation |

A candidate that fails its CV test but passes within one family is **dropped from the universal list** and noted as family-specific. A candidate that passes CV but matches the random-init control is **architectural**: still exploitable, but it tells us nothing about what training rediscovers. Fewer than two learned-universal constants out of five kills the premise that this is a productive search; the report then says so.

## 9. Code modules and interfaces

New package `src/constants_probe/`, torch-dependent, separate from `latent_logic` (which stays dependency-free in its substrate). HF Transformers with forward hooks; no TransformerLens dependency, so that every panel family loads the same way.

```
src/constants_probe/
  panel.py         PANEL: list[ModelSpec]; load(spec, random_init=False) -> (model, tok)
  cache.py         ResidualStats.update(h: Tensor[L, T, d]); .cov(ℓ) -> Tensor[d, d]
                   run_hooks(model, tok, texts, sites) -> Iterator[Activations]
  lens.py          train_tuned_lens(model, tok, tokens, out_dir) -> TunedLens
                   commitment_depth(model, lens, prompts, kl_tau=0.1) -> list[CommitRow]
  nullspace.py     dark_subspace(W: Tensor, eps: float) -> Tensor[d, k]
                   downstream_reads(model, ℓ) -> Tensor
                   dark_fraction(cov: Tensor, P: Tensor) -> float
  superposition.py train_sae(acts, m, k, steps) -> SAE
                   density_curve(saes: dict[int, SAE], tokens) -> list[DensityRow]
                   frame_geometry(W_dec) -> GeometryRow   # NN |cos|, Welch ratio
  entropy.py       head_stats(model, tok, texts, T=512, t_min=256) -> Tensor[L, H, 4]
                   fit_regimes(stats_all_models, k_max=6) -> Regimes   # GMM + BIC
  periodic.py      collect(model, tok, quantity: Quantity) -> Tensor[n, L, d]
                   period_scan(acts, x, periods, n_perm=1000) -> list[PeriodRow]
                   fit_helix(acts, x, periods) -> HelixRow
  universality.py  cv_family(rows), cv_seed(rows), label(rows) -> "arch"|"learned"|"family"
  controls.py      random_init(spec), shuffle_labels(prompts), shuffle_positions(texts)
  schema.py        Row dataclass + validate(row)
  cli.py           python -m constants_probe run --candidate {1..5} --models ... --out runs/exp5/
```

Output: one JSONL row per model × candidate × measurement, appended to `runs/exp5/<model>/rows.jsonl`:

```json
{"model": "EleutherAI/pythia-1b-deduped", "family": "pythia", "params": 1.0e9,
 "d_model": 2048, "n_layers": 16, "n_heads": 8, "seed": 0, "checkpoint": "step143000",
 "tied_embeddings": false, "random_init": false,
 "candidate": "entropy_regimes", "measurement": "sink_fraction",
 "value": 0.41, "ci_low": 0.38, "ci_high": 0.44, "n": 128,
 "conditions": {"T": 512, "t_min": 256, "corpus": "pile_val"},
 "layer": null, "code_version": "<git sha>", "ts": "2026-11-02T10:00:00Z"}
```

`layer` is an integer for per-layer rows and `null` for model-level rows. Every row validates against `schema.py` before it is written; `universality.py` reads only this format. Tests: schema round-trip, dark_subspace on a synthetic rank-deficient matrix, period_scan recovering a planted P = 7 circle at p < 0.001, GMM recovering 3 planted regimes.

## 10. Sources

- [Fast inverse square root, analytical approach (Moroz et al. 2016)](https://www.arxiv.org/pdf/1603.04483)
- [YaRN: Efficient Context Window Extension](https://arxiv.org/pdf/2309.00071)
- [Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/pdf/2309.17453)
- [Massive Activations in Large Language Models](https://arxiv.org/pdf/2402.17762)
- [SmoothQuant](https://arxiv.org/pdf/2211.10438)
- [DeepSeek-V2 (Multi-head Latent Attention)](https://arxiv.org/pdf/2405.04434)
- [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/pdf/2211.17192)
- [Eliciting Latent Predictions with the Tuned Lens](https://arxiv.org/abs/2303.08112v4)
- [Reasoning Theater: Disentangling Model Beliefs from Chain-of-Thought](https://arxiv.org/pdf/2603.05488)
- [The Detection–Extraction Gap (Wang & Zhu 2026)](https://www.emergentmind.com/papers/2604.06613)
- [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/)
- [Prevalence of Neural Collapse (Papyan, Han & Donoho 2020)](https://arxiv.org/abs/2008.08186)
- [Gemma Scope 2, 4B release card](https://huggingface.co/google/gemma-scope-2-4b-it)
- [Not All Language Model Features Are Linear](https://arxiv.org/abs/2405.14860v3)
- [Language Models Use Trigonometry to Do Addition](https://arxiv.org/pdf/2502.00873)
- [Universal Neurons in GPT2 Language Models](https://arxiv.org/pdf/2401.12181)
- [PolyPythias: fifty pre-training runs](https://arxiv.org/pdf/2503.09543)
- [2 OLMo 2 Furious](https://arxiv.org/abs/2501.00656v3)
- [In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/)

Verified by search this session: all of the above except the induction-heads URL and the EleutherAI Pythia SAE repository names, which are from memory (**M**). Wang & Zhu's method is black-box (API-level truncation), so the layer-level numbers in §3.1 are new measurements, not replications.
