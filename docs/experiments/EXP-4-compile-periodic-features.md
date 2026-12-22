# EXP-4 — Compiling periodic number features into closed-form arithmetic

Status: design, 2026-10-24. Workstream C-a (circuit → closed form) from `programme brief` §2.3. Per `design review spec` M7 this is the frontier-side programme and lives in its own package (`src/compile_probe/`), separate from the SAFER/latent-logic substrate. It shares nothing with that code except the reporting conventions.

## 1. Question and why it matters

**Can the helical number representation in small open LLMs be exploited to compile addition as a rotation — a closed form plus a small learned corrector — and does the compiled route let the model skip layers with measurable FLOP and latency savings?**

The programme thesis is that training discovers algorithms and inference re-executes them expensively, every token, through many layers of approximate computation. If that is true, there must exist cases where a known closed form, inserted at the right point, reproduces the model's output and makes the downstream layers redundant. Addition on the number helix is the cleanest available case: the representation is known and low-dimensional (Kantamneni & Tegmark 2025), the algorithm is known ("Clock": rotate helix(a) by b, read out), the exact Fourier version has already been replaced by closed forms in a grokked toy model at a 3% loss cost (Nanda et al. 2023), and there is a competing account (Nikankin et al. 2025, bag of heuristics) that predicts the closed form will fall short. The Quake fast-inverse-square-root pattern is the template: a cheap analytic approximation that exploits structure already in the representation, plus one correction step.

The review's constraint is binding: **in-place replacement counts as zero savings**. A result only counts if computation is actually skipped and the skip is measured.

## 2. Hypotheses, predictions, kill criteria

All agreement figures are against the *original model's own top-1 answer* (including its errors), on a,b ∈ [0,99], a+b ≤ 199. "Right layer" means the fusion layer ℓ* defined in §4(ii).

**H-a. Closed form alone.** A per-period helix fit (9 basis functions: `[n, cos(2πn/T), sin(2πn/T)]` for T ∈ {2, 5, 10, 100}, fitted on PCA-reduced residuals) plus angle-addition rotation, written into the residual stream at ℓ* with the remaining layers running normally, reproduces the model's answer with **≥ 95% top-1 agreement**. Measurement: agreement, and KL(model ‖ patched) at the answer position. Kill: < 85% agreement on the model's best-tokenised prompt template.

**H-b. Closed form + corrector.** Adding a low-rank corrector with ≤ 1% of the parameters it replaces (and ≤ 0.5 M absolute) raises agreement to **≥ 99%** and brings **KL ≤ 0.01 nats**. Kill: a corrector-only module at the same parameter count (§5, control 2) matches it within 1 pt — then the closed form is doing nothing.

**H-c. Bypass saves compute.** Writing the compiled module's output straight to the unembedding and skipping all layers after ℓ* at the answer position(s) gives **≥ 30% reduction in analytic FLOPs** for the answer-position forward pass and **≥ 10% reduction in end-to-end wall-clock** on arithmetic prompts at batch 1, at **≤ 1 pt accuracy cost** against ground truth. Kill: wall-clock saving < 5% after kernel warm-up, or accuracy cost > 3 pts.

**H-d. Generalises to other circular features.** The same recipe on days-of-week (mod 7) and months (mod 12) — "Three days after Tuesday is" — gives ≥ 90% agreement with the closed form and ≥ 97% with corrector. Kill: < 75% with corrector.

**H-e. Null on multiplication.** A helix-rotation module for two-digit × two-digit multiplication achieves **< 40% agreement** alone and **< 70%** with the matched corrector. This bounds where compilation works: the helix is a representation, and only operations that are rotations on it compile. Kill of the *null*: ≥ 85% agreement with corrector, which would mean the bag-of-heuristics account is wrong for small models and the compile frontier is wider than predicted.

## 3. Models and order

| Order | Model | Layers / d | Why here | Needs |
| --- | --- | --- | --- | --- |
| 1 | Pythia-410M | 24 / 1024 | Same tokeniser family as Pythia-6.9B where the helix is confirmed; numbers 0–199 are mostly single tokens; cheapest pipeline shakedown | HF weights, TransformerLens |
| 2 | Gemma-3-1B | 26 / 1152 | Main model: Gemma Scope 2 ships SAEs, transcoders and cross-layer transcoders for every layer; attribution graphs possible | weights, NNsight or TL, Gemma Scope 2 transcoders, circuit-tracer |
| 3 | Gemma-3-270M | 18 / 640 | Smallest model with transcoders; tests whether the helix exists below 1B | as above |
| 4 | Llama-3.2-1B | 16 / 2048 | Closest relative of Llama-3.1-8B (helix fit weaker there, gated MLPs); numbers ≤ 999 are single tokens, so the answer is one token and the bypass is cleanest | weights, TL |
| 5 | Pythia-1.4B | 24 / 2048 | Scale step within one family | weights, TL |

Two caveats fixed up front. **Gemma splits digits into separate tokens**, so "47" is two tokens and the helix must be fitted at the last digit position after layer-0 attention has combined them; answers are also multi-token, so the bypass must emit every answer digit before handing control back. **Entry criterion:** a model enters H-c only if its own accuracy on the 10,000-prompt a+b set is ≥ 70%; below that it is used for H-a/H-b (representation and agreement) only. Pythia-410M is expected to fail the entry criterion; that is fine, it is the pipeline test.

Tooling: TransformerLens for Pythia and Llama hooks; NNsight for Gemma-3 (TL support lags on new architectures); `circuit-tracer` with the Gemma Scope 2 transcoders for attribution graphs on Gemma models, used for *hypothesis generation only*. Every causal claim is made by intervening on the original model, never on a replacement model (the transformer-circuits faithfulness toy model shows a transcoder can match outputs via a mechanism the model does not have).

## 4. Method

### (i) Locate the helix

For each model, layer ℓ and number n ∈ [0, 360], record the residual stream at the number's last token in a neutral template ("The number n"). PCA to 100 dims. Fit `h_ℓ(n) ≈ C · B(n)` by least squares, where `B(n) ∈ ℝ⁹`, for every subset of periods from {2, 5, 10, 100} (k = 1…4). Goodness of fit: R² on a held-out third of n, compared against two baselines at matched parameter count — a linear fit `h ≈ c₀ + c₁n` and a PCA-k reconstruction. Report the per-layer R² curve and the layer at which the helix first beats PCA-k by ≥ 0.1 R². Causal check: patch `C·B(n')` for n' ≠ n into the residual at that layer and measure whether the model's downstream behaviour tracks n' (logit of n'+b in an addition prompt). A helix is "located" when the causal patch moves the top-1 answer to n'+b in ≥ 80% of cases.

### (ii) Find the fusion layer ℓ* and the circuit

Run a,b ∈ [0,99] through the model. At each layer, fit `helix(a+b)` to the last-token residual. ℓ* is the first layer where the a+b helix fit R² exceeds 0.8 of its maximum **and** a linear probe for a+b trained at that layer transfers to held-out (a,b) at ≥ 95%. Activation patching (clean/corrupt pairs differing in b) over heads and MLPs identifies the components upstream of ℓ*; report the smallest set recovering 80% of the logit-difference effect (Kantamneni & Tegmark needed 20 heads for 83.9% on GPT-J). The circuit set is recorded; it is not what gets replaced. What gets skipped is **everything after ℓ***.

### (iii) The compiled module

```
decode:   θ_T(a), θ_T(b)  from residuals via pseudo-inverse of C, per period T
rotate:   θ_T(a+b) = θ_T(a) + θ_T(b)  (mod 2π);  linear term a+b = a + b
encode:   ĥ = C · B(a+b)
readout:  logit_n = Σ_T w_T cos(2π(a+b − n)/T) + w_lin·(a+b − n)² + β   (bypass mode)
correct:  ĥ += U·σ(V·[h_ℓ*; ĥ])   with U ∈ ℝ^{d×r}, V ∈ ℝ^{r×2d}, r ≤ 64
```

The rotation is angle addition: `cos(θ_a+θ_b) = cos θ_a cos θ_b − sin θ_a sin θ_b`, four multiplies and two adds per period. The closed-form part has 9 × d (basis) + 5 (readout) parameters and does zero learning. The corrector is trained on `(h_ℓ*, ĥ) → h_ℓ*_true` MSE in in-place mode and on KL to the original logits in bypass mode, on 8,000 training pairs, 2,000 held out. Corrector budget per model is logged against the parameter count of the skipped layers (Gemma-3-1B: 13 layers ≈ 500 M → cap 0.5 M).

### (iv) Insertion modes

1. **In-place patch.** Write ĥ into the residual at ℓ*, run layers ℓ*+1…L. Tests H-a/H-b. Savings: zero by rule.
2. **Bypass.** Compute logits from the closed-form readout (+ corrector), skip layers ℓ*+1…L at the answer position. For multi-digit-token models, iterate over answer digits with the compiled route providing each digit's logits; KV cache entries for skipped layers are left empty and later tokens fall back to the full model.
3. **Gated early exit.** A linear probe on `h_ℓ*` (trained on 50/50 arithmetic vs The Pile prompts) decides "arithmetic" at threshold τ_g; the compiled readout's top-1/top-2 margin must exceed τ_m. Both pass → bypass; else full model. τ_g, τ_m tuned on validation for ≤ 1 pt accuracy cost. The gate's cost is counted in the FLOP total.

### (v) The causal judge

- **Interchange fidelity.** For prompt (a,b), substitute the module's input decoded from (a',b'). Prediction: the model outputs a'+b'. Report ≥ 95% as pass. This is the test that the module reads the representation rather than the token ids.
- **KL on the original model** at the answer position, both modes.
- **Held-out ranges.** Fit and train on a+b ≤ 149; test on 150–199. Also test a ∈ [100, 299] where single-token coverage allows.
- **Held-out templates.** Fit on `"a+b="`; test on `"a + b ="`, `"What is a plus b? Answer:"`, and word-form numbers for a,b ≤ 20. The helix should transfer; a token-id lookup will not.
- **Off-target loss.** Cross-entropy on 1 M tokens of a fixed Pile slice with the gated route enabled. Pass: increase ≤ 0.002 nats and false-exit rate ≤ 0.1%.

### (vi) Compute accounting

FLOPs are counted analytically per layer (attention: `4·n·d² + 2·n²·d` per token at context length n; MLP: `2·3·d·d_ff` for gated MLPs) and summed over the layers actually executed at each position, plus the module's own cost (decode, rotate, readout, corrector, gate). Wall-clock: bf16, batch 1 and batch 32, 500 warm-up prompts, median of 2,000 timed prompts, CUDA events, on one fixed reference GPU (record the model: target is a single RTX 4090 or A100-40GB). Report both the per-answer-token saving and the end-to-end prompt saving; the prompt tokens run in full and dilute the figure, and that dilution is part of the honest result. **In-place replacement is recorded as 0% saving regardless of its measured time.**

## 5. Controls

1. **Random-rotation module.** Same architecture, periods drawn from {3, 7, 11, 37}. Expected agreement near the model's marginal answer frequency. If it matches H-a, the fit is not reading periodic structure.
2. **Corrector-only.** Low-rank MLP from `h_ℓ*` to logits at the same parameter count, no closed form. If it matches H-b, the rotation is decorative.
3. **Matched-size distillation.** A tiny MLP from the two operand token embeddings to logits, parameters matched to module + corrector, trained on the model's outputs. Expected: matches on the training template, fails held-out templates and interchange fidelity because it never reads the residual stream. This separates "the task is easy" from "the circuit was compiled".
4. **8-bit quantisation.** Same wall-clock protocol on the int8 model. The compiled route must deliver its saving on top of quantisation, and the report shows both.
5. **Mean ablation.** Replace layers ℓ*+1…L output with their mean over the arithmetic set. Shows how much of the answer is already present at ℓ* with no module at all; the compiled module must beat this by ≥ 20 pts agreement or the layers were not doing arithmetic.

## 6. Acceptance tests

1. Helix fit on Pythia-410M layer 0–3 beats PCA-9 by ≥ 0.1 R² on held-out n (replicates the published representation at small scale).
2. Causal patch of `C·B(n')` moves top-1 in ≥ 80% of cases at the located layer.
3. Random-rotation control ≤ 20% agreement.
4. Analytic FLOP count for the full model within 5% of `fvcore`/`torch.utils.flop_counter` measurement.
5. Timed full-model latency stable to ±3% across three runs.
6. Corrector parameter count ≤ cap, asserted in code.
7. Interchange fidelity of the distillation control < 50% (confirms the judge separates the two).

## 7. Compute estimate

Per model (1B class, one GPU): activation caching for 10 k prompts × all layers ≈ 0.3 h; helix fits CPU; patching sweep over heads and MLPs with 2,000 pairs ≈ 3 h; corrector training × 3 seeds × 2 modes ≈ 1 h; judge suite and templates ≈ 1 h; timing ≈ 1 h; controls ≈ 3 h. **≈ 10 GPU-hours per 1B model, 4 for 270M/410M, 15 for 1.4B; ≈ 50 GPU-hours for the five models, 3 seeds.**

At 12B–27B: Gemma-3-27B needs 54 GB in bf16, so an 80 GB GPU or 2-GPU sharding; the patching sweep grows with layers × heads (62 × 32 for 27B) to ≈ 40 h; Gemma Scope 2 has no cross-layer transcoders above 1B, so attribution graphs are per-layer only; and the bypass saving fraction (L − ℓ*)/L is the quantity to watch, since a model that finishes addition at 30% depth saves more by skipping than one that finishes at 70%. Nothing else changes.

## 8. Decision rules

- **Promote C-a to a programme:** H-a, H-b and H-c all pass on at least two model families, interchange fidelity ≥ 95%, held-out templates transfer, and the distillation control fails the judge. Then C-a has shown a universal structure can be compiled and the skip is real; next step is induction heads and greater-than, then 12B.
- **Narrow to a toy result:** H-a/H-b pass but H-c fails (ℓ* is too late for the skip to matter, or gate overhead eats the saving), or the saving vanishes against the int8 baseline. The result is then "closed forms reproduce LLM arithmetic", which is interesting interpretability and no compiler.
- **Kill:** H-a fails on every model with ≥ 70% base accuracy, or corrector-only matches closed-form + corrector everywhere. The helix is then a representation the model reads with heuristics, not an algorithm it executes, and the compile thesis has no clean case.
- **On "LLM magic numbers".** The broader idea is that universal structures — the number helix, RoPE geometry, attention sinks, circular calendar features — are where compile-able computation lives because they are low-dimensional and shared across models. H-d passing alongside H-a is the evidence for it; H-e passing (the null) says the set is narrow: operations that are *group actions on the structure* compile, and everything else is a bag of heuristics. Either outcome fixes the boundary.

## 9. Code modules and interfaces

Package `src/compile_probe/` (depends on torch, transformers, transformer_lens, nnsight; separate extra `compile`).

```
compile_probe/
  models.py      load(model_id, backend) -> HookedModel   # TL or NNsight behind one interface
                 HookedModel.resid(prompts, layer, pos) -> Tensor[N, d]
                 HookedModel.run_with_patch(prompts, layer, pos, value) -> Logits
                 HookedModel.run_to_layer(prompts, layer) -> Tensor[N, d]
  prompts.py     addition_set(lo, hi, template, tok) -> list[Record]
                 calendar_set(kind: "day"|"month", template) -> list[Record]
                 mult_set(lo, hi, template) -> list[Record]
                 # Record = {"id","task","input","target","meta"}; meta has a, b, answer_token_ids, template
  helix.py       basis(n, periods) -> Tensor[9]
                 fit(H, n, periods, pca_dim=100) -> HelixFit(C, pca, r2, periods)
                 HelixFit.encode(n) -> Tensor[d];  HelixFit.decode(h) -> dict[T, theta]
                 layer_sweep(model, n_range, template) -> DataFrame[layer, k, r2, r2_linear, r2_pca]
  locate.py      fusion_layer(model, records, fit) -> int
                 patch_sweep(model, pairs, metric="logit_diff") -> DataFrame[component, effect]
  module.py      class CompiledAdder(nn.Module):
                   __init__(fit_a, fit_b, fit_sum, periods, d, mode: "inplace"|"bypass")
                   forward(h_lstar) -> Tensor   # residual (inplace) or logits (bypass)
                 class RandomRotation(CompiledAdder)   # control 1
  corrector.py   class LowRankCorrector(nn.Module): __init__(d, r, out_dim, cap_params)
                 train_corrector(module, corr, train, val, loss: "mse"|"kl", seed) -> Metrics
  insert.py      run_inplace(model, module, records) -> Logits
                 run_bypass(model, module, records) -> Logits
                 run_gated(model, module, gate, tau_g, tau_m, records) -> (Logits, exits: Bool[N])
  judge.py       agreement(logits_a, logits_b) -> float
                 kl(logits_ref, logits_new) -> float
                 interchange(model, module, records, swap_fn) -> float
                 offtarget_loss(model, gate, module, corpus_path) -> (ce, false_exit_rate)
  flops.py       analytic(model_cfg, layers_executed, n_ctx) -> int
                 measured(model, records, batch, warmup=500, n=2000) -> LatencyStats
                 # asserts inplace mode reports saving == 0.0
  controls.py    corrector_only(...), distill_tiny(...), int8_baseline(...), mean_ablation(...)
  run.py         main(config.yaml) -> runs/<hash>/metrics.jsonl
```

Config per run as YAML: `model, backend, periods, template_train, templates_test, range_train, range_test, mode, corrector_rank, seed, gpu`. Run id = hash(config + seed). Every metrics row carries `mode` and `saving_counted` so in-place rows cannot be mistaken for savings in aggregation.

## 10. Sources

- Kantamneni & Tegmark 2025, Language Models Use Trigonometry to Do Addition — https://arxiv.org/abs/2502.00873 (T = [2,5,10,100]; 9 basis functions; GPT-J, Pythia-6.9B, Llama-3.1-8B; 20 heads → 83.9%; MLPs 14–18 build a+b)
- Nikankin et al. 2025, Arithmetic Without Algorithms — https://arxiv.org/abs/2410.21272 (≈200 neurons/layer, faithfulness 0.96, four operators, Llama3-8B)
- Nanda et al. 2023, Progress measures for grokking — https://arxiv.org/abs/2301.05217 (P = 113; 433/512 neurons replaced by polynomials, loss 2.41e-7 → 2.48e-7)
- Zhou et al. 2024, Pre-trained LLMs Use Fourier Features to Compute Addition — https://arxiv.org/abs/2406.03445
- Engels et al. 2024, Not All Language Model Features Are Linear — https://arxiv.org/abs/2405.14860
- Gemma Scope 2 announcement — https://www.lesswrong.com/posts/YQro5LyYjDzZrBCdb/announcing-gemma-scope-2 (270M–27B; SAEs and transcoders every layer; CLTs on 270M and 1B only)
- Transformer Circuits, faithfulness toy model — https://transformer-circuits.pub/2025/faithfulness-toy-model/index.html
- Anthropic / Decode, open-source circuit tracing — https://www.anthropic.com/research/open-source-circuit-tracing
- LayerSkip, Elhoushi et al. 2024 — https://arxiv.org/abs/2404.16710
- Mixture-of-Depths, Raposo et al. 2024 — https://arxiv.org/abs/2404.02258
- Hanna et al. 2024, Have Faith in Faithfulness — https://arxiv.org/abs/2403.17806
