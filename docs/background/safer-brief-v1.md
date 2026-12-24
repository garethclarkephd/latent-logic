# SAFER: Subversion Attention For Efficient Reasoning

## Origin

This brief distils insights from an extended conversation about grammar design for neural network generalisation experiments. The conversation began with MiniLang (training small neural language models on synthetic grammars to study compositional generalisation vs memorisation) and evolved toward a more fundamental question about reasoning architecture design. The key pivot was recognising that syntactic agreement tracking — the dominant paradigm in the compositional generalisation literature — is pattern completion, not reasoning, and that an efficient reasoning system needs architectural and training innovations beyond what the current literature tests.

## The goal

Build energy-efficient reasoning models by reducing parameter counts by orders of magnitude.

1. Efficient reasoning models → reduce compute in training and inference
2. Reduce compute → reduce parameter count by orders of magnitude
3. Reduce parameters → redesign the reasoning mechanism of transformer architectures
4. Redesign reasoning → redesign the neural network operations available to the architecture
5. Redesign operations → find optimal training data design to teach reasoning from minimal examples

The output is not papers. The output is a working efficient reasoning system.

## The core architectural insight: Subversion Attention

### The problem with standard attention

Standard transformer attention is additive. Query finds relevant Keys, retrieves Values, adds them to the residual stream via weighted sum with positive weights (softmax). Every layer accumulates. The architecture has no native operation for negation, contradiction, suppression, or reversal.

This means reasoning capabilities that require negation — modus tollens, contradiction detection, consistency checking, reductio ad absurdum — must be approximated by building NOT out of many layers of additive composition. This is analogous to building NOT gates from NAND gates: functionally complete, but wasteful. Peirce (1880) and Sheffer (1913) showed NAND alone is universal; VLSI history shows that universality doesn't imply efficiency. Current transformers may need billions of parameters partly because they're building negation from accumulation.

### The proposed mechanism

Add a subversion operation to the attention mechanism. One possible formulation:

**Standard head** (what to accumulate):
```
output_pos = Σ α_i · V_i          where α = softmax(QK^T / √d)
```

**Subversion head** (what to suppress/negate/contradict):
```
output_neg = Σ β_i · S(V_i)       where β = softmax(QK_sub^T / √d)
```

**Combined residual update**:
```
h += output_pos - output_neg
```

Where S(·) is a learned transformation that maps a value representation to its "subversion" — not literally logical negation, but a learned representation of structured violation. K_sub is a separate key space where high attention means "this content contradicts or subverts the query."

This is one formulation. The design space is open — S(·) could operate on values, on attention weights, on relational representations, or on something else entirely. The key constraint is that the architecture gains a native operation for structured violation of expectation.

### Why "subversion" rather than "inversion"

Inversion implies a clean mathematical operation. The phenomena that reasoning must handle are more structured:

- **Logical fallacies**: surface form nearly identical to valid inference; invalidity is a structural property (which slot maps to which) invisible to pattern completion
- **Sarcasm**: literal semantic content is positive, intended meaning is opposite, detection requires computing the literal meaning first then recognising contextual inversion cues
- **Jokes/comedy** (incongruity theory): setup establishes a frame, punchline substitutes a different frame that the same words support — humour lives in the superposition of two frames
- **Paradoxes**: output contradicts the input that produced it — a fixed-point violation that autoregressive architectures literally cannot represent (the computation graph is a DAG, self-reference creates a cycle)

All four share a computational requirement: **maintain two representations simultaneously (expected/literal and actual/subverted) and compute the structured relationship between them**. Standard transformers must use different layers or heads to implicitly maintain both, which is costly in parameters. A native subversion channel provides an architectural shortcut.

### Relationship to existing work

Differential attention (Ye et al. 2024, Microsoft) computes attention as the difference of two softmax maps, but addresses *where* to attend, not *what the retrieved content means*. The subversion mechanism differs in that it operates on value content, learning to produce representations whose subtraction from the residual stream encodes contradiction, negation, or structured expectation violation. The relationship between these approaches — and whether they can be unified — is an open question.

### The parameter efficiency hypothesis

If standard transformers need to implicitly learn negation and consistency checking through many layers of additive residual computation, then adding a native subversion operation could dramatically reduce the depth (and therefore parameters) needed for reasoning. The testable hypothesis: **a transformer with subversion heads achieves equivalent reasoning performance to a standard transformer many times its size, because it doesn't waste capacity approximating an operation it could do natively.**

## Training data design

### Semantic grounding

Teach what logical connectives *do*. The task is function evaluation, not language modelling.

Training data: truth table instances for each connective, compositionally generated. The grammar for propositional logic is tiny:

```
φ → Atom
φ → ¬φ
φ → φ ∧ φ
φ → φ ∨ φ
φ → φ → φ
φ → (φ)
Atom → p | q | r
```

Seven production rules. Three atoms gives enough for all two-premise inference patterns. Since NAND alone is functionally complete, this could be reduced to three rules. The space of formulas up to moderate depth with 3 atoms is finite and enumerable.

### Logical inference

Teach which inference patterns preserve truth. Training data: (premise₁, premise₂, conclusion, valid/invalid).

All valid propositional inference rules fit on one page: modus ponens, modus tollens, hypothetical syllogism, disjunctive syllogism, constructive dilemma, conjunction, simplification, addition, resolution (~10-12 rules). The fallacies that shadow each valid rule are similarly enumerable.

The critical design property: **valid and invalid inferences must have nearly identical surface form**. Modus ponens and affirming the consequent differ only in which variable occupies which slot. A model that learns to distinguish them must have learned the directionality of the conditional — a relational property — not a surface pattern.

### Subversion detection

Teach the model to identify when logical or communicative structure is violated and *how*. This is where the subversion mechanism earns its keep: the model must maintain the expected (valid) interpretation and the actual (violated) interpretation simultaneously, and represent the difference.

### Open question: staging

Whether these aspects of training should be staged sequentially, interleaved, or presented simultaneously is an open design question. The staging itself may be a key variable — the optimal curriculum for reasoning may differ from the optimal curriculum for language modelling.

## The minimum grammar question

What is the minimum grammar such that:
1. Reasoning derived from it can distinguish valid from invalid inference?
2. The grammar is rich enough that surface-pattern shortcuts reliably produce wrong answers (forcing genuine semantic computation)?
3. The space is enumerable enough for precise experimental control at small parameter counts?
4. Findings about training data design transfer to larger-scale reasoning systems?

Propositional logic is a strong candidate for the starting point. Extension paths include predicate logic (variable binding), modal logic (necessity/possibility), and natural language inference (pragmatics, implicature, sarcasm) — but the order and necessity of these extensions is open.

## The NAND analogy, expanded

Current transformers build NOT from AND (many layers of additive composition approximating negation). VLSI history shows this is functionally complete but architecturally wasteful. SAFER proposes adding a native NOT-like operation (subversion) to reduce the parameter cost of reasoning.

But the analogy goes further. In chip design, moving from NAND-only to a richer gate library (AND, OR, NOT, XOR, MUX) enabled dramatic efficiency gains. The question for SAFER is: **is subversion the only missing primitive, or are there other operations that reasoning requires and that current transformers must expensively approximate?** Candidates might include: comparison (is X > Y?), binding (X fills role R), scope (X operates over Y), and sequencing (X before Y, causally).

## Background context

### MiniLang (existing project, potential test harness)

MiniLang trains small neural language models (Transformers vs LSTMs, 3K-107K parameters) on synthetic corpora generated from a formal grammar, then tests generalisation to held-out sentences. The experimental framework provides controlled grammar for exhaustive enumeration, six corpus construction strategies (set_cover, compound_cover, uniform_grammar, zipf_anchored, variation_sets, mdl_optimal), multiple training objectives (cross-entropy, MDL, Grokfast), and direct architecture comparison at matched parameter counts.

Phase 1 results (48 runs on a simple SVO grammar): universal memorisation regardless of corpus strategy, 0-6% novel generation. A grammar extension (MiniLang v2) was designed with richer syntactic structure but is optimised for agreement diagnostics rather than reasoning.

### Key literature findings

- **Delétang et al. 2023 (ICLR)**: LSTMs occupy the counter-language level; Transformers fail some regular languages despite theoretical universal approximation. The expressivity-learnability gap is the central challenge.
- **Mueller et al. 2022**: Both architectures default to linear (non-hierarchical) rules when trained from scratch. Training conditions determine whether hierarchical generalisation emerges.
- **Ahuja et al. 2025 (TACL)**: Training objective matters as much as architecture. Language modelling provides stronger inductive bias for hierarchical generalisation than seq2seq.
- **Murty et al. 2023 (ACL)**: "Structural grokking" — hierarchical rules emerge only after 100K+ gradient steps, far beyond in-domain accuracy saturation.
- **BLISS (Lan et al. 2023)**: MDL-trained networks with a single hidden unit perfectly learn counter languages. MDL objective forces compression that discovers underlying rules.
- **Differential Attention (Ye et al. 2024)**: Computes attention as difference of two softmax maps. Related but distinct from subversion attention.

### Researcher context

Gareth Clarke, Head of Data Science & Analytics at InnoGlobal Research and Adjunct Assistant Professor at Trinity College Dublin (at the time of writing). PhD in multimodal nanomaterials for cancer theranostics. Currently focused on neural network interpretability, compositional generalisation, and topological/geometric visualisation approaches. Uses Claude Code CLI, VS Code, GitHub, Obsidian. Prefers peer-level collaborative interaction and concise, direct communication.

## Open questions

1. **Mechanism design**: What exactly does a Subversion head look like in implementation? How is S(·) parameterised? Does it operate on values, attention weights, or relational representations? Is K_sub a separate projection or derived from K? Is subversion the only missing primitive, or part of a richer operation set?

2. **Grammar design**: Should the logic grammar use symbolic tokens (p, q, ∧, →), natural language surface forms ("if p then q"), or both? How far beyond propositional logic do we need to go?

3. **Evaluation design**: How do you measure "reasoning" vs "pattern matching" in a controlled way? The fallacy-detection holdout is one approach. What others?

4. **Scale transfer**: The assumption that training data principles discovered at small parameter counts transfer to efficient reasoning systems at useful scale is load-bearing. What evidence would confirm or refute this?

5. **The "so what?" for safety**: SAFER's architecture has a built-in consistency checker as an architectural property, not a fine-tuning outcome. What are the implications and limitations of this?

6. **Relationship to existing reasoning approaches**: How does SAFER relate to chain-of-thought, tree-of-thought, and other prompting-based reasoning augmentations? Those are inference-time patches; SAFER proposes an architectural change. Are they complementary?
