# SAFER and MiniLang, revisited for latent reasoning

Latent reasoning changes SAFER more than it changes MiniLang. In a looped latent model, subversion becomes the consistency checker, the halting signal and the paradox detector at once. MiniLang's logic grammar becomes the place where we know the right answer for *how much computation* each problem needs.

Background: [SAFER brief v1](background/safer-brief-v1.md) · [MiniLang v2 grammar](background/minilang-v2-grammar.md)

## SAFER, reframed

### 1. Holding two representations fits latent space natively

The brief requires holding the expected or literal frame and the actual frame at once, then computing the relation between them. In token chain-of-thought a second frame costs a second stream of text; in latent space it costs a second vector. Subversion can operate *between* two parallel latent trajectories (a proposer stream and an expectation stream) with S(·) computing the structured violation. The single-head formulation stays as one arm.

### 2. SAFER is the internal verifier

A looped core needs an internal checker whose confidence drives halting. Contradiction detection is verification, so SAFER fills that slot. The consistency checker decides when the model has finished thinking, so it has a job in every inference.

### 3. Paradox becomes dynamics

A looped core iterates a map; iterated maps have fixed points, limit cycles and divergence.

- Consistent inputs should converge.
- A liar-style input should oscillate in a 2-cycle.
- Convergence is the halting criterion; cycle detection is how the model recognises a paradox.

Testable inside propositional logic: `x = ¬y ; y = x` has no fixed point, `x = ¬y ; y = ¬x` has two. The `fixedpoint` task generates these with exact labels and dynamics.

### 4. A second efficiency axis

With a looped core, compute per inference is the number of loop iterations. Prediction: with subversion, negation-heavy inferences (modus tollens, reductio) converge in fewer iterations than baseline, while modus ponens shows no difference. The `chain` task pairs MP and MT chains at identical proof depth for exactly this comparison.

## MiniLang, reframed

1. **Ground truth for compute.** `meta.min_steps` gives formula depth or proof length per item, so halting can be scored against the minimum required.
2. **Curriculum.** Coconut-style: train on verbalised proofs, then swap steps for latent iterations stage by stage, probing that each latent state still decodes to its proof step (the legibility contract).
3. **Negative control.** The MiniLang v2 agreement grammar: if SAFER is a reasoning primitive it should help on logic and do nothing for agreement. Pre-register this.
4. **Infrastructure carries over.** `variation_sets` → valid/fallacy minimal pairs (`pair_id`); `compound_cover` → CFQ-style compound splits; MDL objective → pressure toward compact latent proofs.

## Experiment

See [`configs/arms.yaml`](../configs/arms.yaml).

| Arm | Architecture | Isolates |
| --- | --- | --- |
| 1 | Fixed-depth transformer | Baseline |
| 2 | Looped core, learned halting | Recurrence and adaptive depth |
| 3 | Looped core + SAFER heads | Subversion within attention |
| 4 | Looped core + SAFER as halting verifier | Subversion as checker and compute governor |
| 5 | Looped core + differential attention | Where to attend vs what content means |

**Metrics:** accuracy on compound splits; correlation of iterations-to-halt with `min_steps`; iteration savings MT vs MP; convergence vs oscillation on fixed-point systems; parameter-scaling curves; decodability of latent states.

**The bet:** arm 4. If SAFER-as-verifier halts near minimum proof depth and oscillates on systems with no fixed point, it is a reasoning primitive and a compute governor in one operation.
