# MiniLang v2: a diagnostic grammar for small neural networks

**A bounded CFG with number agreement, PP attractors, object-extracted relative clauses, center-embedding to depth 2, passives, and NP coordination can maximally differentiate LSTMs from Transformers at 3K–107K parameters while remaining fully enumerable.** This matters because MiniLang v1's flat grammar (max depth 1, no number marking) produced universal memorisation but near-zero compositional generalisation — the grammar lacked the hierarchical structure needed to distinguish architectural learning biases. The extensions proposed here draw on a decade of targeted syntactic evaluation research (Linzen et al. 2016 through Ahuja et al. 2025) to create a minimal grammar that probes the exact failure modes each architecture exhibits. Every construction remains expressible in a depth-bounded CFG, preserving exhaustive enumerability at depth 0–1 and enabling principled sampling at depth 2.

---

## 1. The diagnostic battery: eight constructions, ranked by discriminative power

The compositional generalisation literature identifies eight syntactic constructions that reveal architecture-specific processing signatures. Not all are equally informative at small scale. The key insight from Delétang et al. (2023, ICLR), who trained over 20,000 models across the full Chomsky hierarchy,\[1\] is that **LSTMs empirically occupy the counter-language level** (solving a^n b^n perfectly) while **Transformers fail even some regular languages** (52% on parity check — chance) despite theoretical universal approximation (Yun et al. 2020).\[2\] This expressivity-learnability gap shapes every prediction below.

### Center-embedding with agreement (depth 1 and depth 2)

Center-embedding is the single most informative construction. It tests the ability to maintain multiple simultaneous agreement dependencies in nested structures. Lakretz et al. (2021, *Cognition*) showed that LSTMs develop exactly **two specialised "number units"** out of ~1,300 hidden units to track subject number.\[3\]\[4\]\[5\] At depth 1 (one embedding level), LSTMs correctly resolve the outer dependency at ~90%+ accuracy. At depth 2, they **fail below chance on the inner dependency** because both number units are already occupied by the outer dependency — a hard capacity bottleneck. Lakretz et al. (2022, COLING) found that Transformers show a different failure pattern: near-perfect on short-range embedded dependencies but **sharply dropping below chance** when just three words are added to the embedded dependency.\[6\]\[7\] Both architectures fail at depth 2, but for mechanistically distinct reasons — making this maximally diagnostic.

In a bounded CFG, center-embedding at depth *k* produces a finite language (formally regular). The construction "the cat that the dog that the bird sees chases runs" requires three NP–verb agreement pairs tracked simultaneously.\[8\] **Minimum grammar requirement**: subject-extracted relative clauses with number-marked nouns and verbs, bounded to depth 2 via indexed nonterminals.

### Long-distance agreement with PP attractors

This is the foundational diagnostic paradigm established by Linzen et al. (2016, TACL). In sentences like "the cat near the dogs chases," the intervening plural noun "dogs" acts as an attractor. Lakretz et al. (2019, NAACL) demonstrated that the LSTM's sparse 2-unit mechanism is specifically disrupted by attractors:\[9\]\[10\] ablating a single unit reduced performance by >10%, bringing accuracy to near-chance in difficult conditions. The degradation curve differs between architectures. For small LSTMs (50-dim hidden state, ~50K parameters — close to MiniLang's range), error rates climb from **~7% with 0 attractors to ~70% with 4 attractors** under a language modelling objective.\[11\] BERT-scale Transformers remain at **96–97% regardless of attractor count**,\[12\] but at small Transformer scales (3K–107K parameters), the advantage likely vanishes. Arehalli & Linzen (2024, *Open Mind*) showed the error profiles are architecture-specific: LSTMs simulate the human plural-attractor asymmetry but fail to reproduce PP-versus-RC structural distance effects.\[13\]\[14\]

**Minimum grammar requirement**: NP → NP PP with number-marked nouns creating singular/plural mismatches, expressible in a bounded CFG with PP depth ≤ 2.

### Object-extracted vs subject-extracted relative clauses

Object-extracted relative clauses ("the cat that the dog chases runs") create a crossed dependency where the RC-internal verb agrees with the RC-internal subject while the matrix verb agrees with the head noun. This is mechanistically harder than subject-extracted RCs ("the cat that chases the dog runs") because processing requires tracking two independent agreement controllers simultaneously. Marvin & Linzen (2018) found LSTM accuracy drops from **94% on simple agreement to 50% across object RCs** — essentially chance.\[15\]\[16\] Goldberg (2019) showed BERT achieves **85–89%** on the same constructions,\[17\] a **35+ percentage point advantage**.\[12\] Wilcox et al. (2018, 2019) demonstrated that LSTMs do learn filler-gap dependencies but the signal decays with distance. ORCs are expressible in a bounded CFG by encoding the gap position implicitly: the transitive verb in the RC appears without an overt object.

### Passivisation as a hierarchical rule test

Mueller et al. (2022, Findings of ACL) showed that Transformers trained from scratch on data compatible with both hierarchical and linear rules **overwhelmingly learn linear rules** for passivisation. LSTMs were more varied, with "inattentive LSTMs" achieving a median hierarchical score of **65.8%** — the highest of all architectures tested. Ahuja et al. (2025, TACL) found that only the **language modelling objective** consistently leads to hierarchical generalisation,\[18\] achieving 0.76 average accuracy across five tasks. Murty et al. (2023, ACL) discovered "structural grokking": Transformers can learn hierarchical rules, but only after **100K+ gradient steps** — far beyond the point where in-domain accuracy saturates at ~10K steps. This has direct implications for MiniLang: training duration becomes a critical experimental variable.

Passive voice requires auxiliary "is/are" + past participle + "by" phrase,\[19\] all expressible in a bounded CFG. The semantic role reversal (patient promoted to subject) is captured by distinct rule IDs without needing movement transformations.

### Coordination, garden paths, and cross-serial dependencies

NP coordination ("the cat and the dog chase") tests constituent structure understanding: coordinated singular NPs require plural agreement regardless of individual conjunct number.\[20\] This is learnable from surface statistics (the conjunction "and" always precedes a plural verb) but the question is whether models learn the structural rule or a proximity heuristic. Garden-path constructions primarily test processing strategy rather than architectural capacity and are less diagnostic at small scale. **Cross-serial dependencies are excluded** from the battery: Delétang et al. (2023) showed neither LSTMs nor Transformers solve context-sensitive tasks\[21\] (~50% accuracy for both), making them a ceiling test rather than a differentiating one. Crucially, cross-serial dependencies **cannot be expressed in any CFG**, violating MiniLang's enumerability constraint.

### The minimum differentiating set

Based on the literature synthesis, the **four constructions that maximally differentiate LSTMs from Transformers** at 3K–107K parameters are:

- **Center-embedding depth 2 with agreement** — reveals mechanistically distinct failure modes (sparse-unit bottleneck in LSTMs vs attention-distance failure in Transformers)
- **Long-distance agreement with 1–3 PP attractors** — produces architecture-specific degradation curves that differ in slope and shape
- **Object-extracted relative clauses** — 35+ percentage point gap between LSTM and Transformer at larger scales; at small scales, reveals whether attention provides any structural advantage
- **Passivisation** — directly probes hierarchical vs linear inductive bias, with grokking dynamics specific to Transformers

All four are expressible in bounded CFGs. Adding NP coordination and sentential complements provides useful secondary diagnostics at minimal grammar cost.

---

## 2. Why bounded CFGs: formalism analysis with supporting evidence

Every major compositional generalisation benchmark — COGS (Kim & Linzen 2020, EMNLP),\[22\]\[23\] CFQ (Keysers et al. 2020, ICLR),\[24\]\[25\] PCFG SET (Hupkes et al. 2020, JAIR),\[26\] SCAN (Lake & Baroni 2018, ICML) — uses CFG-based generation. The reason is straightforward: **enumerability**. A depth-bounded CFG generates a finite language, making exhaustive coverage possible at low depths and principled sampling tractable at higher depths.

### Formalism comparison

| Formalism | Chomsky level | Parsing complexity | Enumeration | Key limitation for MiniLang |
|-----------|--------------|-------------------|-------------|----------------------------|
| Bounded CFG | Regular (finite) | O(n³) CYK | ✅ Feasible | None — ideal choice |
| TAG | Mildly CS | O(n⁶) | ⚠️ Complex | Adjunction complicates systematic enumeration |
| CCG | Mildly CS | Exponential in grammar size | ⚠️ Complex | Category proliferation; unbounded degree is Turing-complete |
| LCFRS | Mildly CS hierarchy | O(n^(3·fan-out)) | ❌ Impractical | Massive overhead for no experimental benefit |

TAGs and CCGs are weakly equivalent\[27\] (Vijay-Shanker & Weir 1994) and generate mildly context-sensitive languages,\[28\] which can model cross-serial dependencies. But since cross-serial dependencies don't differentiate LSTMs from Transformers (both fail), this extra power provides no experimental value while dramatically complicating corpus generation. **Bounded CFGs are the optimal formalism** for MiniLang.

### Depth-bounded CFGs are formally regular

A CFG with recursion depth bounded to *d* generates a finite set of strings. Any finite language is trivially regular (recognisable by a DFA). This means depth-bounded center-embedding, despite being the canonical context-free construction in its unbounded form, collapses to a regular language when bounded. The experimental value lies not in formal language class but in **practical learnability** — what gradient descent can discover at small parameter counts.

### Space growth with depth

For a grammar with *k* terminal NP alternatives, *r* recursive positions per rule, and maximum depth *d*, the sentence count grows super-exponentially:

| Depth | MiniLang v1 (current) | MiniLang v2 (proposed) |
|-------|----------------------|----------------------|
| 0 | ~442,000 | ~250,000 |
| ≤1 | ~442,000 (max depth) | ~100M–500M |
| ≤2 | N/A | ~10B+ |

The depth-0 space actually shrinks slightly because the number agreement system constrains combinations (singular determiners cannot combine with plural nouns). But depth-1 explodes by three orders of magnitude because PP attachment and relative clauses multiply the NP space combinatorially. **Depth 2 is firmly in sampling territory** — exhaustive enumeration is infeasible, but stratified sampling maintains experimental validity.

### How COGS and CFQ handle scale

**COGS** sampled 24,155 training examples from a grammar space of millions, using a PCFG with Zipfian lexical distributions.\[29\] It employed 403 common nouns, 100 proper nouns, and 113 verbs\[29\] across seven classes, covering six sentence frame types. The train/test split uses **systematic gaps**: certain primitives appear only in specific grammatical roles during training, and the generalisation set requires them in novel roles\[30\] across 21 specific test cases.\[29\] In-distribution accuracy reached 96–99%, but generalisation accuracy was only **16–35%**\[22\]\[23\] — and structural generalisation (novel structure combinations) was near-zero.\[29\]

**CFQ** introduced **compound divergence** via Distribution-Based Compositionality Assessment (DBCA).\[24\] Atoms are elementary building blocks (individual rules); compounds are combinations of atoms.\[31\] The method maximises compound divergence between train and test while keeping atom divergence near zero\[25\]\[32\]\[33\]\[34\] (~0.02), ensuring all primitives are seen but novel combinations are tested.\[35\] With Maximum Compound Divergence splits, accuracy drops from ~97% (random splits) to **18–29%**\[32\] — a dramatic cliff that reveals compositional generalisation failure.\[34\]\[36\]

For MiniLang v2, both approaches are applicable. COGS-style systematic gaps map naturally onto construction-specific holdouts (train on SRCs, test on ORCs). CFQ-style compound divergence can be computed over MiniLang's rule ID pairs, directly integrating with the existing compound_cover strategy.

---

## 3. The proposed grammar extension: production rules, lexicon, and space estimates

### Number agreement infrastructure

The foundational change is adding number features throughout. Every NP, VP, and S node carries a number feature ([sg] or [pl]) that enforces agreement during generation — not via post-hoc filtering. This follows the BLiMP approach where agreement is grammatically guaranteed.

```
S              → NP[num] VP[num]

NP[sg]         → Det_sg (Adj)? Noun[sg]
NP[pl]         → Det_pl (Adj)? Noun[pl]

Det_sg         → "the" | "a"
Det_pl         → "the"

VP[num]        → Verb_trans[num] NP            # transitive
VP[num]        → Verb_intr[num]                # intransitive (NEW)
VP[num]        → Aux_be[num] VerbPP "by" NP    # passive (NEW)
VP[num]        → Verb_comp[num] "that" S       # sentential complement (NEW)
```

### PP attachment (creates number attractors)

```
NP[num]        → NP[num] PP                    # PP modifies NP, preserving head number
PP             → Prep NP                       # inner NP can have any number

# Examples generated:
# "the cat near the dogs chases the bird"    (sg subject, pl attractor)
# "the cats near the dog chase the bird"     (pl subject, sg attractor)
```

Prepositions: {near, behind, on, in}. Four prepositions provide sufficient lexical variety. PP depth is bounded to 1 (one PP per NP) in Phase 2, extendable to 2 in Phase 4.

### Subject-extracted relative clauses (extended from v1)

```
NP_src[num]    → Det (Adj)? Noun[num] "that" VP_rc[num]

VP_rc[num]     → Verb_trans[num] NP            # "that chases the dog"
VP_rc[num]     → Verb_intr[num]                # "that runs" (NEW, requires intransitives)
```

### Object-extracted relative clauses (NEW)

```
NP_orc[num]    → Det (Adj)? Noun[num] "that" NP[num2] Verb_trans[num2]

# The head noun is the implicit object of Verb_trans
# Verb_trans agrees with the RC-internal subject NP[num2]
# Matrix verb agrees with head Noun[num]

# Example: "the cat that the dogs chase runs"
#   head = cat [sg], RC-subj = dogs [pl], "chase" agrees with "dogs"
#   matrix verb "runs" agrees with "cat"
```

### Depth-2 center-embedding (NEW)

Depth is enforced via indexed nonterminals that count embedding levels:

```
# Depth-0 NPs (no embedding):
NP_d0[num]     → Det (Adj)? Noun[num]
NP_d0[num]     → Det (Adj)? Noun[num] PP       # with PP

# Depth-1 NPs (one level of RC embedding):
NP_d1[num]     → Det (Adj)? Noun[num] "that" VP_rc[num]           # SRC
NP_d1[num]     → Det (Adj)? Noun[num] "that" NP_d0[num2] Verb_trans[num2]  # ORC

# Depth-2 NPs (two levels — center-embedded):
NP_d2[num]     → Det (Adj)? Noun[num] "that" NP_d1[num2] Verb_trans[num]   # SRC wrapping depth-1
NP_d2[num]     → Det (Adj)? Noun[num] "that" NP_d1[num2] Verb_trans[num2]  # ORC wrapping depth-1

# Sentence with depth-2 subject:
S              → NP_d2[num] VP[num]

# Generates: "the cat that the dog that the bird sees chases runs"
# Three agreement dependencies: bird-sees, dog-chases, cat-runs
```

### Passivisation (NEW)

```
VP_pass[num]   → Aux_be[num] VerbPP "by" NP

Aux_be[sg]     → "is"
Aux_be[pl]     → "are"

# Example: "the cat is chased by the dog"
# Example with PP attractor: "the cat near the dogs is chased by the bird"
```

### NP coordination (NEW)

```
NP_coord[pl]   → NP[sg] "and" NP[sg]          # sg + sg → pl
NP_coord[pl]   → NP[pl] "and" NP[pl]          # pl + pl → pl
NP_coord[pl]   → NP[sg] "and" NP[pl]          # mixed → pl
NP_coord[pl]   → NP[pl] "and" NP[sg]          # mixed → pl

S              → NP_coord[pl] VP[pl]

# Example: "the cat and the dog chase the bird"
# Example: "the cat and the dogs chase the bird"
```

### Sentential complements (NEW)

```
VP_comp[num]   → Verb_comp[num] "that" S

# Example: "the cat thinks that the dog runs"
# Example nested: "the cat thinks that the dog knows that the bird sleeps"
```

### Complete lexicon with morphological forms

**Nouns (8 lemmas, 16 forms):**

| Singular | Plural |
|----------|--------|
| cat | cats |
| dog | dogs |
| bird | birds |
| rat | rats |
| fox | foxes |
| cow | cows |
| bee | bees |
| ant | ants |

**Transitive verbs (6 lemmas):**

| Lemma | 3sg present | Non-3sg present | Past participle |
|-------|------------|----------------|----------------|
| chase | chases | chase | chased |
| see | sees | see | seen |
| like | likes | like | liked |
| help | helps | help | helped |
| find | finds | find | found |
| watch | watches | watch | watched |

**Intransitive verbs (3 lemmas):**

| Lemma | 3sg present | Non-3sg present |
|-------|------------|----------------|
| run | runs | run |
| sleep | sleeps | sleep |
| fall | falls | fall |

**Complement-taking verbs (2 lemmas):**

| Lemma | 3sg present | Non-3sg present |
|-------|------------|----------------|
| think | thinks | think |
| know | knows | know |

**Function words:**

| Category | Items |
|----------|-------|
| Determiners | the [sg/pl], a [sg only] |
| Prepositions | near, behind, on, in |
| Complementiser | that |
| Conjunction | and |
| Passive auxiliaries | is [sg], are [pl] |
| Passive marker | by |

**Total vocabulary**: 16 noun forms + 22 verb forms + 2 determiners + 4 prepositions + 1 complementiser + 1 conjunction + 2 auxiliaries + 1 passive marker + 5 adjectives = **54 word types** (up from ~35 in v1).

### Space size estimates

Building from base NP counts:

- **NP_d0[sg]**: 2 det × 6 adj-options × 8 nouns = **96**
- **NP_d0[pl]**: 1 det × 6 adj-options × 8 nouns = **48**
- **NP_d0[any]**: 96 + 48 = **144**

| Level | Construction | Formula | Estimate |
|-------|-------------|---------|----------|
| Depth 0 | Simple transitive | NP×V_tr×NP = 144×6×144 | 124,416 |
| Depth 0 | Simple intransitive | NP×V_intr = 144×3 | 432 |
| Depth 0 | Passive | NP×Aux×VPP×NP = 144×1×6×144 | 124,416 |
| Depth 0 | Coordination (subj) | NP×NP×V_tr[pl]×NP = 144×144×6×144 | ~17.9M |
| **Depth 0 total** | | | **~18.2M** |
| Depth 1 | NP with PP | 144×4×144 = 82,944 extra NPs | |
| Depth 1 | NP with SRC (trans) | 144×6×144 ≈ 124K NPs | |
| Depth 1 | NP with ORC | 144×144×6 ≈ 124K NPs | |
| Depth 1 | Enriched NP[any] | ~144 + 83K + 124K + 124K ≈ **331K** | |
| Depth ≤1 | Transitive (one enriched NP) | 331K×6×331K | **~400B** |
| Depth ≤1 | Practical (one embedding only) | ~331K×6×144 + 144×6×331K | **~572M** |
| Depth 2 | Center-embedded NPs | ~331K² ≈ 10^11 per NP slot | |
| **Depth ≤2 total** | | | **>10^12** |

The coordination construction at depth 0 alone produces ~18M sentences due to the four NP slots. With depth-1 embeddings, the space exceeds what is enumerable. **Practical strategy**: exhaustively enumerate depth 0 without coordination (~250K sentences), sample from depth 0 with coordination and depth 1, and use stratified sampling for depth 2.

---

## 4. Agreement difficulty gradient: predicted performance at small scale

The table below synthesises findings from Linzen et al. (2016), Marvin & Linzen (2018), Lakretz et al. (2019, 2021), Goldberg (2019), and Arehalli & Linzen (2024). Predictions for 3K–107K parameter models are extrapolated from the observation that Linzen et al.'s 50-dim LSTM (~50K parameters) represents the closest published datapoint to MiniLang's scale.\[11\]

| Construction | S-V distance (tokens) | Attractors | LSTM ~50K params | LSTM ~107K params | Transformer ~50K params | Transformer ~107K params |
|---|---|---|---|---|---|---|
| Simple agreement (NP V) | 1–2 | 0 | 80–90% | 85–93% | 75–85% | 80–90% |
| Agreement across 1 PP | 3–5 | 1 | 55–65% | 60–70% | 55–65% | 60–75% |
| Agreement across 2 PPs | 5–8 | 2 | ~50% | 55–60% | 50–55% | 55–65% |
| Agreement across SRC | 4–7 | 1 | 50–55% | 50–60% | 50–55% | 55–65% |
| Agreement across ORC | 4–7 | 1 | ~50% | 50–55% | ~50% | 50–60% |
| Agreement in ORC (embedded V) | 2–3 | 0 | 70–80% | 75–85% | 65–75% | 70–80% |
| Center-embed depth 1 (outer) | 4–7 | 1 | 55–65% | 60–70% | 55–60% | 60–70% |
| Center-embed depth 2 (outer) | 7–12 | 2 | ~50% | ~50% | ~50% | ~50% |
| Center-embed depth 2 (inner) | 2–4 | 1 | <50% | <50% | ~50% | ~50% |
| Coordination (sg+sg→pl) | 3–5 | 0 | 55–65% | 60–70% | 55–65% | 60–70% |
| Passive agreement | 1–2 | 0 | 75–85% | 80–90% | 70–80% | 75–85% |
| Passive + PP attractor | 4–7 | 1 | 50–55% | 55–65% | 50–55% | 55–65% |
| Sentential complement | 3–5 | 0 | 80–90% | 85–93% | 75–85% | 80–90% |

**Key patterns at small scale**: At 3K–107K parameters, both architectures operate near or below the **critical capacity threshold** for all but the simplest constructions. The literature shows that a 50-dim LSTM (Linzen et al. 2016) achieves ~93% on simple agreement but crashes to ~50% with 2+ attractors.\[11\] BERT-scale models (100M+ parameters) maintain 96–97% across all attractor counts,\[12\] but small Transformers lack this robustness. The predicted differences between architectures at MiniLang's scale are modest (5–10 percentage points), making **fine-grained measurement essential**. The most diagnostic contrasts are expected in the center-embedding conditions, where the qualitative failure patterns should differ even if quantitative accuracy is similar.

The attractor gradient is steep at small scale: **each additional attractor costs approximately 15–20 percentage points** for a 50K-parameter LSTM under language modelling,\[11\] compared to ~3–5 percentage points for a 650-dim LSTM and <1 percentage point for BERT.

---

## 5. Holdout design catalogue: six generalisation tests

Each holdout design isolates a specific dimension of compositional generalisation. The designs draw on COGS (Kim & Linzen 2020), CFQ (Keysers et al. 2020), BLiMP (Warstadt et al. 2020), SyntaxGym (Gauthier et al. 2020), and the targeted syntactic evaluation tradition.

### Depth generalisation

**Design**: Train on depth 0–1 sentences, test on depth-2 center-embedded sentences. This directly tests whether models that learn single-level embedding can generalise to nested embedding. Lakretz et al. (2021) showed LSTMs fail below chance on depth-2 inner dependencies.\[37\] COGS found essentially 0% accuracy when generalising from depth 0–2 to depth 3+.\[29\] **Predicted outcome for MiniLang**: near-zero generalisation for both architectures, but error pattern analysis (which dependencies fail first) should differ.

### Construction generalisation

**Design**: Train on subject-extracted RCs, test on object-extracted RCs. Both share the relativiser "that" and the same lexicon, but ORCs require tracking a different dependency structure. Marvin & Linzen (2018) showed a **44 percentage point gap** between LSTM accuracy on simple agreement (94%) and agreement across ORCs (50%).\[16\]\[38\] Hu et al. (2020, ACL) found that performance varies dramatically across constructions within the same model, suggesting limited cross-construction transfer.\[39\]\[40\] A variant: train on active voice, test on passive voice — Mueller et al. (2022) showed this reveals hierarchical vs linear generalisation preferences.

### Attractor generalisation

**Design**: Train only on sentences where the PP-internal noun matches the subject's number (no attractor conflict), test with mismatching number (attractors). This isolates the attractor interference effect. Linzen et al. (2016) established that this effect is monotonically related to attractor count.\[13\]\[14\]\[41\] At MiniLang's scale, even a single attractor should produce measurable degradation.

### Passive generalisation

**Design**: Train on active transitives, test on their passive equivalents. Following COGS, where active-to-passive was the only structural generalisation case approaching 100% accuracy for Transformers.\[29\] Mueller et al. (2022) showed that whether models generalise hierarchically or linearly for passivisation depends on architecture and training objective.\[42\] This holdout directly tests whether small models learn the structural correspondence.

### Combinatorial generalisation

**Design**: Train on individual constructions in isolation (PPs without RCs, RCs without PPs), test on sentences combining both (NP with PP inside an RC, or RC with PP attachment). Lakretz et al. (2021) demonstrated that models handling single dependencies cannot handle two nested dependencies simultaneously — the combination is qualitatively harder. This is also measurable via CFQ-style compound divergence over MiniLang's rule ID pairs, providing a continuous metric complementing the categorical holdout.

### Agreement-in-context generalisation

**Design**: Train on agreement in simple sentences (depth 0), test on the same agreement dependency embedded within a relative clause or sentential complement. This tests whether the agreement rule transfers across syntactic contexts. Marvin & Linzen (2018) found LSTMs achieve 99% on agreement in sentential complements but only 56% across subject RCs\[16\] — the agreement rule does not transfer uniformly.\[16\] The holdout measures whether models learn a general agreement mechanism or context-specific patterns.

---

## 6. How each corpus strategy adapts to the extended grammar

### set_cover: greedy rule coverage

With ~125 rules (up from 68), the minimum corpus requires ~125 × min_contexts sentences. The rules hardest to cover are depth-2 center-embeddings (which require three simultaneous embeddings) and passive ORCs (which require both passive morphology and object extraction). The greedy algorithm's efficiency depends on how many rules each sentence exercises simultaneously. **Depth-2 sentences are high-value**: a single center-embedded passive with PP attractor can exercise 8+ rules, making it disproportionately useful for set coverage.

### compound_cover: rule pair optimisation

Rule pairs grow quadratically: C(125, 2) = **7,750 pairs** (up from C(68, 2) = 2,278). The ~3.4× increase means compound_cover corpora must grow substantially. Many new pairs involve cross-construction combinations (PP × ORC, passive × coordination) that require complex sentences to instantiate. **Recommendation**: prioritise pairs involving the diagnostic constructions (center-embedding, attractor, ORC, passive) and deprioritise pairs between constructions that rarely co-occur.

### uniform_grammar: production sampling

The key challenge is depth imbalance: depth-0 productions have far more instantiations than depth-2 productions. Uniform sampling across productions naturally overrepresents shallow sentences. **Solution**: stratify by depth level, allocating equal budget to each depth stratum. Additionally, NP coordination productions only generate plural-agreeing sentences, creating number skew if sampled uniformly by NP type — balance by ensuring equal singular/plural verb exposure.

### zipf_anchored: prototypes and variants

Each new construction needs a high-frequency prototype:

- **PP attractor**: "the cat near the dogs chases the bird"
- **Object RC**: "the cat that the dog chases runs"
- **Passive**: "the cat is chased by the dog"
- **Coordination**: "the cat and the dog chase the bird"
- **Complement**: "the cat thinks that the dog runs"
- **Depth-2 center**: "the cat that the dog that the bird sees chases runs"

Variants permute lexical choices, number, and adjectives around each prototype. The Zipfian frequency distribution ensures prototypes dominate while variants provide coverage.

### variation_sets: minimal pairs

The extended grammar enables rich minimal pair families:

- **Agreement pairs**: "the cat near the dogs *chases*" vs "the cat near the dogs *chase*" (grammatical vs attractor-matched)
- **Voice pairs**: "the dog chases the cat" ↔ "the cat is chased by the dog"
- **RC type pairs**: "the cat that chases the dog runs" (SRC) vs "the cat that the dog chases runs" (ORC)
- **Depth pairs**: "the cat runs" → "the cat that the dog sees runs" → "the cat that the dog that the bird sees chases runs"
- **Number pairs**: "the cat runs" vs "the cats run"
- **Coordination pairs**: "the cat chases the dog" vs "the cat and the bird chase the dog"

These minimal pairs are especially valuable for targeted syntactic evaluation in the BLiMP tradition.

### mdl_optimal: information gain

With ~125 rules, each sentence provides less marginal information. MDL selection will favour **high-information sentences**: depth-2 center-embeddings with agreement, ORCs with number attractors, and passives with embedded RCs jointly exercise many rules per sentence. The computational cost of MDL selection grows with grammar size — approximate methods (greedy information gain rather than exact MDL) may be necessary.

---

## 7. Implementation considerations and phased rollout

### Phased implementation schedule

The extensions should be implemented in priority order, with each phase producing a testable grammar:

**Phase 1** (enable agreement diagnostics): Number agreement system + 3 intransitive verbs + subject-extracted RC with agreement. Adds ~15 new rule IDs. Sentence space: ~600K at depth 0. All v1 sentences remain valid (v1 rules are a strict subset). This phase alone enables the Marvin & Linzen simple/SRC agreement paradigm.

**Phase 2** (attractor and ORC diagnostics): PP modifiers (4 prepositions) + object-extracted RCs. Adds ~20 new rule IDs. Sentence space: ~100M–500M at depth ≤1 — sampling becomes necessary. This phase provides the full set of agreement attractor paradigms and the SRC/ORC contrast.

**Phase 3** (structural diversity): Passivisation + NP coordination. Adds ~12 new rule IDs. Sentence space: ~200M+ at depth ≤1. Enables voice alternation holdouts and coordination agreement tests.

**Phase 4** (depth and recursion): Depth-2 center-embedding + sentential complements. Adds ~10 new rule IDs. Sentence space: >10B. Enables depth generalisation holdouts — the most demanding test in the battery.

### Backward compatibility

All v1 lexical items and sentences remain valid. The existing 68 rule IDs are preserved; new rules receive IDs 69+. Number agreement is added as a feature dimension: v1 sentences that happen to have correct agreement are retained; sentences are regenerated with explicit agreement marking. **Validation step**: enumerate all v1 sentences and verify each is parseable under the v2 grammar.

### Technical requirements

The grammar engine must support **feature unification** for number agreement, enforcing that NP[num] and VP[num] share the same value. Indexed nonterminals (NP_d0, NP_d1, NP_d2) enforce depth bounds without requiring a counter — this is a standard technique for bounded-depth CFGs. The lexicon lookup must map each lemma to its appropriate inflected form based on the number feature percolated through the derivation tree.

For depth ≤1, exhaustive enumeration is feasible (and preferable for maximum experimental control). For depth 2, the implementation must switch to **stratified sampling**: generate sentences by first sampling a derivation skeleton (depth profile, construction types), then filling terminal slots via weighted sampling. Coverage metrics (rule coverage, pair coverage) should be computed post-hoc to verify sampling quality.

### Estimated rule counts by phase

| Phase | New rules | Cumulative | Key constructions added |
|-------|-----------|-----------|------------------------|
| v1 | 68 | 68 | Simple transitive + SRC (no agreement) |
| Phase 1 | +15 | ~83 | Agreement + intransitives |
| Phase 2 | +20 | ~103 | PP attractors + ORCs |
| Phase 3 | +12 | ~115 | Passive + coordination |
| Phase 4 | +10 | ~125 | Depth-2 center-embedding + complements |

## Conclusion

The core design principle is **maximum diagnostic power from minimum grammar complexity**. Four constructions — center-embedding depth 2, PP attractors, object-extracted RCs, and passivisation — provide the strongest architecture differentiation based on a convergent body of evidence from Delétang et al. (2023), Lakretz et al. (2019, 2021), Mueller et al. (2022), and Ahuja et al. (2025). The proposed grammar adds these constructions within a bounded CFG that remains fully enumerable at depth ≤1 (~500M sentences) and tractably sampleable at depth 2 (~10B+ sentences).

Three design decisions deserve emphasis. First, **number agreement must be baked into the grammar** via feature-annotated nonterminals rather than applied as a post-hoc filter — this guarantees every generated sentence is grammatical and enables principled agreement-error minimal pairs. Second, **depth 2 is sufficient** for all target phenomena: it is the critical level where both architectures fail but for mechanistically distinct reasons, and going deeper adds sentence space explosion without additional diagnostic value. Third, **the phased implementation** allows each phase to produce publishable results: Phase 1+2 alone provides a grammar rich enough to reproduce the canonical agreement findings of the past decade at MiniLang's scale, testing whether the phenomena observed in 2M+ parameter models persist — or collapse entirely — at 3K–107K parameters.

The most novel prediction is that at MiniLang's extremely small scale, the LSTM's sparse number-unit mechanism (which requires dedicating units from a pool of only 10–50) may either fail to emerge entirely or prove more fragile than the Transformer's distributed attention. If so, the well-established LSTM advantages in agreement tracking may invert at small scale — a finding that would reshape understanding of the capacity thresholds for syntactic computation.

## Sources

1. [\[2207.02098\] Neural Networks and the Chomsky Hierarchy](https://arxiv.org/abs/2207.02098)
2. [Your Transformer May Not be as Powerful as You Expect](https://proceedings.neurips.cc/paper_files/paper/2022/file/1ba5f64159d67775a251cf9ce386a2b9-Paper-Conference.pdf)
3. [The emergence of number and syntax units in LSTM language models - ACL Anthology](https://aclanthology.org/N19-1002/)
4. [\[1903.07435\] The emergence of number and syntax units in LSTM language models](https://arxiv.org/abs/1903.07435)
5. [(PDF) The emergence of number and syntax units in LSTM language models](https://www.researchgate.net/publication/331858430_The_emergence_of_number_and_syntax_units_in_LSTM_language_models)
6. [Can Transformers Process Recursive Nested Constructions, Like Humans? - ACL Anthology](https://aclanthology.org/2022.coling-1.285/)
7. [\[2110.07240\] Causal Transformers Perform Below Chance on Recursive Nested Constructions, Unlike Humans](https://arxiv.org/abs/2110.07240)
8. [(PDF) Center embedded sentences: Whats Pronounceable is Comprehensible](https://www.academia.edu/29737120/Center_embedded_sentences_Whats_Pronounceable_is_Comprehensible)
9. [\[Quick Review\] The emergence of number and syntax units in LSTM language models](https://liner.com/review/emergence-number-and-syntax-units-in-lstm-language-models)
10. [Linguistic generalization and compositionality in modern artificial neural networks - PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC6939347/)
11. [Reading Group Blog -- LSTMs Can Learn Syntax-Sensitive Dependencies Well, But Modeling Structure Makes Them Better (ACL 2018) - The Stanford Natural Language Processing Group](https://nlp.stanford.edu/blog/reading-group-blog-lstms-can-learn-syntax-sensitive-dependencies-well-but-modeling-structure-makes-them-better-acl-2018-/)
12. [Assessing BERT’s Syntactic Abilities](https://ar5iv.labs.arxiv.org/html/1901.05287)
13. [Neural Networks as Cognitive Models of the Processing of Syntactic Constraints | Open Mind | MIT Press](https://direct.mit.edu/opmi/article/doi/10.1162/opmi_a_00137/120937/Neural-Networks-as-Cognitive-Models-of-the)
14. <https://tallinzen.net/media/papers/arehalli_linzen_2024_open_mind.pdf>
15. [\[1808.09031\] Targeted Syntactic Evaluation of Language Models](https://arxiv.org/abs/1808.09031)
16. [Targeted Syntactic Evaluation of Language Models](https://tallinzen.net/media/papers/marvin_linzen_2018_emnlp.pdf)
17. [\[1901.05287\] Assessing BERT's Syntactic Abilities](https://arxiv.org/abs/1901.05287)
18. [Learning Syntax Without Planting Trees: Understanding Hierarchical Generalization in Transformers | Transactions of the Association for Computational Linguistics | MIT Press](https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00733/127877/Learning-Syntax-Without-Planting-Trees)
19. [Passive voice - Wikipedia](https://en.wikipedia.org/wiki/Passive_voice)
20. [Subject-Verb Agreement in the English Language | Grammar Tips – Proof-Reading-Service.com](https://www.proof-reading-service.com/blogs/academic-publishing/subject-verb-agreement-in-the-english-language-basic-grammatical-concerns)
21. [Neural Networks and the Chomsky Hierarchy](https://arxiv.org/pdf/2207.02098)
22. [COGS: A Compositional Generalization Challenge Based on Semantic Interpretation - ACL Anthology](https://aclanthology.org/2020.emnlp-main.731/)
23. [\[2010.05465\] COGS: A Compositional Generalization Challenge Based on Semantic Interpretation](https://arxiv.org/abs/2010.05465)
24. [Compositional Freebase Questions (CFQ) | google-research/google-research | DeepWiki](<https://deepwiki.com/google-research/google-research/4.4-compositional-freebase-questions-(cfq)>)
25. [Compositional Generalization in Multilingual Semantic Parsing over Wikidata | Transactions of the Association for Computational Linguistics | MIT Press](https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00499/112914/Compositional-Generalization-in-Multilingual)
26. [Journal of Artiﬁcial Intelligence Research 67 (2020) 757-795](https://jair.org/index.php/jair/article/download/11674/26576/23358)
27. [A STUDY OF TREE ADJOINING GRAMMARS K Vijayashanker MS-CIS-88-03 L1NCLAB 95](https://www.cs.cornell.edu/courses/cs6740/2010sp/vijayashanker-thesis.pdf)
28. [Tree-adjoining grammar - Wikipedia](https://en.wikipedia.org/wiki/Tree-adjoining_grammar)
29. <https://tallinzen.net/media/papers/kim_linzen_2020_emnlp.pdf>
30. [\[Quick Review\] COGS: A Compositional Generalization Challenge Based on Semantic Interpretation](https://liner.com/review/cogs-compositional-generalization-challenge-based-on-semantic-interpretation)
31. [\[2110.06843\] Compositional Generalization in Dependency Parsing](https://ar5iv.labs.arxiv.org/html/2110.06843)
32. [Measuring Compositional Generalization | Google Open Source Blog](https://opensource.googleblog.com/2020/03/measuring-compositional-generalization.html)
33. [\[1912.09713\] Measuring Compositional Generalization: A Comprehensive Method on Realistic Data](https://arxiv.org/abs/1912.09713)
34. [Measuring Compositional Generalization – Google Research Blog](https://ai.googleblog.com/2020/03/measuring-compositional-generalization.html)
35. [Distribution Based Compositionality Assessment (DBCA) | Ronen Tamari](https://ronentk.github.io/post/dbca/)
36. [MEASURING COMPOSITIONAL GENERALIZATION](https://openreview.net/pdf?id=SygcCnNKwr)
37. [(PDF) Causal Transformers Perform Below Chance on Recursive Nested Constructions, Unlike Humans](https://www.researchgate.net/publication/355234093_Causal_Transformers_Perform_Below_Chance_on_Recursive_Nested_Constructions_Unlike_Humans)
38. [Targeted Syntactic Evaluation of Language Models - ACL Anthology](https://aclanthology.org/D18-1151/)
39. [A Systematic Assessment of Syntactic Generalization in Neural Language Models - ACL Anthology](https://aclanthology.org/2020.acl-main.158/)
40. [\[2005.03692\] A Systematic Assessment of Syntactic Generalization in Neural Language Models](https://arxiv.org/abs/2005.03692)
41. [REPORT Neural Networks as Cognitive Models of the](https://direct.mit.edu/opmi/article-pdf/doi/10.1162/opmi_a_00137/2370071/opmi_a_00137.pdf)
42. [Learning Syntax Without Planting Trees: Understanding Hierarchical Generalization in Transformers](https://arxiv.org/html/2404.16367v3)
