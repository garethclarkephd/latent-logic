# Does prompting in Polish improve LLM output?

Deep-research pass, 2026-11-14. 6 search angles, 20 sources fetched, 98 claims extracted, 25 verified by three adversarial votes each: 16 confirmed, 9 refuted. Findings below carry the votes. Arxiv ids dated 2026 were read by the verifiers at source; none comes from memory.

## Answer in brief

1. **The observation stands only as a narrow point estimate.** It has not been replicated, and a co-author has said the Polish to English gap was not statistically significant.
2. **No mechanism is established.** The authors offer only a list of hypotheses, none specific to Polish.
3. **The first job is to find out whether there is an effect to explain.** The benchmark code and data are public, so that is a re-analysis, not a new study.

## 1. Do the initial observations hold?

Source: Kim, Russell, Karpinska, Iyyer, "One ruler to measure them all" (OneRuler), arXiv 2503.01996, COLM 2025.

**What the paper found (3-0).** On needle-in-a-haystack retrieval at 64K and 128K tokens, averaged over models:

| Language | Accuracy | Rank of 26 |
|---|---|---|
| Polish | 88% | 1 |
| English | 83.9% | 6 |
| Chinese | 62.1% | 23 |

Polish is not stated to lead at 8K or 32K. The ranking leaves out the aggregation tasks (common-word extraction). The paper tests no reasoning, coding or instruction following. An appendix that matches information content instead of token count moves English to about 8th, so the order depends on the analysis.

**How thin the evidence is (3-0).**

- Six multilingual models: Qwen 2.5 7B and 72B, Llama 3.1 8B, Llama 3.3 70B, Gemini 1.5 Flash, o3-mini-high. DeepSeek-R1 ran in English only.
- 50 items per task, language and context length. A 95% Wilson interval at that size is about ±9 to ±10 points per cell, against a gap of about 4 points.
- No confidence intervals or significance tests in the paper.
- A different distractor book per language (Polish: Nights and Days; English: Little Women).
- Co-author Marzena Karpinska told Science in Poland (27 Nov 2025) that the gap was not significant, named the book confound, and said the team had not studied prompting quality at all.
- Searches to November 2026 found no independent replication or formal re-analysis.

**Design effects larger than the gap (3-0).** Every retrieval prompt lets the model answer "none".

| Change | Effect on accuracy |
|---|---|
| Adding the "none" sentence, English, 128K | down 32% |
| Korean instructions on English context, 64K | 91% to 71% |
| o3-mini-high at 128K, English vs Polish | 67% vs 92%, mostly false "none" answers in English |

The scores therefore mix retrieval with a per-language tendency to abstain. The paper does not separate the two.

**Generalisation (3-0).** Grzybowski et al., arXiv 2412.00559 (Findings of EMNLP 2025), give Polish medical licensing questions with professional English translations. 12 of 16 models score higher in English.

| Model | Polish | English |
|---|---|---|
| Llama 3.1 8B | 51.25 | 64.69 |
| Qwen 2.5 72B | 76.87 | 81.93 |
| Llama 3.1 70B | 80.94 | 82.60 |
| GPT-4o | 89.96 | 88.69 |

One domain, and the exams are public, so contamination is possible. It still rules out a general "Polish prompts give better output" for small and mid-size open models. A reading that GPT-4o shows a real Polish advantage at the top was refuted 0-3: that difference is within noise.

## 2. Is the mechanism understood?

No. The authors hypothesise pretraining data, script, language family and tokenizer, and say they cannot explain why high-resource Chinese does badly (3-0).

**Tokenization.** General-purpose tokenizers split Polish into about twice as many tokens per word as English (3-0; 2.2 to 3.2 against 1.2 to 1.3, two 2026 preprints). The workflow summary read this as evidence against Polish. The verifiers rejected that inference 0-3, and their reason is the most useful lead in the whole pass. OneRuler fixes context length in tokens. A 128K-token Polish haystack therefore holds roughly 45% fewer words than the English one. Less distractor text is an easier search. High token count per word is a candidate artefact in favour of Polish. The information-matched appendix still places Slavic languages high, so this is open, not settled.

**English as internal pivot.** Logit-lens work on Llama-2 (Wendler et al., ACL 2024) finds a concept space closer to English than to the input language. That predicts an English advantage, the opposite of the claim. It is also qualified (3-0 each): routing through English is partial (50 to 70% of words, content words more than function words); the latent language follows the pretraining mix (Japanese-trained models show Japanese and English); and different probes disagree about which language a model uses internally, across 27 languages including Polish (Bayazit et al., arXiv 2609.00155). Stronger versions were refuted 0-3: that Llama-2 uses English exclusively, and that an English-shaped space causes worse non-English results.

**Morphology.** No source tests whether case marking or inflection helps retrieval. Russian and Ukrainian also rank high, which fits a Slavic effect, a corpus-share effect or the token-count artefact equally well.

**Refuted and excluded.** That token count per word is shown to be a weak predictor of accuracy (n = 7, underpowered either way). That a Polish-specific tokenizer did not raise Polish benchmark scores.

## 3. How to explore it

Confidence here is medium: each step comes from a verified source's own design or stated limitation, and none has been run on the Polish question.

Stage A, is there an effect? Re-analysis of the public OneRuler code and data.

1. One book, translated into every language, as the haystack.
2. Prompts without the "none" option, and errors split into false "none", wrong needle and no answer, per language.
3. At least 200 items per cell, bootstrap intervals over items and models, and per-model rankings in place of the cross-model mean.
4. Context length matched on words or information as well as tokens, to test the shorter-haystack artefact directly.

Stage B, if the gap survives, which cause?

5. Regress per-language accuracy on tokens per word and on estimated pretraining share, across all 26 languages.
6. Model families with known training mixes: English-centred, balanced European (EuroLLM, Apertus), Polish-tuned (Bielik). This separates data share from properties of the language.
7. Parallel human-translated sets outside retrieval. The medical-exam pattern predicts the ranking reverses.
8. Latent-language probes on Polish inputs, using at least two probe types, since they disagree.

Open 7B to 8B models cover steps 1, 2, 4 and 8 on one GPU, at 8K and 32K context; 128K on local hardware is not established. Hosted models for steps 3 and 6 need paid inference, which is an owner decision.

## Caveats

- One paper, no replication; the models are a 2024 to 2025 generation and newer ones may not reproduce the order.
- The tokenizer studies are single-author or vendor preprints; one comes from the Bielik team.
- The Japanese latent-language result is a work-in-progress preprint with one model per category.
- The counter-benchmark covers medicine only.

## Sources

- OneRuler: https://arxiv.org/abs/2503.01996 , code https://github.com/mungg/OneRuler
- Co-author statement: https://scienceinpoland.pl/en/news/news,110407,polish-language-not-superior-ai-prompting-researchers-say.html
- Viral framing: https://www.euronews.com/next/2025/11/01/polish-to-be-the-most-effective-language-for-prompting-ai-new-study-reveals
- Polish and English medical exams: https://arxiv.org/abs/2412.00559
- Tokenizer tax, 25 European languages: https://arxiv.org/abs/2605.24718
- Bielik v3 tokenizer report: https://arxiv.org/abs/2604.10799
- Wendler et al., latent English: https://aclanthology.org/2024.acl-long.820/
- Schut, Gal, Farquhar, routing through English: https://arxiv.org/abs/2502.15603
- Zhong et al., Japanese latent language: https://arxiv.org/abs/2408.10811
- Bayazit, AlKhamissi, Bosselut, probe disagreement: https://arxiv.org/abs/2609.00155

## Addendum, 2026-11-14: what the repository ships, and compute

Read from github.com/mungg/OneRuler (MIT, last push March 2025).

- **No model outputs are published.** The repository holds generators, prompts, books, word lists and the scorer. Stage A is therefore a re-run, not a re-analysis of existing answers.
- **Book length is a second confound.** Books range from 30 KB (Korean) to 4 MB (Russian). The generator repeats a short book until the token budget is filled, so some languages get a haystack that loops many times. Polish (1.26 MB) and English (1.03 MB) do not loop at 128K.
- **The scorer fails any answer containing the "none" word**, even beside the right number. Error splitting (step 2) needs a new scorer, which is easy: the raw answer is kept.
- Default config is 5 samples at 8K; the paper's 50 items and four lengths are set by hand.

Compute routes for a TCD adjunct. Eligibility for adjunct titles is not confirmed by any page read; each needs one email.

| Route | What it gives | Who may apply (page wording) | Wait |
|---|---|---|---|
| TCD Research IT, Callan cluster | One node with 2 H100 96 GB, shared | "research staff & postgraduate students in Trinity College"; non-TCD people need a Trinity sponsor and a third-party form | Email rit-support@tcd.ie |
| ICHEC National Service, class C | 2,500 normalised node hours on MeluXina, 12 months; GPU node hours count 3.37 | "Group Leader/Professor/Lecturer/Post-doc/Graduate Student" at an Irish third-level institution | Up to 1 week |
| ICHEC class B | 25,000 normalised node hours, 18 months | Group Leader, Professor, Lecturer, Post-doc | 4 to 8 weeks |
| EuroHPC AI Factories, AI for Science call | Large GPU allocations, free | Publicly funded research; the playground and fast lane modes are for companies | Not stated |
| This laptop (RTX 4080, 12 GB) | 8B models at 4-bit, 8K and perhaps 32K context | n/a | none |

Rough size of stage A (estimate, not measured): 8 languages, 5 retrieval tasks, 200 items, lengths 8K, 32K and 64K come to about 0.8 billion input tokens per model and condition, on the order of 10 to 30 GPU hours for an 8B model on one large GPU. Four conditions on three open models is a few hundred GPU hours. ICHEC class C (about 740 GPU node hours if spent on GPU nodes alone) covers it. 128K context on an 8B model needs about 17 GB for the attention cache on top of the weights, so it needs a 40 GB card or larger.

Sources: https://www.tchpc.tcd.ie/docs/callan/ , https://tchpc.tcd.ie/resources , https://ichec.github.io/interim-service/national-service-projects.html , https://www.ichec.ie/node/413 , https://eurohpc-ju.europa.eu/ai-factories/ai-factories-access-modes_en

Raw workflow output, with every vote and verifier note: run `wf_86d648bf-f7c` in the session workflow journal.
