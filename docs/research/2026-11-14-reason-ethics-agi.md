# Reason, ethics and AGI: building from the axiom

- Date: 2026-11-14
- Decider: Gareth (sole owner; no other reviewers named)
- Audience: internal
- Worksheet: https://claude.ai/artifact/NRQYRVe5buYGBy2DfPB69m (private; answers in its `responses` and `notes`
  collections, item ids `axiom`, `welfare`, `scope`, `baseline`, `tradeoff`, `evil`, `role`, `peace`, `d01`-`d08`,
  `hamlet`, `fearon`, `kantarendt`, `first`, `home`)

## Starting point

> An objective good is something that benefits without harm. That is our starting point.
> (Gareth, 2026-11-14)

This is the axiom. Nothing below questions it; the work asks what the axiom needs in order to be applied, and what
follows from it.

The avenue takes its prompt from Hamlet's line "there is nothing either good or bad but thinking makes it so" and
asks two questions: is reasoning a foundation for ethics, and will AGI mean world peace can finally be achieved?

## Settled (owner's answers and sign-off on the worksheet, 2026-11-14)

| # | Matter | Owner's answer |
|---|---|---|
| 1 | The axiom's wording | As stated |
| 2 | Meaning of benefit and harm | What each party prefers |
| 3 | Whose benefit and harm count | Every being that can be benefited or harmed |
| 4 | Harm compared with what | How things would otherwise go |
| 5 | Acts with some harm | Outside it; a second principle decides |
| 7 | Role of reasoning in ethics | The method, given an axiom of good |
| 8 | Claim about AGI and peace | AGI finds deals; trust and division stay open |

Position 6, a definition of evil, was dropped from the programme by the owner on 2026-11-14 ("Drop it"). The
numbering is kept so that it still matches the worksheet's items. The mirror of the axiom, an objective bad, stays
in the list below and is the `bad` class of task `good`.


### What follows from the axiom (all eight accepted by the owner, 2026-11-14)

- Good needs someone to benefit: nothing is objectively good in a world with no beings that can be benefited or
  harmed.
- Goodness becomes a question of fact: does it benefit, and does it harm anyone? A claim that something is an
  objective good can be checked and can be wrong.
- Hamlet's line fails inside the axiom: something that benefits without harm is good whatever anyone thinks of it.
  Thinking makes it so only for cases the axiom does not cover.
- An objective bad is the mirror: something that harms without benefit.
- Most choices fall between the two and are neither objective goods nor objective bads.
- A mutually preferred peace is an objective good: compared with fighting it benefits both sides and harms neither.
- Peace becomes a search for objective goods: can AGI find options that benefit without harm, and will the parties
  trust and accept them?
- Tasks can encode the axiom directly: list each party's outcome under each option and ask which options benefit
  without harm. That tests in this repo whether a model computes the answer or guesses from surface cues.

### The settled positions read together (Claude's reading, not yet checked by the owner)

Positions 1 to 4 combine into one testable statement: **an option is an objective good when at least one affected
being prefers it to what would otherwise happen, and no affected being prefers what would otherwise happen to it.**
In the bargaining model behind position 8, "what would otherwise happen" is the fight, so a settlement both sides
prefer to fighting is an objective good by this statement.

## Open

Problems the settled positions create (Claude's list; none has been put to the owner as a decision yet):

- **Beings that cannot state a preference.** Position 2 measures benefit by preference and position 3 counts every
  being that can be harmed. Infants, animals and future people cannot say what they prefer, so their preferences
  have to be inferred, and the rule for inferring them is not set.
- **The second principle.** Position 5 hands acts with some harm to a second principle and does not name it. Most
  real choices fall there.
- **Disputes about the baseline.** Position 4 needs a prediction of what would otherwise happen. Parties can
  disagree about that prediction; in Fearon's account each side's private estimate of how a war would go is exactly
  what blocks a deal.

## Next steps (owner's answers and sign-off on the worksheet, 2026-11-14)

- First piece of work: "A task design in this repo".
- Where the work lives: "docs/research in this repo".
- Built 2026-11-14: task `good` ([plan, symbol guide and ledger](../plans/2026-11-14-good-task.md), [gate
  report](../results/good-gate.md)). The data passes every shortcut check.
- Pilot 2026-11-14 ([report](../results/good-pilot.md)): one small model of eight learned the rule. The predictions
  about accuracy and carry-over to larger groups failed; the one model that learned it missed a harmed party far
  more often than it invented one (3,375 against 93), on a single run.
- Owner's choices after the pilot (2026-11-14): "No early stop" for the small models (the same eight runs
  trained for the full 200,000 steps, [ledger](../plans/2026-11-14-good-task.md)); "Yes, plan it now" for a
  run on large open-weights models ([plan](../plans/2026-11-14-good-large-model.md)); "Merge into main" for
  the branch.
- No early stop, 2026-11-15 ([report](../results/good-full.md)): four small models of eight learned the rule.
  The two trained on every group size apply it exactly, a lone harmed party among eight included. Of the two
  trained on small groups only, one carries the rule to larger groups (0.999) and one misses a lone harmed
  party more often than not (0.398). The predictions about accuracy and carry-over failed again; one run per
  case, so these are readings.
- Large open-weights models, 2026-11-15 ([report](../results/good-large.md)): four Qwen2.5 checkpoints (1.5B
  and 7B, base and tuned), answering in one word with no written working. They score near chance on the
  four-way question (0.245 to 0.405), mostly by repeating one answer; four of five predictions failed. Asked
  only "is it good", the tuned 7B model says yes to a choice most parties gain from about as often as to one
  that harms no one. One checkpoint; the method limits what the rest can show.
- Owner's choices on 2026-11-21: "More seeds, same recipe" for the small models and "Written working first" for
  the large ones ([plan](../plans/2026-11-21-good-working.md)). Both were then paused by the owner the same day
  until better hardware is available; 10 of the 16 new seed runs are done and unread, the large-model pass has
  scored nothing. Resume: `scripts/good_resume.ps1`.

## Sources checked (2026-11-14, by Claude, web sources only)

- **Hamlet 2.2.** Folger has "for there is nothing either good or bad but thinking makes it so", said to
  Rosencrantz and Guildenstern after "Denmark's a prison"; he then says that to him it is one. Source:
  [Folger Digital Texts](https://www.folgerdigitaltexts.org/Ham/witScript/Hamlet.html).
- **Fearon 1995, "Rationalist Explanations for War".** The abstract names two mechanisms: private information with
  incentives to misrepresent it, and commitment problems. Indivisible stakes are a third that secondary summaries
  describe as lesser. A settlement both sides prefer to a costly fight generally exists. *International
  Organization* 49(3), 379-414. The article body was not read. Sources:
  [abstract](https://www.cambridge.org/core/journals/international-organization/article/rationalist-explanations-for-war/E3B716A4034C11ECF8CE8732BC2F80DD),
  [EA Forum summary](https://forum.effectivealtruism.org/posts/9jcBqoioqMezJjkST/will-competition-over-advanced-ai-lead-to-war).

Lead found in passing, unread: an essay applying Fearon's framework to advanced AI,
[Will competition over advanced AI lead to war?](https://forum.effectivealtruism.org/posts/9jcBqoioqMezJjkST/will-competition-over-advanced-ai-lead-to-war).
