import random
import re

import pytest

from latent_logic.data import GENERATORS
from latent_logic.logic import RULES, chain, entails, instantiate, parse, random_formula
from latent_logic.logic.formula import And, Atom, Implies, Not, Or
from latent_logic.logic.inference import atomic_substitutions
from latent_logic.logic.proof import _subformulas
from latent_logic.logic.proof import ProofResult, prove

TURNSTILE = "⊢"
p, q, r, s = (Atom(x) for x in "pqrs")


def _parse_record(rec: dict):
    left, right = re.split(r" (?:⊢|\|-) ", rec["input"])  # ascii style writes the turnstile as |-
    premises = [parse(part) for part in left.split(",")]
    return premises, parse(right)


def test_premise_conclusion_needs_zero_steps():
    res = prove([Implies(p, q), p], p)
    assert res == ProofResult(steps_sequential=0, depth_parallel=0)


def test_single_rule_instances_take_one_step():
    recs = [rec for rec in GENERATORS["validity"](mode="atomic", style="ascii")
            if rec["target"] == "valid"]
    assert len(recs) >= len(RULES)
    for rec in recs:
        premises, conclusion = _parse_record(rec)
        res = prove(premises, conclusion)
        assert res is not None, rec["input"]
        assert (res.steps_sequential, res.depth_parallel) == (1, 1), rec["input"]


def test_single_rule_instances_via_instantiate():
    for rule in RULES:
        for sub in atomic_substitutions(rule):
            inst = instantiate(rule, sub)
            res = prove(inst.premises, inst.conclusion)
            assert res is not None and res.steps_sequential == 1, (rule.name, sub)


@pytest.mark.parametrize("kind", ["mp", "mt"])
@pytest.mark.parametrize("k", range(1, 7))
def test_chain_k_takes_k_steps(k, kind):
    for distractors in (0, 2):
        inst = chain(k, kind, distractors=distractors, rng=random.Random(k))
        res = prove(inst.premises, inst.conclusion)
        assert res is not None
        assert res.steps_sequential == k
        assert res.depth_parallel == k  # a chain is sequential: DAG depth equals length


def test_broken_chain_is_not_provable():
    for kind in ("mp", "mt"):
        inst = chain(3, kind, broken_at=1)
        assert not inst.valid
        assert prove(inst.premises, inst.conclusion) is None


def test_cap_returns_none_above_cap():
    inst = chain(4, "mp")
    assert prove(inst.premises, inst.conclusion, cap=3) is None
    assert prove(inst.premises, inst.conclusion, cap=4).steps_sequential == 4


def test_depth_parallel_can_be_less_than_steps():
    # (p&q) from p,q; (r&s) from r,s; ((p&q)&(r&s)) -- 3 steps, DAG depth 2
    goal = And(And(p, q), And(r, s))
    res = prove([p, q, r, s], goal)
    assert res == ProofResult(steps_sequential=3, depth_parallel=2)


def test_hypothetical_syllogism_never_lengthens_the_mp_chain():
    # Modus-ponens chaining only: p, p->q, q->r |- r takes two applications.
    mp_only = prove([p, Implies(p, q), Implies(q, r)], r)
    assert mp_only == ProofResult(2, 2)
    # Adding p->r as an admissible formula (a disjunct of an unrelated extra premise)
    # opens the route HS (p->q, q->r |- p->r) then MP: also 2 steps. More routes may
    # never make the minimal proof longer.
    with_hs = prove([p, Implies(p, q), Implies(q, r), Or(Implies(p, r), s)], r)
    assert with_hs is not None
    assert with_hs.steps_sequential <= mp_only.steps_sequential
    assert with_hs.depth_parallel <= mp_only.depth_parallel
    # When the goal is itself an implication, HS is the only short route: one step
    # versus no MP route at all.
    assert prove([Implies(p, q), Implies(q, r)], Implies(p, r)) == ProofResult(1, 1)


def test_commutative_matching_of_and_or():
    assert prove([And(p, q)], q) == ProofResult(1, 1)
    assert prove([And(p, q)], p) == ProofResult(1, 1)
    assert prove([Or(q, p), Not(p)], q) == ProofResult(1, 1)
    assert prove([Or(p, q), Not(q)], p) == ProofResult(1, 1)
    # nested: simplification inside a disjunctive syllogism premise
    # (conclusion And(r,q) is built exactly as written by conjunction: DS, simp, simp, conj)
    assert prove([Or(And(q, r), p), Not(p)], And(r, q)).steps_sequential == 4
    assert prove([Or(And(q, r), p), Not(p)], And(q, r)).steps_sequential == 1
    # resolution with swapped disjuncts on both premises
    assert prove([Or(q, p), Or(r, Not(p))], Or(q, r)).steps_sequential == 1


def test_implication_is_not_commutative():
    # q->p, q  |-  p would be affirming the consequent from p->q; MP must not fire with swapped order
    assert prove([Implies(p, q), q], p) is None
    assert prove([Implies(p, q), Not(p)], Not(q)) is None


def test_implication_chain_counts_unchanged_by_commutativity():
    assert prove([Implies(p, q), Implies(q, r)], Implies(p, r)).steps_sequential == 1
    assert prove([p, Implies(p, q), Implies(q, r)], r) == ProofResult(2, 2)


def test_tie_break_prefers_shallowest_among_minimal_step_proofs():
    # Goal q. Premises: (q|r)&~r  and  r|(q&s).
    #   proof A: simp (q|r); simp ~r; DS -> q                    3 steps, DAG depth 2
    #   proof B: simp ~r; DS on r|(q&s) -> q&s; simp -> q        3 steps, DAG depth 3
    # No 2-step proof exists, so both are minimal; the shallower (depth 2) must be reported.
    prem = [And(Or(q, r), Not(r)), Or(r, And(q, s))]
    res = prove(prem, q)
    assert res == ProofResult(steps_sequential=3, depth_parallel=2)
    # Only the deep proof exists once the first premise is cut down to ~r.
    deep = prove([Not(r), Or(r, And(q, s))], q)
    assert deep == ProofResult(steps_sequential=2, depth_parallel=2)
    # a four-atom conjunction built balanced (depth 2) rather than left-deep (depth 3)
    assert prove([p, q, r, s], And(And(p, q), And(r, s))) == ProofResult(3, 2)
    assert prove([p, q, r, s], And(And(And(p, q), r), s)) == ProofResult(3, 3)


def test_none_does_not_mean_invalid():
    assert prove([Or(q, r), Not(q), Not(r)], p) is None
    assert entails([Or(q, r), Not(q), Not(r)], p)[0]
    assert prove([Not(Not(p))], p) is None
    assert entails([Not(Not(p))], p)[0]
    assert prove([p], Implies(q, q)) is None
    assert entails([p], Implies(q, q))[0]


def test_negation_rules():
    assert prove([Implies(p, q), Not(q)], Not(p)).steps_sequential == 1
    assert prove([Or(p, q), Not(p)], q).steps_sequential == 1
    # reductio
    assert prove([Implies(p, q), Implies(p, Not(q))], Not(p)).steps_sequential == 1


def test_valid_but_not_derivable_is_none():
    # tautology-style entailment no rule reaches: p |- p (premise) is 0, but q->q from nothing is not derivable
    assert prove([p], Implies(q, q)) is None


def test_proved_implies_entailed():
    rng = random.Random(20261024)
    atoms = ("p", "q", "r")
    n_proved = 0
    for _ in range(2000):
        premises = [random_formula(rng, atoms, rng.randint(0, 2)) for _ in range(rng.randint(1, 3))]
        conclusion = random_formula(rng, atoms, rng.randint(0, 2))
        if rng.random() < 0.7:  # bias towards derivable goals: a part of a premise, or its negation
            part = rng.choice([x for pr in premises for x in _subformulas(pr)])
            conclusion = part if rng.random() < 0.5 else Not(part)
        res = prove(premises, conclusion)
        if res is None:
            continue
        if res.steps_sequential >= 1:
            n_proved += 1
        assert entails(premises, conclusion)[0], (premises, conclusion)
        assert 0 <= res.steps_sequential <= 6
        assert res.depth_parallel <= res.steps_sequential
    # random draws rarely prove anything non-trivially; also exercise structured proofs
    for _ in range(300):
        k = rng.randint(1, 6)
        inst = chain(k, rng.choice(["mp", "mt"]), distractors=rng.randint(0, 2), rng=rng)
        res = prove(inst.premises, inst.conclusion)
        assert res is not None and entails(inst.premises, inst.conclusion)[0]
    assert n_proved >= 150  # proofs with >= 1 step (211 observed with this seed); guards a vacuous soundness check
