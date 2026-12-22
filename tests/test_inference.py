import random

import pytest

from latent_logic.logic import RULES, chain, minimal_pair
from latent_logic.logic.formula import atoms_of
from latent_logic.logic.inference import atomic_substitutions


@pytest.mark.parametrize("rule", RULES, ids=lambda r: r.name)
def test_atomic_rules_valid_and_shadows_invalid(rule):
    for sub in atomic_substitutions(rule):
        valid, shadow = minimal_pair(rule, sub, "x", random.Random(0))
        assert valid.valid, (rule.name, sub)
        assert valid.proof_depth == 1
        assert not shadow.valid, (rule.name, sub)
        assert shadow.counterexample is not None
        assert shadow.proof_depth is None


def test_minimal_pairs_share_premise_order_and_length():
    rng = random.Random(3)
    for rule in RULES:
        sub = atomic_substitutions(rule)[0]
        v, s = minimal_pair(rule, sub, "x", rng)
        assert len(v.premises) == len(s.premises)


@pytest.mark.parametrize("kind", ["mp", "mt"])
@pytest.mark.parametrize("k", [1, 2, 3, 5, 8])
def test_chains(kind, k):
    for d in (0, 2):
        good = chain(k, kind, distractors=d, rng=random.Random(k))
        assert good.valid and good.proof_depth == k
        assert len(good.premises) == k + 1 + d
        for i in range(k):
            bad = chain(k, kind, broken_at=i, distractors=d, rng=random.Random(k))
            assert not bad.valid and bad.proof_depth is None
            # breaking a link permutes tokens within one premise only
            assert sorted(map(str, good.premises)) != sorted(map(str, bad.premises))
            assert len(bad.premises) == len(good.premises)


def test_mt_chains_carry_more_negation_than_mp():
    mp, mt = chain(4, "mp"), chain(4, "mt")
    assert mp.n_negations == 0
    assert mt.n_negations == 2
    assert mp.proof_depth == mt.proof_depth == 4


def _chain_cases(n):
    """Seeded pairs of items per chain family: (valid, broken) built from identically seeded rngs."""
    from latent_logic.logic.inference import flip_chain

    outer = random.Random(11)
    for j in range(n):
        k, d = outer.randint(1, 6), outer.randint(0, 2)
        seed = outer.random()
        kind = ("mp", "mt", "contra", "flip")[j % 4]
        if kind == "flip":
            flips = [outer.random() < 0.5 for _ in range(k)]
            start = outer.random() < 0.5
            yield (flip_chain(k, flips, start, False, max(d, 1), random.Random(seed)),
                   flip_chain(k, flips, start, True, max(d, 1), random.Random(seed)))
        else:
            contra = tuple(sorted(outer.sample(range(k), outer.randint(0, k)))) if kind == "contra" else ()
            b = outer.randrange(k)
            yield (chain(k, kind, None, d, random.Random(seed), contra=contra),
                   chain(k, kind, b, d, random.Random(seed), contra=contra))


def test_chain_atom_assignment_is_random_and_shared_by_pair_members():
    from collections import Counter

    from latent_logic.logic.inference import _CHAIN_POOL

    first, n = Counter(), 2000
    for good, bad in _chain_cases(n):
        assert good.extra["atoms"] == bad.extra["atoms"]  # the pair differs only in the broken link
        atoms = good.extra["atoms"]
        assert len(set(atoms)) == len(atoms) == good.extra["k"] + 1 and set(atoms) <= set(_CHAIN_POOL)
        first[atoms[0]] += 1
    share = 1 / len(_CHAIN_POOL)
    assert set(first) == set(_CHAIN_POOL)
    assert max(first.values()) / n < 2 * share, first


def test_chain_distractors_use_remaining_pool_letters():
    for good, _ in _chain_cases(200):
        k, d = good.extra["k"], good.extra["distractors"]
        used = set().union(*(atoms_of(p) for p in good.premises))
        assert len(used) == k + 1 + 2 * d and set(good.extra["atoms"]) <= used
