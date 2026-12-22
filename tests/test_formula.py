import random

import pytest

from latent_logic.logic import (
    And,
    Atom,
    Implies,
    Not,
    Or,
    ParseError,
    depth,
    entails,
    enumerate_by_depth,
    equivalent,
    parse,
    random_formula,
    render,
)

p, q, r = Atom("p"), Atom("q"), Atom("r")


def test_enumeration_counts():
    levels = enumerate_by_depth(max_depth=2)
    assert [len(l) for l in levels] == [3, 30, 3270]
    flat = [f for l in levels for f in l]
    assert len(set(flat)) == len(flat)
    for d, level in enumerate(levels):
        assert all(depth(f) == d for f in level)


@pytest.mark.parametrize("style", ["symbolic", "ascii"])
def test_render_parse_roundtrip(style):
    rng = random.Random(1)
    for d in range(6):
        for _ in range(50):
            f = random_formula(rng, depth_=d)
            assert depth(f) == d
            assert parse(render(f, style)) == f


def test_parse_examples():
    assert parse("p → q") == Implies(p, q)
    assert parse("¬ (p ∧ q)") == Not(And(p, q))
    assert parse("(p|q)->~r") == Implies(Or(p, q), Not(r))
    with pytest.raises(ParseError):
        parse("p ∧ q ∨ r")
    with pytest.raises(ParseError):
        parse("p $ q")


def test_semantics():
    assert entails([Implies(p, q), p], q)[0]
    ok, cex = entails([Implies(p, q), q], p)
    assert not ok and cex == {"p": False, "q": True}
    assert equivalent(Implies(p, q), Or(Not(p), q))
    assert equivalent(Not(And(p, q)), Or(Not(p), Not(q)))


def test_english_rendering():
    assert render(Implies(p, Not(q)), "english") == "if p then not q"
    assert render(And(Or(p, q), r), "english") == "[ p or q ] and r"


# ------------------------------------------------------------------ constants


def test_const_basics():
    from latent_logic.logic.formula import Const, atoms_of, negations, size, top_connective

    one, zero = Const(True), Const(False)
    assert one.evaluate({}) is True and zero.evaluate({}) is False
    assert depth(one) == 0 and size(one) == 0 and negations(one) == 0
    assert atoms_of(one) == frozenset()
    assert top_connective(one) == "const"
    assert Const(True) == one and Const(True) != Const(False)
    assert Not(zero).evaluate({}) is True
    assert And(one, p).evaluate({"p": False}) is False
    assert equivalent(Or(zero, p), p)


@pytest.mark.parametrize("style", ["symbolic", "ascii", "english"])
def test_const_render(style):
    from latent_logic.logic.formula import Const, tokens

    assert tokens(Const(True), style) == ["1"]
    assert tokens(Const(False), style) == ["0"]
    assert render(Implies(Const(True), Not(Const(False))), style).count("1") == 1


@pytest.mark.parametrize("style", ["symbolic", "ascii"])
def test_const_roundtrip(style):
    from latent_logic.logic.formula import Const

    assert parse("1") == Const(True) and parse("0") == Const(False)
    assert parse("¬ 1") == Not(Const(True))
    assert parse("(p ∧ 0)") == And(p, Const(False))
    rng = random.Random(5)
    seen = 0
    for d in range(5):
        for _ in range(100):
            f = random_formula(rng, depth_=d, const_prob=0.4)
            assert depth(f) == d
            assert parse(render(f, style)) == f
            seen += "1" in render(f, style).split() or "0" in render(f, style).split()
    assert seen > 100
    with pytest.raises(ParseError):
        parse("12")


def test_const_prob_default_is_inert():
    from latent_logic.logic.formula import atoms_of, Const

    rng = random.Random(6)
    a = [render(random_formula(rng, depth_=3)) for _ in range(200)]
    rng = random.Random(6)
    b = [render(random_formula(rng, depth_=3, const_prob=0.0)) for _ in range(200)]
    assert a == b
    assert not any(" 1 " in f"  {s} " or " 0 " in f" {s} " for s in a)


def test_const_smoke_in_walsh_and_proof():
    from latent_logic.logic.formula import Const
    from latent_logic.logic.proof import prove
    from latent_logic.logic.walsh import formula_spectrum

    spec = formula_spectrum(Const(True), ("p", "q"))
    assert spec[frozenset()] == pytest.approx(1.0)
    assert sum(abs(v) for v in spec.values()) == pytest.approx(1.0)
    spec = formula_spectrum(And(p, Const(False)), ("p", "q"))
    assert spec[frozenset()] == pytest.approx(-1.0)
    # proof search treats a constant as an opaque leaf
    assert prove([Implies(p, Const(True)), p], Const(True)).steps_sequential == 1
    assert prove([Const(True)], Const(True)).steps_sequential == 0
