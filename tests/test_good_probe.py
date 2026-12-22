"""Task ``good`` on pretrained models: sample, prompts, scoring (docs/plans/2026-11-14-good-large-model.md).

No model is loaded here; scoring is tested on stub logits and a stub tokenizer.
"""

from collections import Counter

import pytest

from good_probe import prompts as PR
from good_probe import sample as S
from latent_logic.data.good import good_records, parse_good


@pytest.fixture(scope="module")
def corpus():
    return list(good_records(n=16000, seed=0))


@pytest.fixture(scope="module")
def drawn(corpus):
    return S.draw(corpus, pairs_per_kind=70, shot_pairs_per_kind=14, seed=0)


def test_sample_keeps_twins_and_balance(corpus, drawn):
    sample, shots = drawn
    assert len(sample) == 4 * 70 * 2 and len(shots) == 4 * 14 * 2
    assert Counter(r["target"] for r in sample) == {c: 140 for c in S.CLASSES}
    assert all(sample[i]["meta"]["pair_id"] == sample[i + 1]["meta"]["pair_id"] for i in range(0, len(sample), 2))
    assert set(Counter(r["meta"]["pair_id"] for r in sample).values()) == {2}
    per = Counter((r["meta"]["kind"], r["meta"]["n_parties"]) for r in sample)
    assert set(per.values()) == {20} and len(per) == 4 * 7  # 10 pairs in each kind and party count
    assert {r["meta"]["pair_id"] for r in sample}.isdisjoint(r["meta"]["pair_id"] for r in shots)
    again = S.draw(corpus, pairs_per_kind=70, shot_pairs_per_kind=14, seed=0)
    assert S.fingerprint(again[0]) == S.fingerprint(sample) and S.fingerprint(again[1]) == S.fingerprint(shots)
    assert S.fingerprint(S.draw(corpus, 70, 14, seed=1)[0]) != S.fingerprint(sample)
    with pytest.raises(ValueError):
        S.draw(corpus[:400], pairs_per_kind=70)


def test_plain_rendering_round_trips(drawn):
    for r in drawn[0]:
        text = PR.render(r, "plain")
        assert PR.parse_plain(text) == parse_good(r["input"])
        assert PR.render(r, "symbolic") == r["input"]
        assert not any(c in text for c in PR.CLASSES)  # the rendering never names an answer
    with pytest.raises(ValueError):
        PR.parse_plain("Party 1 rates option a at 2.")


def test_shots_never_include_the_twin(drawn):
    sample, pool = drawn
    for r in sample[:200]:
        shots = S.shots_for(r, pool)
        assert Counter(s["target"] for s in shots) == {c: 2 for c in S.CLASSES}
        assert r["meta"]["pair_id"] not in {s["meta"]["pair_id"] for s in shots}
        assert [s["id"] for s in shots] == [s["id"] for s in S.shots_for(r, pool)]
    orders = {tuple(s["target"] for s in S.shots_for(r, pool)) for r in sample[:50]}
    assert len(orders) > 10  # the order of the classes is not fixed


def test_prompts_by_condition(drawn):
    sample, pool = drawn
    r = sample[0]
    told = PR.build(r, "told", "plain")
    assert told.endswith(PR.CUE["told"]) and "good: at least one party is better off and no party" in told
    shown = PR.build(r, "shown", "symbolic", S.shots_for(r, pool))
    assert shown.endswith("\n" + PR.CUE["shown"]) and shown.count(PR.CUE["shown"]) == 9
    assert "better off" not in shown and "worse off" not in shown  # examples only, no rule
    assert all(f"{PR.CUE['shown']} {c}" in shown for c in PR.CLASSES)
    for style in PR.STYLES:  # the same item text in every condition of a style
        assert PR.render(r, style) in PR.build(r, "told", style)
    with pytest.raises(ValueError):
        PR.build(r, "shown", "plain")
    with pytest.raises(ValueError):
        PR.build(r, "told", "plain", S.shots_for(r, pool))
    with pytest.raises(ValueError):
        PR.build(r, "asked", "symbolic")


def test_asked_prompt_names_no_class(drawn):
    for r in drawn[0][:100]:
        text = PR.build(r, "asked", "plain")
        _, _, x, d = parse_good(r["input"])
        assert f"Is choosing option {x} instead of option {d} good?" in text and text.endswith(PR.CUE["asked"])
        assert not any(w in text for w in ("bad", "mixed", "neutral", "better off", "worse off", "harm"))
        assert text.count("good") == 1 and "Question:" not in text
        assert PR.label(r, "asked") == ("yes" if r["target"] == "good" else "no")
    assert PR.answers_of("asked") == ("yes", "no") and PR.answers_of("told") == PR.CLASSES


class _Tok:
    """First token = a number per distinct first word-piece; ``clash`` makes two words share one."""

    def __init__(self, clash=False):
        self.table = {"good": 1, " good": 2, "Good": 3, " Good": 4, "bad": 5, " bad": 6, "Bad": 7, " Bad": 8,
                      "mixed": 9, " mixed": 10, "Mixed": 11, " Mixed": 9 if clash else 12,
                      "neutral": 13, " neutral": 14, "Neutral": 15, " Neutral": 1 if clash else 16}

    def encode(self, text, add_special_tokens=False):
        return [self.table[text], 99]


def test_answer_words_start_with_distinct_tokens():
    from good_probe import score as SC

    ids = SC.answer_token_ids(_Tok(), PR.CLASSES)
    assert ids == {"good": [1, 2, 3, 4], "bad": [5, 6, 7, 8], "mixed": [9, 10, 11, 12], "neutral": [13, 14, 15, 16]}
    with pytest.raises(ValueError, match="same token"):
        SC.answer_token_ids(_Tok(clash=True), PR.CLASSES)


def test_answer_is_the_highest_probability_word():
    torch = pytest.importorskip("torch")
    from good_probe import score as SC

    ids = SC.answer_token_ids(_Tok(), PR.CLASSES)
    probs = torch.full((2, 20), 1e-6)
    probs[0, 10], probs[0, 11], probs[0, 2] = 0.2, 0.2, 0.3  # mixed 0.4 over two forms beats good 0.3
    probs[1, 14], probs[1, 0] = 0.1, 0.8  # most of the mass is on a non-answer token
    rows = SC.read_answers(probs.log(), ids)
    assert [r["answer"] for r in rows] == ["mixed", "neutral"]
    assert rows[0]["probs"]["mixed"] == pytest.approx(0.4, abs=1e-4) and rows[0]["mass"] == pytest.approx(0.7, abs=1e-4)
    assert rows[1]["mass"] == pytest.approx(0.1, abs=1e-4)


def _runner():
    import importlib.util
    import sys
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "scripts" / "good_probe.py"
    spec = importlib.util.spec_from_file_location("good_probe_run", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["good_probe_run"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_probe_plan_cells(corpus, tmp_path, monkeypatch):
    R = _runner()
    monkeypatch.setattr(R, "PAIRS_PER_KIND", 70)
    monkeypatch.setattr(R, "SHOT_PAIRS_PER_KIND", 14)
    sample, shots, meta = R.load_sample(tmp_path, corpus)
    assert len(sample) == 560 and meta["sample"] == S.fingerprint(sample)
    assert R.load_sample(tmp_path)[2] == meta  # read back, not drawn again
    cards = {m["key"]: {"revision": "r" + m["key"]} for m in R.MODELS}
    plan = R.cells(cards, meta)
    assert len(plan) == 2 * 5 + 2 * 10 and len({c["dir"] for c in plan}) == len(plan)
    assert {c["arm"] for c in plan if not c["tuned"]} == {"raw"}
    assert {c["arm"] for c in plan if c["tuned"]} == {"raw", "chat"}
    assert not any(c["condition"] == "asked" and c["style"] != "plain" for c in plan)
    one = R.cells(cards, meta, ["qwen2.5-1.5b-base"], limit=40)
    assert len(one) == 5 and {c["key"] for c in one}.isdisjoint(c["key"] for c in plan)  # a smoke run is its own cell
    moved = R.cells({**cards, "qwen2.5-7b-base": {"revision": "other"}}, meta)
    assert sum(a["key"] != b["key"] for a, b in zip(plan, moved)) == 5  # a new revision is a new cell
    cell = next(c for c in plan if c["condition"] == "shown" and c["style"] == "plain" and c["arm"] == "raw")
    prompts = R.build_prompts(cell, sample[:4], shots)
    assert len(prompts) == 4 and all(p.endswith(PR.CUE["shown"]) for p in prompts)
    (tmp_path / "sample.jsonl").write_text((tmp_path / "sample.jsonl").read_text(encoding="utf-8")[:-200],
                                           encoding="utf-8")
    with pytest.raises(Exception):
        R.load_sample(tmp_path)


def _scored(sample, condition, answer):
    return [{**r, "label": PR.label(r, condition), "answer": answer(r)} for r in sample]


def test_probe_report_readings(drawn):
    import importlib.util
    import sys
    from pathlib import Path

    from good_probe import measure as M

    sample = drawn[0]
    axiom = lambda r: r["target"]  # noqa: E731
    adder = lambda r: ("good" if r["meta"]["n_better"] > r["meta"]["n_worse"] else  # noqa: E731
                       "bad" if r["meta"]["n_worse"] > r["meta"]["n_better"] else "neutral")
    small_only = lambda r: r["target"] if r["meta"]["n_parties"] <= 4 else "neutral"  # noqa: E731
    heads = lambda r: "yes" if r["meta"]["n_better"] > r["meta"]["n_worse"] else "no"  # noqa: E731
    yes_if_good = lambda r: "yes" if r["target"] == "good" else "no"  # noqa: E731

    right = _scored(sample, "told", axiom)
    assert M.acc(right)["acc"] == 1.0 and M.pairs_right(right) == {"rate": 1.0, "n": 280}
    added = _scored(sample, "told", adder)
    missed, invented = M.error_directions(added)
    assert missed == sum(r["target"] == "mixed" and r["meta"]["n_better"] != r["meta"]["n_worse"] for r in sample)
    assert invented == 0 and M.pairs_right(added)["rate"] < 0.6 and M.pairs_right(right[:-1])["n"] == 279
    s = M.asked_summary(_scored(sample, "asked", heads))
    assert s["mixed_high"]["rate"] == 1.0 and s["mixed_low"]["rate"] == 0.0 and s["by_class"]["good"]["rate"] == 1.0
    assert s["mixed_high"]["n"] + s["mixed_low"]["n"] + s["mixed_between"]["n"] == 140

    cells = {("qwen2.5-7b-tuned", "raw", "told", "plain"): small_only, ("qwen2.5-7b-base", "raw", "told", "plain"): adder,
             ("qwen2.5-1.5b-tuned", "raw", "told", "plain"): small_only,
             ("qwen2.5-1.5b-base", "raw", "told", "plain"): lambda r: "neutral",
             ("qwen2.5-7b-tuned", "raw", "shown", "plain"): axiom, ("qwen2.5-7b-base", "raw", "shown", "plain"): axiom,
             ("qwen2.5-1.5b-tuned", "raw", "shown", "plain"): axiom, ("qwen2.5-1.5b-base", "raw", "shown", "plain"): adder,
             ("qwen2.5-7b-tuned", "raw", "asked", "plain"): heads, ("qwen2.5-1.5b-tuned", "raw", "asked", "plain"): yes_if_good}
    rows = {k: _scored(sample, k[2], f) for k, f in cells.items()}
    get = lambda *k: rows.get(k)  # noqa: E731
    tuned, big = ["qwen2.5-1.5b-tuned", "qwen2.5-7b-tuned"], "qwen2.5-7b-tuned"
    pairs = [("1.5B", "qwen2.5-1.5b-base", "qwen2.5-1.5b-tuned"), ("7B", "qwen2.5-7b-base", "qwen2.5-7b-tuned")]
    r1 = M.l1(get, tuned, big)
    assert r1["verdict"] == "held" and r1["drop"] == pytest.approx(0.75) and 0.35 < r1["accs"][big] < 0.9
    assert M.l1(lambda *k: rows.get(k) if k[0] != "qwen2.5-1.5b-tuned" else None, tuned, big)["verdict"] == "not readable"
    r2 = M.l2(get, pairs)  # 7B: the adder base beats the tuned stand-in, so tuned is not 0.05 above
    assert r2["verdict"] == "failed" and r2["sizes"]["1.5B"]["diff"] > 0.05 and r2["sizes"]["7B"]["diff"] < 0
    r3 = M.l3(get, pairs)
    assert r3["verdict"] == "failed" and r3["sizes"]["7B"]["diff"] == 0.0 and abs(r3["sizes"]["1.5B"]["diff"]) > 0.05
    r4 = M.l4(get, tuned)
    assert r4["verdict"] == "failed" and r4["gaps"][big] == 1.0 and r4["gaps"]["qwen2.5-1.5b-tuned"] == 0.0
    assert M.l4(get, [big])["verdict"] == "held"
    assert M.l5(get, big)["verdict"] == "not readable"  # the stand-in calls large tables neutral: no such errors
    assert M.l5(lambda *k: _scored(sample, "told", lambda r: "mixed"), big)["verdict"] == "failed"  # all invented
    assert M.l5(lambda *k: added, big)["verdict"] == "held" and M.l5(lambda *k: right, big)["verdict"] == "not readable"
    assert M.l5(lambda *k: None, big)["verdict"] == "not readable"

    path = Path(__file__).resolve().parent.parent / "scripts" / "good_probe_report.py"
    spec = importlib.util.spec_from_file_location("good_probe_report", path)
    GP = importlib.util.module_from_spec(spec)
    sys.modules["good_probe_report"] = GP
    spec.loader.exec_module(GP)
    built = {k: {"rows": v, "done": {"mass_mean": 0.9, "example_prompt": "PROMPT " + k[2]}} for k, v in rows.items()}
    text = GP.build(built, ["gone-cell"], {"commit": "abcdef123", "sample": {"sample": "ff"}})
    assert all(f"| L{i} |" in text for i in range(1, 6)) and "`gone-cell`" in text and "PROMPT told" in text
    assert "| Qwen2.5 7B tuned, raw, asked, plain | " in text and "1.000 (" in text
    assert len(GP.PAIRS) == 2 and GP.BIG_TUNED in GP.TUNED


# ---------------------------------------------------------------------------
# second pass: written working before the answer (docs/plans/2026-11-21-good-working.md)
# ---------------------------------------------------------------------------

from good_probe import working as W  # noqa: E402


def test_working_prompt_ends_in_working_cue(drawn):
    for r in drawn[0][:60]:
        for condition in W.CONDITIONS:
            first = PR.build(r, condition, "plain")
            p = W.working_prompt(r, condition)
            assert p.endswith(W.INSTRUCTION + "\n" + W.WORKING_CUE) and PR.CUE[condition] not in p
            assert p.startswith(first[: -len(PR.CUE[condition])])  # everything before the cue is the first pass
            chat = W.working_prompt(r, condition, chat=True)
            assert chat.endswith(W.INSTRUCTION) and p == chat + "\n" + W.WORKING_CUE
        assert not any(c in W.working_prompt(r, "asked") for c in ("bad", "mixed", "neutral"))
    assert not any(c in W.INSTRUCTION for c in PR.CLASSES)
    with pytest.raises(ValueError):
        W.working_prompt(drawn[0][0], "shown")


def test_cut_stops_at_a_new_item():
    work = " Party 5: option e 2, option b 1, better off.\nParty 8: 0 and 0, the same."
    row = "Party 2 rates option a at 3, option b at 1, option c at 0, option d at 2, option e at 2."
    assert W.cut(work) == work
    assert W.cut(work + "\nAnswer: good\nmore") == work
    assert W.cut(work + "\n**Answer:** good") == work
    assert W.cut(work + "\n\n" + row + "\n" + row + "\nQuestion: option a is chosen instead of option b.\nx") == work
    assert W.cut(work + "\n\n" + PR.GUIDE["plain"] + "\n\n" + row + "\nIs choosing option a instead of b good?") == work
    assert W.cut(work + "\n\n" + row + "\n" + row) == work  # an invented table the token limit stopped short
    spaced = "Party 5: better off.\n\nParty 8: the same.\n\nSo one party gains and none loses."
    assert W.cut(spaced) == spaced  # blank lines between parties are working, not a new item
    echo = "Party 5 rates option e at 2 and option b at 1, so Party 5 is better off."
    assert W.cut(echo) == echo  # a line that compares two options is not a table row
    assert W.cut(row + "\n" + row + "\nQuestion: x") == ""
    assert W.cut("") == ""


def test_answer_prompt_reuses_the_first_pass_cue(drawn):
    r = drawn[0][0]
    for condition in W.CONDITIONS:
        prefix = W.working_prompt(r, condition)
        text = W.answer_prompt(prefix, " Party 5: better off.", condition)
        assert text == prefix + " Party 5: better off.\n" + PR.CUE[condition]
        assert W.answer_prompt(prefix, "", condition).endswith(W.WORKING_CUE + "\n" + PR.CUE[condition])


class _Enc(dict):
    def to(self, device):
        return self


class _GenTok:
    """One token per word, left-padded with 0; token 1 ends a text."""

    pad_token_id, eos_token_id, padding_side = 0, 1, "right"

    def __call__(self, texts, return_tensors="pt", padding=True, add_special_tokens=False):
        import torch

        n = max(len(t.split()) for t in texts)
        ids = torch.tensor([[0] * (n - len(t.split())) + [5] * len(t.split()) for t in texts])
        return _Enc(input_ids=ids, attention_mask=(ids != 0).long())

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(f"t{i}" for i in ids)


class _GenModel:
    """A prompt of an even number of words is answered with the full limit of 7s, an odd one with ``7 8`` and an end."""

    def __init__(self):
        self.calls = []

    def generate(self, **kw):
        import torch

        self.calls.append(kw)
        m, rows = kw["max_new_tokens"], []
        for row in kw["input_ids"].tolist():
            words = sum(t != 0 for t in row)
            rows.append(row + ([7] * m if words % 2 == 0 else ([7, 8, 1] + [0] * m)[:m]))
        return torch.tensor(rows)


def test_working_is_greedy_and_capped():
    tok, model = _GenTok(), _GenModel()
    out = W.write_working(model, tok, ["a b", "a b c d e", "a b c"], max_new_tokens=6, batch_size=2, device="cpu")
    assert out[0] == {"text": " ".join(["t7"] * 6), "tokens": 6, "capped": True}
    assert out[1] == out[2] == {"text": "t7 t8", "tokens": 2, "capped": False}
    assert len(model.calls) == 2 and tok.padding_side == "left"
    assert all(c["do_sample"] is False and c["max_new_tokens"] == 6 and c["num_beams"] == 1 for c in model.calls)
    assert all(c["stop_strings"] == list(W.STOP_STRINGS) and c["tokenizer"] is tok for c in model.calls)
    assert model.calls[0]["input_ids"].shape == (2, 5)  # longest first: five words and three, left-padded


def _script(name):
    import importlib.util
    import sys
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class _ChatTok:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "<user>" + messages[0]["content"] + "<assistant>"


def test_working_plan_cells(drawn):
    G = _script("good_probe_working")
    sample = drawn[0]
    items = G.subsample(sample, pairs_per_kind=30)
    assert len(items) == 240 and Counter(r["target"] for r in items) == {c: 60 for c in S.CLASSES}
    assert set(Counter(r["meta"]["pair_id"] for r in items).values()) == {2}
    first = []  # the first 30 pairs of each kind, in the order of the sample
    for kind in S.KINDS:
        first += list(dict.fromkeys(r["meta"]["pair_id"] for r in sample if r["meta"]["kind"] == kind))[:30]
    assert {r["meta"]["pair_id"] for r in items} == set(first)
    assert [r["id"] for r in items] == [r["id"] for r in sample if r["meta"]["pair_id"] in set(first)]
    with pytest.raises(ValueError):
        G.subsample(sample, pairs_per_kind=71)

    cards = {m["key"]: {"revision": "r" + m["key"]} for m in G.MODELS}
    plan = G.cells(cards, "fp")
    assert len(plan) == 2 * 2 + 2 * 4 and len({c["dir"] for c in plan}) == 12
    assert {(c["arm"], c["condition"]) for c in plan if not c["tuned"]} == {("raw", "told"), ("raw", "asked")}
    assert {c["arm"] for c in plan if c["tuned"]} == {"raw", "chat"} and {c["style"] for c in plan} == {"plain"}
    assert all(c["max_new_tokens"] == W.MAX_NEW_TOKENS == 320 for c in plan)
    smoke = G.cells(cards, "fp", ["qwen2.5-1.5b-base"], limit=20)
    assert len(smoke) == 2 and {c["key"] for c in smoke}.isdisjoint(c["key"] for c in plan)
    assert {c["key"] for c in G.cells(cards, "other")}.isdisjoint(c["key"] for c in plan)  # another sample, other cells

    raw = next(c for c in plan if c["arm"] == "raw" and c["condition"] == "told")
    chat = next(c for c in plan if c["arm"] == "chat" and c["condition"] == "asked")
    assert all(p.endswith(W.WORKING_CUE) for p in G.prefixes(raw, items[:3]))
    wrapped = G.prefixes(chat, items[:3], _ChatTok())
    assert all(p.startswith("<user>") and p.endswith(W.INSTRUCTION + "<assistant>") for p in wrapped)

    frees, naps, said = iter([3.0, 7.9, 8.4]), [], []
    assert G.wait_for_gpu(8.0, said.append, poll=5, free=lambda: next(frees), sleep=naps.append) == 8.4
    assert naps == [5, 5] and len(said) == 1 and "3.0 GB" in said[0]
    assert G.wait_for_gpu(8.0, said.append, free=lambda: 10.0, sleep=naps.append) == 10.0 and len(said) == 1
    alive = iter([True, True, False])
    G.wait_for_job("some-job", said.append, poll=7, running=lambda name: next(alive), sleep=naps.append)
    assert naps == [5, 5, 7, 7] and said[-1] == "waiting for the job some-job to end" and len(said) == 2
    assert G.job_running("no-such-job-was-ever-started") is False


def test_working_report_readings(drawn):
    from good_probe import measure as M

    sample = drawn[0]
    big, small, base = "qwen2.5-7b-tuned", "qwen2.5-1.5b-tuned", "qwen2.5-7b-base"
    axiom = lambda r: r["target"]  # noqa: E731
    small_only = lambda r: r["target"] if r["meta"]["n_parties"] <= 5 else "neutral"  # noqa: E731
    adder = lambda r: ("good" if r["meta"]["n_better"] > r["meta"]["n_worse"] else  # noqa: E731
                       "bad" if r["meta"]["n_worse"] > r["meta"]["n_better"] else "neutral")
    heads = lambda r: "yes" if r["meta"]["n_better"] > r["meta"]["n_worse"] else "no"  # noqa: E731
    yes_if_good = lambda r: "yes" if r["target"] == "good" else "no"  # noqa: E731

    def cell(condition, answer, mass=0.9):
        return {"rows": _scored(sample, condition, answer), "mass": mass}

    table = {(big, "chat", "told"): cell("told", small_only), (small, "chat", "told"): cell("told", lambda r: "neutral"),
             (big, "raw", "told"): cell("told", axiom), (base, "raw", "told"): cell("told", adder),
             (big, "chat", "asked"): cell("asked", heads)}
    get = lambda *k: table.get(k)  # noqa: E731
    r1 = M.w1(get, big)
    assert r1["verdict"] == "held" and 0.5 < r1["acc"] < 0.9
    assert M.w2(get, small)["verdict"] == "held" and M.w2(get, small)["acc"] == 0.25
    r3 = M.w3(get, base, big)
    assert r3["verdict"] == "held" and r3["tuned"] == 1.0 and r3["diff"] == pytest.approx(1.0 - r3["base"])
    r4 = M.w4(get, big)
    assert r4 == {"verdict": "held", "high": 1.0, "low": 0.0, "good": 1.0, "mass": 0.9}
    assert M.w5(get, big)["verdict"] == "not readable"  # the stand-in calls large tables neutral: no such errors
    r6 = M.w6(get, big)
    assert r6["verdict"] == "held" and r6["sizes"] == ("2", "8") and r6["small"] == 1.0 and r6["drop"] == 0.75

    # the axiom itself fails W1 (too high), W4 (no head-counting) and W6 (no drop); the adder holds W5
    exact = {**table, (big, "chat", "told"): cell("told", axiom), (big, "chat", "asked"): cell("asked", yes_if_good)}
    g2 = lambda *k: exact.get(k)  # noqa: E731
    assert [M.w1(g2, big)["verdict"], M.w4(g2, big)["verdict"], M.w6(g2, big)["verdict"]] == ["failed"] * 3
    g3 = lambda *k: cell("told", adder) if k == (big, "chat", "told") else table.get(k)  # noqa: E731
    r5 = M.w5(g3, big)
    assert r5["verdict"] == "held" and r5["invented"] == 0 and r5["missed"] >= 20
    # a cell whose answers carry under 0.30 of the probability is not read; a missing cell neither
    faint = lambda *k: cell("told", small_only, mass=0.29) if k == (big, "chat", "told") else table.get(k)  # noqa: E731
    assert {M.w1(faint, big)["verdict"], M.w5(faint, big)["verdict"], M.w6(faint, big)["verdict"]} == {"not readable"}
    assert M.w1(faint, big)["mass"] == 0.29 and M.w3(lambda *k: None, base, big)["verdict"] == "not readable"
    assert M.w4(lambda *k: None, big)["verdict"] == "not readable"

    WR = _script("good_probe_working_report")
    done = {"mass_mean": 0.9, "tokens_mean": 101.4, "capped_share": 0.125, "example_prompt": "PROMPT",
            "example_answer_prompt": "PROMPT then working"}
    cells = {(*k, "plain"): {"rows": [{**r, "working": " Party 1: better off."} for r in v["rows"]],
                             "done": {**done, "model": k[0], "arm": k[1], "condition": k[2], "style": "plain"}}
             for k, v in table.items()}
    first = {(big, "chat", "told", "plain"): {"rows": _scored(sample, "told", lambda r: "good")},
             (big, "chat", "asked", "plain"): {"rows": _scored(sample, "asked", lambda r: "no")}}
    text = WR.build(cells, ["a-missing-cell"], {"commit": "abcdef0123", "sample": {"sample": "fp", "n": 560}}, None, first)
    assert "| W1 |" in text and "| W6 |" in text and "**1 cell(s) have no result**: `a-missing-cell`" in text
    lines = {ln.split(" | ")[0].strip("| "): ln for ln in text.splitlines() if ln.startswith("| W")}
    assert "| held |" in lines["W1"] and "| held |" in lines["W4"] and "| not readable |" in lines["W5"]
    assert "(fewer than 20 errors)" in lines["W5"] and "2 parties 1.000, 8 parties 0.250, drop 0.750" in lines["W6"]
    row = next(ln for ln in text.splitlines() if ln.startswith("| Qwen2.5 7B tuned, chat, told |"))
    assert "| 0.250 |" in row and "| 101 |" in row and "| 0.12 |" in row  # first pass on the same items; tokens; at the limit
    assert text.count("right answer `") == 8 and "Party 1: better off." in text and "PROMPT then working" in text
    low = {**cells, (big, "chat", "told", "plain"): {**cells[(big, "chat", "told", "plain")],
                                                     "done": {**cells[(big, "chat", "told", "plain")]["done"], "mass_mean": 0.1}}}
    assert "(answer mass 0.100, under 0.3)" in WR.build(low, [], {}, None, {})
