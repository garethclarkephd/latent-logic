"""Tier 1 task 2: vocabulary, encoding, splits and batches (src/latent_logic/train/data.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from latent_logic.data.io import read_jsonl  # noqa: E402
from latent_logic.train import data as D  # noqa: E402

PILOT = [("evaluate", "fh", None), ("evaluate", "fn", None), ("evaluate", "de", None),
         ("compose", "id", "R0"), ("compose", "ex", "R0"), ("compose", "id", "Z2"), ("compose", "ex", "Z2")]
IDS = [f"{t}-{s}-{r}" for t, s, r in PILOT]


@pytest.fixture(scope="module")
def quick_corpora():
    return {t: D.read_corpus(t, quick=True)[0] for t in D.TASKS}


# ------------------------------------------------------------------ vocab and encoding


def test_vocab_layout_and_json_round_trip(quick_corpora):
    v = D.Vocab.build(quick_corpora["evaluate"])
    assert v.tokens[:3] == ["<pad>", "<bos>", "<sep>"]
    inputs = sorted({t for r in quick_corpora["evaluate"] for t in r["input"].split(" ")})
    assert v.tokens[3:] == inputs  # answers 0 / 1 are input tokens already: not repeated
    assert v.answers == ["0", "1"] and v.answer_ids == [v.index["0"], v.index["1"]]
    again = D.Vocab.from_json(v.to_json())
    assert again.tokens == v.tokens and again.answers == v.answers and again.index == v.index

    c = D.Vocab.build(quick_corpora["compose"])
    assert c.answers == ["invalid", "valid"]
    assert c.tokens[-2:] == ["invalid", "valid"]  # answer tokens not among the inputs come last
    assert c.tokens[3:-2] == sorted({t for r in quick_corpora["compose"] for t in r["input"].split(" ")})


def test_vocab_rejects_unknown_answer():
    with pytest.raises(ValueError):
        D.Vocab(["<pad>", "<bos>", "<sep>", "a"], ["b"])


def _round_trip(records, vocab):
    for r in records:
        ids, sep = vocab.encode(r)
        assert vocab.decode(ids) == ["<bos>", *r["input"].split(" "), "<sep>"]
        assert sep == len(ids) - 1 and ids[sep] == vocab.index["<sep>"]
        assert vocab.answers[vocab.label(r)] == r["target"]


@pytest.mark.parametrize("task", D.TASKS)
def test_encode_round_trip(task, quick_corpora):
    recs = quick_corpora[task]
    _round_trip(recs[:: max(1, len(recs) // 1000)][:1000], D.Vocab.build(recs))


@pytest.mark.parametrize("task, rungs", [("evaluate", [None]), ("compose", ["R0", "Z2"])])
def test_full_corpus_dims_and_round_trip(task, rungs):
    """The full pilot corpora (cached under data/tier1 after the first generation, about 30 s each):
    measured dimensions, and a 1,000-record round trip per corpus."""
    path, _ = D.generate_corpus(task, quick=False)
    for rung in rungs:
        toks: set[str] = set()
        answers: set[str] = set()
        longest = 0
        sample = []
        n = 0
        for r in read_jsonl(path):
            if rung is not None and r["meta"]["rung"] != rung:
                continue
            ts = r["input"].split(" ")
            toks.update(ts)
            answers.add(r["target"])
            longest = max(longest, len(ts))
            if n % 97 == 0 and len(sample) < 1000:
                sample.append(r)
            n += 1
        assert len(sample) == 1000 or n < 97_000
        v = D.Vocab.build([{"input": " ".join(sorted(toks)), "target": a} for a in answers])
        _round_trip(sample, v)
        if task == "evaluate":
            assert len(toks) == 15 and answers == {"0", "1"} and longest == 64
            assert len(v) == 3 + 15
        else:
            assert len(toks) == 17 and answers == {"valid", "invalid"}
            # Z2: 143 is the worst case (k = 8, three fully negated distractors, negated start and conclusion);
            # the corpus measured 143 until the 2026-10-30 re-pairing, which shares the conclusion within a pair
            assert longest == {"R0": 77, "Z2": 142}[rung]
            assert len(v) == 3 + 17 + 2


def test_max_len_counts_the_specials():
    recs = [{"input": "a b c", "target": "x"}, {"input": "a", "target": "x"}]
    assert D.max_len(recs) == 5


# ------------------------------------------------------------------ splits


@pytest.mark.parametrize("task, split, rung", PILOT, ids=IDS)
def test_val_shares_no_unit_with_train(task, split, rung):
    train, val, test, _ = D.load_records(task, split, seed=0, quick=True, rung=rung)
    assert train and val and test
    # the split's own unit, the plan's unit, and the finer keys under it
    keys = ["pair_id"] if task == "compose" else (
        ["function_pair_key", "function_key"] if split == "fn" else ["pair_id", "formula"])
    for key in keys:
        side = lambda rs: {r["meta"][key] for r in rs}  # noqa: E731
        assert not side(train) & side(val), key
    unit = lambda rs: {D.unit_of(task, split, r) for r in rs}  # noqa: E731
    assert not unit(train) & unit(val)
    if split != "de" and split != "ex":  # the gate's test side is unit-disjoint from train for these
        assert not unit(train) & unit(test)
    assert not {r["id"] for r in train} & {r["id"] for r in val}
    assert 0.05 < len(val) / (len(train) + len(val)) < 0.15
    if task == "compose":  # k extrapolation keeps its meaning after the validation cut
        assert {r["meta"]["rung"] for r in train + val + test} == {rung}
    if split == "ex":
        assert max(r["meta"]["k"] for r in train + val) <= 4 < min(r["meta"]["k"] for r in test)
    if split == "de":
        assert max(D.gate().eval_depth(r) for r in train + val) <= 2 < min(D.gate().eval_depth(r) for r in test)


def test_validation_is_deterministic_and_seeded():
    a = D.load_records("evaluate", "fh", seed=0, quick=True)
    b = D.load_records("evaluate", "fh", seed=0, quick=True)
    c = D.load_records("evaluate", "fh", seed=1, quick=True)
    ids = lambda parts: [[r["id"] for r in p] for p in parts[:3]]  # noqa: E731
    assert ids(a) == ids(b)
    assert ids(a)[1] != ids(c)[1]


def test_function_split_keeps_gate_semantics():
    """fn: train and val hold no function the test side has."""
    train, val, test, _ = D.load_records("evaluate", "fn", seed=0, quick=True)
    keys = lambda rs: {r["meta"]["function_key"] for r in rs}  # noqa: E731
    assert not keys(train + val) & keys(test)


# ------------------------------------------------------------------ the gate


def test_corpus_matches_gate(tmp_path):
    """With quick=True the corpus the loader generates is the gate's: the gate's ``prepare`` writes the records
    that survive its subsample, and ``gate_subsample`` of the loader's corpus has the same ids in the same order.
    The loader's own fh split of the full corpus is not the gate's partition of the subsample (a formula split
    draws groups from a different pool), so what is checked is that restricted to the subsample it is the gate's
    split rule: formula-disjoint, nonempty, and the gate's builder applied to the subsample is reproduced by
    ``split_corpus``."""
    g = D.gate()
    for task in D.TASKS:
        g.prepare(task, True, str(tmp_path), reuse=False)
        clean = list(read_jsonl(g._paths(tmp_path, task)[1]))
        recs, _ = D.read_corpus(task, quick=True)
        sub = D.gate_subsample(task, recs, quick=True)
        assert [r["id"] for r in sub] == [r["id"] for r in clean]
        if task == "evaluate":
            assert 0 < len(sub) < len(recs)
            assert all(g.eval_depth(r) > 2 or g._formula_u(r["meta"]["pair_id"]) < g._keep_fraction(g.CORPORA[task], True)
                       for r in sub)
    recs, _ = D.read_corpus("evaluate", quick=True)
    clean = list(read_jsonl(g._paths(tmp_path, "evaluate")[1]))
    gtr, gte = g.BUILDERS["formula"](clean, 0, g.QUICK_MIN_TEST)[0][1:]
    str_, ste = D.split_corpus("evaluate", "fh", clean, 0, True)  # same builder on the gate's records: identical
    assert [r["id"] for r in str_] == [r["id"] for r in gtr] and [r["id"] for r in ste] == [r["id"] for r in gte]
    train, val, test, _ = D.load_records("evaluate", "fh", seed=0, quick=True)
    sub_ids = {r["id"] for r in D.gate_subsample("evaluate", recs, quick=True)}
    tr_s = [r for r in train + val if r["id"] in sub_ids]
    te_s = [r for r in test if r["id"] in sub_ids]
    assert tr_s and te_s
    assert not {r["meta"]["pair_id"] for r in tr_s} & {r["meta"]["pair_id"] for r in te_s}
    assert max(g.eval_depth(r) for r in tr_s + te_s) <= 2  # fh is built on depth <= 2 (gate: _depth_le2)


def test_compose_partition_is_the_gates_per_rung_partition():
    g = D.gate()
    recs, _ = D.read_corpus("compose", quick=True)
    parts = {name: (tr, te) for name, tr, te in g.BUILDERS["compose_id"](recs, 0, g.QUICK_MIN_TEST)}
    for rung in ("R0", "Z2"):
        tr, te = D.split_corpus("compose", "id", recs, 0, True, rung)
        assert [r["id"] for r in tr] == [r["id"] for r in parts[f"rung {rung}"][0]]
        assert [r["id"] for r in te] == [r["id"] for r in parts[f"rung {rung}"][1]]


def test_generation_arguments_are_the_gates():
    g = D.gate()
    argv = D.corpus_argv("evaluate", True, "x.jsonl")
    assert argv[:2] == ["generate", "evaluate"] and "--seed" in argv and argv[argv.index("--seed") + 1] == str(g.SEED)
    assert tuple(argv[2:2 + len(g.CORPORA["evaluate"].quick)]) == g.CORPORA["evaluate"].quick
    assert tuple(D.corpus_argv("compose", False, "x")[2:2 + len(g.CORPORA["compose"].full)]) == g.CORPORA["compose"].full


def test_corpus_cache_is_reused(tmp_path, quick_corpora):
    p1, fp1 = D.generate_corpus("evaluate", quick=True)
    mtime = p1.stat().st_mtime_ns
    p2, fp2 = D.generate_corpus("evaluate", quick=True)
    assert (p1, fp1) == (p2, fp2) and p2.stat().st_mtime_ns == mtime
    assert "walsh_spectrum" not in json.loads(p1.read_text(encoding="utf-8").split("\n", 1)[0])["meta"]


# ------------------------------------------------------------------ TaskData and batches


@pytest.fixture(scope="module")
def evaluate_fh():
    return D.load_task("evaluate", "fh", seed=0, quick=True)


def test_load_task_shapes(evaluate_fh):
    td = evaluate_fh
    assert td.vocab.tokens[:3] == ["<pad>", "<bos>", "<sep>"]
    for enc in (td.train, td.val, td.test):
        assert enc.ids.dtype == torch.int16 and enc.ids.shape == (len(enc), td.max_len)
        assert (enc.sep == enc.lengths - 1).all()
        assert enc.ids[torch.arange(len(enc)), enc.sep].eq(td.vocab.index["<sep>"]).all()
        assert (enc.ids[:, 0] == td.vocab.index["<bos>"]).all()
        assert set(enc.labels.tolist()) <= {0, 1}
    whole = D.read_corpus("evaluate", quick=True)[0]
    assert td.max_len == D.max_len(whole) >= max(int(e.lengths.max()) for e in (td.train, td.val, td.test))
    assert td.max_len > max(int(e.lengths.max()) for e in (td.train, td.val, td.test))  # fh never sees depth 3-4
    assert td.answer_ids.tolist() == [td.vocab.index["0"], td.vocab.index["1"]]
    assert 0.45 < td.train.labels.float().mean() < 0.55  # evaluate is negation-paired and cell-balanced


def test_batches_pad_to_the_longest_and_mask(evaluate_fh):
    td = evaluate_fh
    seen = 0
    for b in td.batches("val", 64, shuffle=True, seed=3):
        assert b.ids.dtype == torch.int64 and b.pad_mask.dtype == torch.bool
        L = b.ids.shape[1]
        real = ~b.pad_mask  # pad_mask is True at padding, as in the models' forward
        assert real.sum(1).max() == L  # padded to the batch's longest, no wider
        assert (b.sep == real.sum(1) - 1).all()
        pad = td.vocab.pad_id
        assert ((b.ids == pad) == b.pad_mask).all()
        assert (b.ids[torch.arange(len(b.sep)), b.sep] == td.vocab.index["<sep>"]).all()
        assert b.answer_ids.tolist() == td.answer_ids.tolist()
        seen += len(b.sep)
    assert seen == len(td.val)


def test_batches_are_deterministic_and_streaming(evaluate_fh):
    td = evaluate_fh
    a = [b.ids for b in td.batches("train", 128, shuffle=True, seed=5)][:3]
    b = [b.ids for b in td.batches("train", 128, shuffle=True, seed=5)][:3]
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    stream = td.stream(256, seed=0)
    first = [next(stream) for _ in range(len(td.train) // 256 + 2)]  # crosses an epoch boundary
    assert all(x.ids.shape[0] == 256 for x in first)
    if torch.cuda.is_available():
        assert first[0].to("cuda").ids.is_cuda


def test_load_task_compose_needs_a_rung():
    with pytest.raises(ValueError, match="rung"):
        D.load_task("compose", "id", quick=True)
    td = D.load_task("compose", "ex", seed=0, quick=True, rung="R0")
    assert td.vocab.answers == ["invalid", "valid"] and td.rung == "R0"
    assert td.train.depth.min() >= 1


def test_fn_validation_keeps_constants_and_train_cell_balance():
    """The gate balances fn's train cells BEFORE validation is cut; the cut must not unbalance them again
    (full corpus: 3.4% imbalance and 130 single-label cells without the second rebalance), and constant
    functions stay in train (D5 addendum)."""
    from collections import Counter, defaultdict

    from latent_logic.data.splits import _is_constant_function

    for seed in (0, 1):
        train, val, test, _ = D.load_records("evaluate", "fn", seed=seed, quick=True)
        cells = defaultdict(Counter)
        for r in train:
            cells[tuple(sorted(Counter(r["input"].split()).items()))][r["target"]] += 1
        assert cells and all(c["0"] == c["1"] and c["0"] > 0 for c in cells.values())
        assert not any(_is_constant_function(D.unit_of("evaluate", "fn", r)) for r in val + test)
        assert any(_is_constant_function(D.unit_of("evaluate", "fn", r)) for r in train)


def test_fn_validation_never_takes_the_constant_unit():
    recs = [{"id": f"c{i}", "task": "evaluate", "input": "a", "target": "1",
             "meta": {"function_pair_key": "0000", "function_key": "0000"}} for i in range(50)]
    recs += [{"id": f"f{u}-{i}", "task": "evaluate", "input": "a", "target": "1",
              "meta": {"function_pair_key": f"{u:04b}", "function_key": f"{u:04b}"}}
             for u in (1, 2, 3, 4, 5) for i in range(2)]
    for seed in range(20):  # the constant unit is the biggest: an unpinned first draw would take it
        _, va = D.split_validation("evaluate", "fn", recs, seed)
        assert va and not any(r["meta"]["function_key"] == "0000" for r in va)


def test_split_fingerprint_covers_split_code(monkeypatch):
    fp = D.split_fingerprint("evaluate", True)
    assert fp == D.split_fingerprint("evaluate", True) != D.split_fingerprint("evaluate", False)
    monkeypatch.setattr(D, "VAL_FRACTION", 0.2)
    assert D.split_fingerprint("evaluate", True) != fp


def test_generator_source_hash_ignores_line_endings(tmp_path, monkeypatch):
    # The corpus fingerprint is part of every run id (decision 9), so a CRLF checkout (Git for Windows,
    # core.autocrlf=true) and an LF one must hash the generator sources alike, as code_fingerprint does.
    for name, eol in (("lf", b"\n"), ("crlf", b"\r\n")):
        for sub in ("logic", "data"):
            d = tmp_path / name / "src" / "latent_logic" / sub
            d.mkdir(parents=True)
            (d / "m.py").write_bytes(eol.join([b"x = 1", b"y = 2", b""]))
    hashes = []
    for name in ("lf", "crlf"):
        monkeypatch.setattr(D, "ROOT", tmp_path / name)
        hashes.append(D._generator_sources())
    assert hashes[0] == hashes[1]


# ------------------------------------------------------------------ corpus variants (compose re-pilot task 2)


def test_corpus_variant_uses_its_arguments(tmp_path):
    """``compose_x5`` generates with its own gate arguments and fingerprint; its splits and strata are compose's."""
    g = D.gate()
    x5 = g.CORPORA["compose_x5"]
    assert x5.command == "compose" and "3000" in x5.full and "R0" in x5.full and "Z2" in x5.full
    argv = D.corpus_argv("compose", True, "x", corpus="compose_x5")
    assert tuple(argv[2:2 + len(x5.quick)]) == x5.quick
    assert D.corpus_fingerprint("compose", True, corpus="compose_x5") != D.corpus_fingerprint("compose", True)
    assert D.split_fingerprint("compose", True, corpus="compose_x5") != D.split_fingerprint("compose", True)
    recs, _ = D.read_corpus("compose", True, cache_dir=tmp_path, corpus="compose_x5")
    assert {r["meta"]["rung"] for r in recs} == {"R0", "Z2"}
    tr, va, te, _ = D.load_records("compose", "id", 0, quick=True, rung="Z2", cache_dir=tmp_path, corpus="compose_x5")
    assert tr and va and te and not {D.unit_of("compose", "id", r) for r in tr} & {D.unit_of("compose", "id", r) for r in te}
    data = D.load_task("compose", "id", 0, quick=True, rung="Z2", cache_dir=tmp_path, corpus="compose_x5")
    assert len(data.train) == len(tr) and len(data.test) == len(te)


def test_default_corpus_unchanged():
    """``corpus=None`` and the task's own name are the same corpus, with the same fingerprints."""
    for task in D.TASKS:
        for quick in (False, True):
            assert D.corpus_fingerprint(task, quick) == D.corpus_fingerprint(task, quick, corpus=task)
            assert D.split_fingerprint(task, quick) == D.split_fingerprint(task, quick, corpus=task)
            assert D.corpus_argv(task, quick, "x") == D.corpus_argv(task, quick, "x", corpus=task)


def test_load_task_takes_preloaded_records(quick_corpora):
    """``load_task(records=...)`` splits the given records instead of reading the corpus again."""
    a = D.load_task("evaluate", "fh", 0, quick=True)
    b = D.load_task("evaluate", "fh", 0, quick=True, records=quick_corpora["evaluate"])
    assert a.train.record_ids == b.train.record_ids and a.test.record_ids == b.test.record_ids


def test_run_config_corpus_field():
    from latent_logic.train.config import RunConfig
    c = RunConfig(task="compose", split="id", rung="Z2", corpus="compose_x5")
    assert c.canonical()["corpus"] == "compose_x5"
    assert "corpus" not in RunConfig(task="compose", split="id", rung="Z2").canonical()  # default: id shape kept
    with pytest.raises(ValueError):
        RunConfig(task="compose", split="id", rung="Z2", corpus="evaluate")  # another task's generator
    with pytest.raises(ValueError):
        RunConfig(task="compose", split="id", rung="Z2", corpus="no_such_corpus")


def test_read_records_by_id_streams_only_the_wanted(quick_corpora):
    """``read_records_by_id`` returns exactly the requested records (for the end-of-run test sides), read in one
    streaming pass, so a run need not hold the whole corpus while it trains."""
    recs = quick_corpora["evaluate"]
    want = [recs[i]["id"] for i in (5, 0, 17, 3)]
    got = D.read_records_by_id("evaluate", True, set(want))
    assert set(got) == set(want) and all(got[i] == next(r for r in recs if r["id"] == i) for i in want)
    with pytest.raises(KeyError):
        D.read_records_by_id("evaluate", True, {"no-such-id"})


def test_fresh_ids_are_equal_copies():
    """``Encoded.record_ids`` must not keep the records' own id strings alive (they pin the corpus's memory)."""
    recs = [{"id": f"evaluate-s0-{i:07d}"} for i in range(5)]
    ids = D.fresh_ids(recs)
    assert ids == [r["id"] for r in recs] and all(a is not r["id"] for a, r in zip(ids, recs))
    assert D.fresh_ids([]) == []


def test_encode_records_level(quick_corpora):
    """Z2 curriculum plan task 2: ``level_key`` reads a meta field into ``Encoded.level`` (-1 where missing)."""
    tr, _, _, _ = D.load_records("compose", "id", 0, quick=True, rung="Z2")
    recs = tr[:6] + [{**tr[0], "meta": {k: v for k, v in tr[0]["meta"].items() if k != "k"}}]
    vocab = D.Vocab.build(recs)
    enc = D.encode_records(recs, vocab, level_key="k")
    assert enc.level.tolist() == [r["meta"]["k"] for r in tr[:6]] + [-1]
    assert D.encode_records(recs, vocab).level is None  # no key: no levels
    data = D.load_task("compose", "id", 0, quick=True, rung="Z2", level_key="k")
    assert data.train.level is not None and int(data.train.level.min()) >= 1 and data.val.level is not None


def test_runconfig_curriculum_validated():
    from latent_logic.train.config import RunConfig

    base = {"task": "compose", "split": "id", "rung": "Z2"}
    good = {"key": "k", "start": 1, "stop": 8, "threshold": 0.95}
    assert RunConfig(**base, curriculum=good).canonical()["curriculum"] == good
    assert "curriculum" not in RunConfig(**base).canonical()  # None keeps the canonical dict's earlier shape
    for bad in ({"key": "k", "start": 1, "stop": 8}, {**good, "extra": 1}, {**good, "start": 9},
                {**good, "threshold": 0}, {**good, "threshold": 1.5}, {**good, "key": ""}):
        with pytest.raises(ValueError):
            RunConfig(**base, curriculum=bad)


def test_runconfig_pos_offset_validated():
    from latent_logic.train.config import RunConfig

    base = {"task": "compose", "split": "ex", "rung": "Z2"}
    assert RunConfig(**base, pos_offset="random").canonical()["pos_offset"] == "random"
    assert "pos_offset" not in RunConfig(**base).canonical()  # None keeps the canonical dict's earlier shape
    with pytest.raises(ValueError):
        RunConfig(**base, pos_offset="shift")


# ------------------------------------------------------------------ good (docs/plans/2026-11-14-good-task.md)


@pytest.mark.parametrize("split", ["id", "ex"])
def test_load_task_good(split):
    train, val, test, _ = D.load_records("good", split, seed=0, quick=True)
    assert train and val and test
    pairs = lambda rs: {r["meta"]["pair_id"] for r in rs}  # noqa: E731
    assert not pairs(train) & pairs(val) and not pairs(train) & pairs(test) and not pairs(val) & pairs(test)
    assert 0.05 < len(val) / (len(train) + len(val)) < 0.15
    if split == "ex":
        assert max(r["meta"]["n_affected"] for r in train + val) <= 3 < min(r["meta"]["n_affected"] for r in test)
        assert {r["target"] for r in test} == {"good", "bad", "mixed"}
    data = D.load_task("good", split, seed=0, quick=True)
    assert data.vocab.answers == ["bad", "good", "mixed", "neutral"]
    assert (len(data.train), len(data.val), len(data.test)) == (len(train), len(val), len(test))
    assert data.max_len == max(r["meta"]["n_tokens"] for r in train + val + test) + 2  # <bos> ... <sep>
    assert not set(data.vocab.answers) & {t for r in train[:500] for t in r["input"].split()}
    assert D.corpus_argv("good", True, "x")[:4] == ["generate", "good", "--n", "16000"]
