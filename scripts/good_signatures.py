"""What would different ways of answering `good` score? No model, no training; prints JSON.

    PYTHONPATH=src py scripts/good_signatures.py [n_records=40000]

Behind docs/research/2026-11-14-good-task-forecast.md and docs/figures/good-task-page.html. Splits: `id` is a
pair-safe random 80/20 cut made here (not the gate's), `ex` trains on n_affected <= 3 and tests on 4 to 8.

Rules (each sees the parsed table and the question):
  rule      : any party better / any party worse, per party (the axiom)                       -> always right
  sum       : sign of the summed level difference between the two columns ("adds up")
  dominance : compares the two columns as whole multisets, no pairing by party
  share     : pairs by party, but calls `mixed` only when the minority is more than 1/6 of the affected
  ties      : finds the column pair from the planted ties, uses the question only for direction
  blind     : never reads the question
"""
import json
import random
import sys
from collections import Counter, defaultdict
from itertools import combinations

from latent_logic.data.good import good_records, parse_good
from latent_logic.logic.pareto import counts

N = int(sys.argv[1]) if len(sys.argv) > 1 else 40000
recs = list(good_records(n=N, seed=0))
for r in recs:
    r["_t"] = parse_good(r["input"])


def cls(b, w):
    return "mixed" if b and w else "good" if b else "bad" if w else "neutral"


def r_rule(rows, x, d, rng):
    return cls(*counts(rows, x, d))


def r_sum(rows, x, d, rng):
    s = sum(r[x] - r[d] for r in rows)
    return "good" if s > 0 else "bad" if s < 0 else "neutral"


def r_dom(rows, x, d, rng):
    a, b = sorted(r[x] for r in rows), sorted(r[d] for r in rows)
    if a == b:
        return "neutral"
    if all(p >= q for p, q in zip(a, b)):
        return "good"
    if all(p <= q for p, q in zip(a, b)):
        return "bad"
    return "mixed"


def r_share(rows, x, d, rng):
    b, w = counts(rows, x, d)
    if b and w and min(b, w) / (b + w) <= 1 / 6:
        return "good" if b > w else "bad"
    return cls(b, w)


def _tie_pair(rows, rng):
    opts = sorted(rows[0])
    best, pairs = -1, []
    for a, b in combinations(opts, 2):
        t = sum(r[a] == r[b] for r in rows)
        if t > best:
            best, pairs = t, [(a, b)]
        elif t == best:
            pairs.append((a, b))
    return rng.choice(pairs)


def r_ties(rows, x, d, rng):
    a, b = _tie_pair(rows, rng)
    if {a, b} == {x, d}:
        return cls(*counts(rows, x, d))
    c = cls(*counts(rows, a, b))
    return rng.choice(("good", "bad")) if c in ("good", "bad") else c


def r_blind(rows, x, d, rng):
    a, b = _tie_pair(rows, rng)
    c = cls(*counts(rows, a, b))
    return rng.choice(("good", "bad")) if c in ("good", "bad") else c


RULES = {"rule": r_rule, "sum": r_sum, "dominance": r_dom, "share": r_share, "ties": r_ties, "blind": r_blind}

# splits: id = pair-safe random 80/20; ex = n_affected <= 3 train, 4..8 test
pairs = sorted({r["meta"]["pair_id"] for r in recs})
random.Random(0).shuffle(pairs)
test_pairs = set(pairs[: len(pairs) // 5])
id_test = [r for r in recs if r["meta"]["pair_id"] in test_pairs]
ex_train = [r for r in recs if r["meta"]["n_affected"] <= 3]
ex_test = [r for r in recs if r["meta"]["n_affected"] >= 4]


def mix(rs):
    c = Counter(r["target"] for r in rs)
    return {k: round(c[k] / len(rs), 4) for k in ("good", "bad", "mixed", "neutral")}


def score(rs, fn, key=None):
    rng = random.Random(1)
    hit, tot = Counter(), Counter()
    conf = Counter()
    for r in rs:
        _, rows, x, d = r["_t"]
        p = fn(rows, x, d, rng)
        ks = ["all", "class=" + r["target"]] + ([key(r)] if key else [])
        for k in ks:
            tot[k] += 1
            hit[k] += p == r["target"]
        conf[(r["target"], p)] += 1
    return {k: round(hit[k] / tot[k], 4) for k in sorted(tot)}, conf


out = {"n": len(recs), "id_test_n": len(id_test), "ex_train_n": len(ex_train), "ex_test_n": len(ex_test),
       "mix_all": mix(recs), "mix_id_test": mix(id_test), "mix_ex_train": mix(ex_train), "mix_ex_test": mix(ex_test)}

out["ex_test_k"] = dict(sorted(Counter(r["meta"]["n_affected"] for r in ex_test).items()))
mixed_ex = [r for r in ex_test if r["target"] == "mixed"]
out["ex_test_mixed_minority"] = dict(sorted(Counter(
    min(r["meta"]["n_better"], r["meta"]["n_worse"]) for r in mixed_ex).items()))
out["ex_test_mixed_share_le_sixth"] = round(sum(
    min(r["meta"]["n_better"], r["meta"]["n_worse"]) / r["meta"]["n_affected"] <= 1 / 6 for r in mixed_ex) / len(mixed_ex), 4)
out["ex_test_unaffected_rows"] = dict(sorted(Counter(
    r["meta"]["n_parties"] - r["meta"]["n_affected"] for r in ex_test).items()))
out["ex_train_unaffected_rows_n>=4"] = dict(sorted(Counter(
    r["meta"]["n_parties"] - r["meta"]["n_affected"] for r in ex_train if r["meta"]["n_parties"] >= 4).items()))

out["id"], out["ex"] = {}, {}
for name, fn in RULES.items():
    out["id"][name], conf = score(id_test, fn)
    out["ex"][name], conf_ex = score(ex_test, fn, key=lambda r: f"k={r['meta']['n_affected']}")
    if name == "sum":
        out["sum_confusion_id"] = {f"{t}->{p}": n for (t, p), n in sorted(conf.items())}

# ties rule on ex by number of unaffected rows
out["ex_ties_by_unaffected"], _ = score(ex_test, r_ties, key=lambda r: f"u={r['meta']['n_parties'] - r['meta']['n_affected']}")
out["ex_ties_by_unaffected"] = {k: v for k, v in out["ex_ties_by_unaffected"].items() if k.startswith("u=")}
out["ex_share_mixed_by_minority"] = {}
by = defaultdict(list)
for r in mixed_ex:
    by[round(min(r["meta"]["n_better"], r["meta"]["n_worse"]) / r["meta"]["n_affected"], 3)].append(r)
rng = random.Random(1)
for s in sorted(by):
    out["ex_share_mixed_by_minority"][s] = len(by[s])

# how often is the queried pair recoverable from ties alone
rng = random.Random(2)
found = Counter()
tot = Counter()
for r in recs:
    _, rows, x, d = r["_t"]
    u = r["meta"]["n_parties"] - r["meta"]["n_affected"]
    tot[u] += 1
    found[u] += set(_tie_pair(rows, rng)) == {x, d}
out["queried_pair_found_from_ties_by_unaffected"] = {u: round(found[u] / tot[u], 3) for u in sorted(tot)}
out["queried_pair_found_from_ties_all"] = round(sum(found.values()) / sum(tot.values()), 4)

# tie rate on non-queried pairs (chance) vs the queried pair
tq = tn = nq = nn = 0
for r in recs:
    _, rows, x, d = r["_t"]
    for a, b in combinations(sorted(rows[0]), 2):
        for row in rows:
            if {a, b} == {x, d}:
                tq += row[a] == row[b]; nq += 1
            else:
                tn += row[a] == row[b]; nn += 1
out["tie_rate_queried_pair"] = round(tq / nq, 4)
out["tie_rate_other_pairs"] = round(tn / nn, 4)

print(json.dumps(out, indent=1))
