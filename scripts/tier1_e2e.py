"""Tier 1 end-to-end check (plan, "End-to-end check" item 1): a fresh clone reproduces one pilot cell.

    py -3.13 scripts/tier1_e2e.py                                   # exp1-evaluate-fh-fixed-50K, seed 0
    py -3.13 scripts/tier1_e2e.py --config configs/tier1/<cell>.yaml --seed 1

Clones ``origin`` (what is pushed, not this working tree) into ``--clone-dir``, builds its ``.venv`` and runs
the whole suite with ``scripts/setup_venv.py``, then trains the cell there with ``scripts/train.py`` on CUDA
(the clone regenerates its corpora). Passes when the clone's run id equals the reference run id for the same
config and seed, and its test accuracy is within 0.5 points of this checkout's ``runs/<id>/done.json`` (exact
bitwise reproduction is not expected on GPU). Exit 0 pass, 1 fail. About 40 minutes.

Run ids hash the model and training code, so the reference comes from the frozen pilot manifest
(``docs/results/tier1-pilot-runs.json``: the run id of the matching cell and seed) and the clone is checked out at
the manifest's commit. Without a manifest, the run id is computed from this checkout and the clone stays at the
remote's head. The clone is always fresh, so this script needs no self-sync; the reference run must exist in this
checkout's ``runs/``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOL = 0.005  # test accuracy, absolute
DEFAULT_CONFIG = "configs/tier1/exp1-evaluate-fh-fixed-50K.yaml"
MARKER = ".tier1-e2e"  # only a directory this script made is ever deleted
MANIFEST = ROOT / "docs" / "results" / "tier1-pilot-runs.json"
KEYS = ("task", "split", "rung", "arm", "budget", "lr", "seed", "max_steps", "patience", "quick")


def sh(cmd: list[str], cwd: Path, log, **kw) -> subprocess.CompletedProcess:
    log(f"$ {' '.join(map(str, cmd))}  (in {cwd})")
    return subprocess.run(cmd, cwd=cwd, check=True, text=True, **kw)


def reference(config: Path, seed: int, manifest: Path = MANIFEST) -> tuple[str, float, str | None]:
    """``(run id, test accuracy, commit)`` of the reference run for the cell and seed: from the manifest when
    there is one (its commit is where the clone is checked out), else computed under this checkout's code."""
    sys.path.insert(0, str(ROOT / "src"))
    import yaml

    from latent_logic.train.config import RunConfig, run_id

    d = yaml.safe_load((ROOT / config).read_text(encoding="utf-8"))
    want = RunConfig.from_dict({**d, "seed": seed}).canonical()
    commit = None
    if Path(manifest).exists():
        m = json.loads(Path(manifest).read_text(encoding="utf-8"))
        hits = [rid for rid, v in m["runs"].items() if all(v["config"].get(k) == want.get(k) for k in KEYS)]
        if len(hits) != 1:
            raise SystemExit(f"{len(hits)} manifest runs match {config} seed {seed}; expected 1")
        rid, commit = hits[0], m.get("commit")
    else:
        rid = run_id(RunConfig.from_dict({**d, "seed": seed}))
    done = ROOT / "runs" / rid / "done.json"
    if not done.exists():
        raise SystemExit(f"no reference run {done}; train it here first")
    return rid, json.loads(done.read_text(encoding="utf-8"))["test"]["acc"], commit


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clone-dir", type=Path, default=Path(tempfile.gettempdir()) / "latent-logic-e2e")
    ap.add_argument("--remote", default=None, help="clone source (default: this checkout's origin URL)")
    ap.add_argument("--keep", action="store_true", help="leave the clone in place afterwards")
    args = ap.parse_args(argv)

    def log(msg: str) -> None:
        print(msg, flush=True)

    rid, ref_acc, commit = reference(args.config, args.seed)
    log(f"reference: run {rid}, test acc {ref_acc:.4f}" + (f", manifest commit {commit[:7]}" if commit else ""))

    clone = args.clone_dir.resolve()
    if clone.exists():
        if not (clone / MARKER).exists():
            raise SystemExit(f"{clone} exists and was not made by this script; pass another --clone-dir")
        shutil.rmtree(clone)
    remote = args.remote or subprocess.run(["git", "remote", "get-url", "origin"], cwd=ROOT, check=True,
                                           capture_output=True, text=True).stdout.strip()
    sh(["git", "clone", "--quiet", remote, str(clone)], ROOT, log)
    if commit:
        sh(["git", "checkout", "--quiet", commit], clone, log)
    (clone / MARKER).write_text("made by scripts/tier1_e2e.py\n", encoding="utf-8")
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=clone, check=True, capture_output=True,
                          text=True).stdout.strip()
    log(f"clone at {head}")

    env = {**os.environ, "PYTHONUTF8": "1"}
    sh([sys.executable, "scripts/setup_venv.py", "--no-sync"], clone, log, env=env)  # .venv + whole suite
    py = clone / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    out = sh([str(py), "scripts/train.py", "--config", str(args.config), "--seed", str(args.seed),
              "--device", "cuda", "--out-dir", str(clone / "runs")], clone, log, env=env,
             capture_output=True).stdout
    print(out[-2000:], flush=True)
    m = re.search(r"^run ([0-9a-f]{12}):", out, re.M)
    got = m.group(1) if m else None
    done = json.loads((clone / "runs" / str(got) / "done.json").read_text(encoding="utf-8")) if got else {}
    acc = (done.get("test") or {}).get("acc")

    ok_id = got == rid
    ok_acc = acc is not None and abs(acc - ref_acc) <= TOL
    log(f"run id: clone {got}, reference {rid} -> {'match' if ok_id else 'MISMATCH'}")
    log(f"test acc: clone {acc}, reference {ref_acc:.4f}, |diff| "
        f"{'n/a' if acc is None else f'{abs(acc - ref_acc):.4f}'} (tolerance {TOL}) -> {'pass' if ok_acc else 'FAIL'}")
    log(f"E2E {'PASS' if ok_id and ok_acc else 'FAIL'} (clone {head}, {done.get('torch')}, {done.get('device')})")
    if not args.keep and ok_id and ok_acc:
        shutil.rmtree(clone, ignore_errors=True)
    return 0 if ok_id and ok_acc else 1


if __name__ == "__main__":
    sys.exit(main())
