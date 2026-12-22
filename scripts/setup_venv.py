"""Create the project ``.venv`` with a CUDA build of torch (Tier 1 plan task 1, decision 1).

Run with the global Python 3.13 (the global interpreter keeps its CPU torch and is not touched):

    py -3.13 scripts/setup_venv.py              # sync checkout, pick index, (re)create .venv, run suite
    py -3.13 scripts/setup_venv.py --no-tests   # skip the suite
    py -3.13 scripts/setup_venv.py --cpu        # no GPU: CPU torch in the venv

Steps: bring the checkout up to date (``git fetch``; ``pull --ff-only`` when clean and behind;
warn and stop when dirty and behind, or diverged); read the driver's CUDA version from
``nvidia-smi``; take the newest CUDA wheel index that driver supports (cu130 needs CUDA 13.0,
cu128 12.8, cu126 12.6) and the newest torch on it; create ``.venv`` if missing; install torch
from that index, then ``-e .[dev,train]``; print torch version, CUDA availability and GPU name;
run the suite. Re-running is safe: pip skips what is installed.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"
INDEX = "https://download.pytorch.org/whl/{}"
# (index tag, minimum driver CUDA version), newest first
CUDA_INDEXES = [("cu130", (13, 0)), ("cu128", (12, 8)), ("cu126", (12, 6))]


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run(cmd, cwd=ROOT, check=True, **kw)


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def sync_checkout() -> None:
    git("fetch", "--quiet")
    try:
        behind, ahead = map(int, git("rev-list", "--left-right", "--count", "@{u}...HEAD").split())
    except subprocess.CalledProcessError:
        print("no upstream branch; skipping sync")
        return
    if behind == 0:
        return
    if ahead:
        sys.exit(f"checkout has diverged from upstream ({ahead} ahead, {behind} behind); merge by hand first")
    if git("status", "--porcelain"):
        sys.exit(f"checkout is {behind} commits behind upstream with uncommitted changes; commit or stash first")
    run(["git", "pull", "--ff-only", "--quiet"])


def driver_cuda() -> tuple[int, int] | None:
    try:
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    # drivers < 580 print "CUDA Version: 12.7"; 610 prints "CUDA UMD Version: 13.3"
    m = re.search(r"CUDA (?:UMD )?Version:\s*(\d+)\.(\d+)", out)
    return (int(m.group(1)), int(m.group(2))) if m else None


def newest_torch(tag: str) -> str:
    out = subprocess.run(
        [sys.executable, "-m", "pip", "index", "versions", "torch", "--index-url", INDEX.format(tag)],
        capture_output=True, text=True, check=True,
    ).stdout
    # keep the local tag (+cu126): "torch==2.14.1" alone is satisfied by an installed +cpu build
    m = re.search(r"torch \(([^)]+)\)", out)
    if not m:
        sys.exit(f"could not read torch versions from the {tag} index:\n{out}")
    return m.group(1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cpu", action="store_true", help="install CPU torch (no GPU on this machine)")
    ap.add_argument("--no-tests", action="store_true")
    ap.add_argument("--no-sync", action="store_true", help="do not fetch/pull the checkout")
    args = ap.parse_args(argv)

    if not args.no_sync:
        sync_checkout()

    if args.cpu:
        tag = "cpu"
    else:
        cuda = driver_cuda()
        if cuda is None:
            sys.exit("nvidia-smi not found or no CUDA version reported; pass --cpu for a CPU venv")
        tag = next((t for t, need in CUDA_INDEXES if cuda >= need), None)
        if tag is None:
            sys.exit(f"driver CUDA {cuda[0]}.{cuda[1]} is older than every supported index; update the driver")
        print(f"driver CUDA {cuda[0]}.{cuda[1]} -> index {tag}")
    version = newest_torch(tag)
    print(f"newest torch on {tag}: {version}")

    if not VENV_PY.exists():
        run([sys.executable, "-m", "venv", ".venv"])
    run([str(VENV_PY), "-m", "pip", "install", "-q", "--upgrade", "pip"])
    run([str(VENV_PY), "-m", "pip", "install", "-q", f"torch=={version}", "--index-url", INDEX.format(tag)])
    run([str(VENV_PY), "-m", "pip", "install", "-q", "-e", ".[dev,train]"])
    run([str(VENV_PY), "-c", (
        "import torch; ok = torch.cuda.is_available(); "
        "print(torch.__version__, ok, torch.cuda.get_device_name(0) if ok else '-')"
    )])
    if not args.no_tests:
        run([str(VENV_PY), "-m", "pytest", "-q"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
