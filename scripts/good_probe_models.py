"""Model cards for the large-model run of task ``good`` (docs/plans/2026-11-14-good-large-model.md task 1).

    .venv\\Scripts\\python scripts/good_probe_models.py             # cards only
    .venv\\Scripts\\python scripts/good_probe_models.py --download  # then fetch the pinned revisions

Reads each repository's licence, gate, revision and weight size from the Hugging Face Hub and writes
``docs/results/good-large-models.json``. A missing or gated repository stops the script (exit 1) with its name:
a gated repository needs the owner to accept a licence, which is a manual step. ``--download`` fetches the
weights, configuration and tokenizer of each pinned revision into the Hugging Face cache (resumable).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from good_probe.models import MODELS  # noqa: E402

OUT = ROOT / "docs" / "results" / "good-large-models.json"
WEIGHTS = (".safetensors",)


def card(repo: str) -> dict:
    from huggingface_hub import HfApi

    info = HfApi().model_info(repo, files_metadata=True)
    data = info.card_data.to_dict() if info.card_data else {}
    size = sum((s.size or 0) for s in info.siblings if s.rfilename.endswith(WEIGHTS))
    return {"repo": repo, "revision": info.sha, "licence": data.get("license"), "gated": info.gated,
            "base_model": data.get("base_model"), "weights_gb": round(size / 1e9, 2),
            "last_modified": info.last_modified.isoformat() if info.last_modified else None}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args(argv)
    cards, bad = {}, []
    for m in MODELS:
        try:
            c = card(m["repo"])
        except Exception as e:  # noqa: BLE001  (missing repository, network): named and counted, then exit 1
            bad.append(f"{m['repo']}: {type(e).__name__}: {e}")
            continue
        cards[m["key"]] = {**m, **c}
        if c["gated"]:
            bad.append(f"{m['repo']}: gated ({c['gated']}); the owner has to accept its terms on the Hub")
        print(f"{m['key']:<22} {c['repo']:<32} {c['licence']} gated={c['gated']} {c['weights_gb']} GB "
              f"{c['revision'][:10]}")
    args.out.write_text(json.dumps(cards, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.out}: {len(cards)} repositories, {sum(c['weights_gb'] for c in cards.values()):.1f} GB")
    for b in bad:
        print("STOP " + b, file=sys.stderr)
    if bad:
        return 1
    if args.download:
        from huggingface_hub import snapshot_download

        for c in cards.values():
            path = snapshot_download(c["repo"], revision=c["revision"],
                                     allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model"])
            print(f"downloaded {c['repo']} -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
