"""Run configuration and run id for the Tier 1 pilot (plan task 6, decisions 9 and 10).

One YAML per run. ``RunConfig`` holds everything that changes the result; ``device``, ``out_dir`` and
``name`` do not (the same run on another machine or under another label is the same run), so they stay
out of the run id. The id is the first 12 hex of sha256 over the canonical config, the seed and the corpus
fingerprint (``train.data.split_fingerprint``: generator arguments, generator sources, the gate's split builders,
the validation cut) and the model/training source (``code_fingerprint``), so a change to a generator, the
models, the loop or a hyperparameter gives a new directory instead of silently reusing a stale one.

Defaults are decision 10's recipe (design review 4.4): AdamW beta = (0.9, 0.98), weight decay 0.1 on
>= 2-D parameters, warmup 1K then cosine to 10%, batch 256, early stop on validation accuracy. ``lr`` is a
per-budget choice from the grid {1e-3, 2e-3, 4e-3} (task 9 sets it per cell); 2e-3 is a placeholder.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml

ARMS = ("fixed", "looped")
_INT_FIELDS = ("seed", "split_seed", "T_max", "warmup", "batch_size", "max_steps", "patience", "eval_every", "val_max")
_FLOAT_FIELDS = ("lr", "weight_decay", "min_lr_frac", "grad_clip")


def _num(name: str, x, kind):
    """``x`` as an ``int``/``float``. PyYAML (YAML 1.1) reads ``1e-3`` and ``2e4`` as strings, so numbers
    that arrive as text are converted here: ``lr: 1e-3`` in a config is the float, and ``1e-3``, ``0.001``
    and ``1`` / ``1.0`` give the same run id."""
    if isinstance(x, bool):
        raise ValueError(f"{name} must be a number, got {x!r}")
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {x!r}") from None
    if kind is int:
        if v != int(v):
            raise ValueError(f"{name} must be an integer, got {x!r}")
        return int(v)
    return v
POS_OFFSETS = (None, "random")
NOT_IN_ID = ("name", "out_dir")  # labels and locations; the device is not a config field at all


CURRICULUM_KEYS = ("key", "start", "stop", "threshold")


def _curriculum(c) -> dict:
    """Validate a curriculum (Z2 curriculum plan decision 5): ``key`` a meta field, ``start <= stop`` its stages,
    ``0 < threshold <= 1`` the validation accuracy on items with ``meta[key] <= stage`` that opens the next."""
    if not isinstance(c, dict) or set(c) != set(CURRICULUM_KEYS):
        raise ValueError(f"curriculum needs exactly the keys {CURRICULUM_KEYS}, got {c!r}")
    if not isinstance(c["key"], str) or not c["key"]:
        raise ValueError(f"curriculum key must be a meta field name, got {c['key']!r}")
    start, stop = _num("curriculum.start", c["start"], int), _num("curriculum.stop", c["stop"], int)
    threshold = _num("curriculum.threshold", c["threshold"], float)
    if start > stop:
        raise ValueError(f"curriculum start {start} is after stop {stop}")
    if not 0 < threshold <= 1:
        raise ValueError(f"curriculum threshold must be in (0, 1], got {threshold}")
    return {"key": c["key"], "start": start, "stop": stop, "threshold": threshold}


@dataclass
class RunConfig:
    # what to train on
    task: str = "evaluate"  # evaluate | compose | good
    split: str = "fh"  # evaluate: fh | fn | de; compose: id | ex; good: id | ex
    rung: str | None = None  # compose only (R0 | Z2 for the pilot)
    corpus: str | None = None  # a gate corpus variant of the task's (compose_x5); None: the task's own corpus
    quick: bool = False  # the gate's small corpora (smoke runs only)
    seed: int = 0  # init, batch order and the looped arm's T draws
    split_seed: int | None = None  # None: the split is built under ``seed`` (the gate's seeds are 0, 1, 2)
    # model
    arm: str = "fixed"  # fixed (arm 1) | looped (arm 2)
    budget: str = "3K"  # 3K | 12K | 50K | 107K | 400K | 1.5M
    T_max: int = 16  # looped evaluation iterations
    model: dict = field(default_factory=dict)  # extra ModelConfig overrides (head_variant, causal, ...)
    # recipe (decision 10)
    lr: float = 2e-3
    betas: tuple[float, float] = (0.9, 0.98)
    weight_decay: float = 0.1  # applied to >= 2-D parameters only
    warmup: int = 1_000
    min_lr_frac: float = 0.1  # the cosine ends at this fraction of ``lr``
    batch_size: int = 256
    max_steps: int = 200_000
    patience: int = 20_000  # steps without a new best validation accuracy; <= 0 disables early stopping
    eval_every: int = 1_000
    curriculum: dict | None = None  # {key, start, stop, threshold}: train on meta[key] <= stage, advance at threshold
    pos_offset: str | None = None  # "random" (T1-D12): training rows start at a random position; eval at 0
    val_max: int = 20_000  # validation items per periodic eval (a seeded subsample); the final tau tuning uses all
    grad_clip: float | None = None  # not part of decision 10's recipe, so off
    tf32: bool = True  # TF32 matmuls (a no-op on Turing and on CPU)
    # gate and eval-only sets
    skip_gate: bool = False  # smoke runs only; allowed with quick=True, recorded in gate.json
    extra_tests: list[str] = field(default_factory=list)  # split names of the SAME task/rung whose test side is scored
    # (e.g. ["de"] for fh/fn models: depth 3-4 records); never trained on, never used for early stopping or tau
    # bookkeeping
    name: str = ""
    out_dir: str = "runs"

    def __post_init__(self) -> None:
        from latent_logic.models.build import BUDGETS
        from latent_logic.train.data import SPLITS, TASKS

        for k in _INT_FIELDS + _FLOAT_FIELDS:
            v = getattr(self, k)
            if v is not None:
                setattr(self, k, _num(k, v, int if k in _INT_FIELDS else float))
        self.betas = tuple(_num("betas", b, float) for b in self.betas)
        if self.arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, got {self.arm!r}")
        if self.budget not in BUDGETS:
            raise ValueError(f"budget must be one of {sorted(BUDGETS)}, got {self.budget!r}")
        if self.task not in TASKS:
            raise ValueError(f"task must be one of {TASKS}, got {self.task!r}")
        for s in (self.split, *self.extra_tests):
            if (self.task, s) not in SPLITS:
                raise ValueError(f"unknown split {s!r} for task {self.task!r}; choose from "
                                 f"{sorted(sp for t, sp in SPLITS if t == self.task)}")
        if self.corpus is not None:
            from latent_logic.train.data import corpus_name

            corpus_name(self.task, self.corpus)  # raises for an unknown corpus or another task's generator
        if self.task == "compose" and self.rung is None:
            raise ValueError("compose runs need rung (R0 or Z2 for the pilot)")
        if self.skip_gate and not self.quick:
            raise ValueError("skip_gate is for smoke runs: it needs quick=True")
        if self.curriculum is not None:
            self.curriculum = _curriculum(self.curriculum)
        if self.pos_offset not in POS_OFFSETS:
            raise ValueError(f"pos_offset must be one of {POS_OFFSETS}, got {self.pos_offset!r}")
        for k in ("max_steps", "eval_every", "batch_size", "warmup"):
            if getattr(self, k) < 1:
                raise ValueError(f"{k} must be >= 1")

    @property
    def effective_split_seed(self) -> int:
        return self.seed if self.split_seed is None else self.split_seed

    def canonical(self) -> dict:
        d = asdict(self)
        for k in NOT_IN_ID:
            d.pop(k)
        d["split_seed"] = self.effective_split_seed  # None and an explicit equal value are the same run
        for k in ("corpus", "curriculum", "pos_offset"):  # unset, they keep the canonical dict's earlier shape
            if d[k] is None:
                del d[k]
        d["betas"] = list(self.betas)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown config keys {sorted(unknown)}; known: {sorted(known)}")
        return cls(**d)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RunConfig":
        d = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.from_dict(d)

    def to_yaml(self) -> str:
        d = asdict(self)
        d["betas"] = list(self.betas)
        return yaml.safe_dump(d, sort_keys=False)


def code_fingerprint() -> str:
    """Hash of the model, training and metrics source (``models/``, ``train/``, ``eval/``), newlines normalised
    so a CRLF and an LF checkout agree. A code change gives new run ids, so a fixed bug never reuses a stale run."""
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for p in sorted(q for sub in ("models", "train", "eval") for q in (root / sub).glob("*.py")):
        h.update(p.relative_to(root).as_posix().encode("utf-8"))
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def run_id(cfg: RunConfig, fingerprint: str | None = None) -> str:
    """First 12 hex of sha256 over the canonical config (which holds the seed), the split fingerprint and
    the model/training code fingerprint."""
    if fingerprint is None:
        from latent_logic.train.data import split_fingerprint

        fingerprint = split_fingerprint(cfg.task, cfg.quick, cfg.corpus)  # the run's own corpus, as train() hashes it
    blob = json.dumps({"config": cfg.canonical(), "corpus": fingerprint, "code": code_fingerprint()}, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]
