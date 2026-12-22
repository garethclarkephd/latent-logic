"""Read a model's answer from its next-token probabilities (plan decision 7). No text is generated or parsed.

Each answer word is scored through its surface forms (``good``, ``Good``, with and without a leading space): the
first token of each form, the probabilities added. A run stops if two answers share a first token.
"""

from __future__ import annotations

from typing import Sequence

VARIANTS = ("{w}", " {w}", "{W}", " {W}")


def answer_token_ids(tokenizer, answers: Sequence[str]) -> dict[str, list[int]]:
    """``{answer: first-token ids of its surface forms}``; ``ValueError`` if two answers share one."""
    ids: dict[str, list[int]] = {}
    for a in answers:
        forms = [v.format(w=a, W=a.capitalize()) for v in VARIANTS]
        ids[a] = sorted({tokenizer.encode(f, add_special_tokens=False)[0] for f in forms})
    seen: dict[int, str] = {}
    for a, toks in ids.items():
        for t in toks:
            if t in seen:
                raise ValueError(f"answers {seen[t]!r} and {a!r} start with the same token {t}")
            seen[t] = a
    return ids


def read_answers(next_token_logprobs, ids: dict[str, list[int]]) -> list[dict]:
    """Per row of ``[N, vocab]`` log-probabilities: the probability of each answer, the chosen answer and
    ``mass``, the share of all next-token probability that falls on answer words."""
    import torch

    cols = torch.stack([torch.logsumexp(next_token_logprobs[:, toks], dim=-1) for toks in ids.values()], dim=-1).exp()
    names = list(ids)
    out = []
    for row in cols.tolist():
        out.append({"probs": dict(zip(names, row)), "answer": names[max(range(len(row)), key=row.__getitem__)],
                    "mass": sum(row)})
    return out


def answer_probs(model, tokenizer, prompts: Sequence[str], answers: Sequence[str], batch_size: int = 8,
                 device: str = "cuda", progress=None) -> list[dict]:
    """One forward pass per prompt, longest first, left-padded so the last position is the next-token position.
    Returns ``read_answers`` rows in the order of ``prompts``."""
    import torch

    ids = answer_token_ids(tokenizer, answers)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    out: list[dict | None] = [None] * len(prompts)
    with torch.no_grad():
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            enc = tokenizer([prompts[i] for i in idx], return_tensors="pt", padding=True,
                            add_special_tokens=False).to(device)
            logits = model(**enc).logits[:, -1, :].float()
            for i, row in zip(idx, read_answers(torch.log_softmax(logits, dim=-1).cpu(), ids)):
                out[i] = row
            if progress:
                progress(min(start + batch_size, len(order)), len(order))
    return out  # type: ignore[return-value]
