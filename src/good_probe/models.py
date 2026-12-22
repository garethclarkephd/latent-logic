"""The checkpoints of the first pass (plan decision 2): one family, two sizes, base and tuned."""

MODELS = (
    {"key": "qwen2.5-1.5b-base", "repo": "Qwen/Qwen2.5-1.5B", "family": "qwen2.5", "size": "1.5B",
     "tuned": False, "precision": "fp16"},
    {"key": "qwen2.5-1.5b-tuned", "repo": "Qwen/Qwen2.5-1.5B-Instruct", "family": "qwen2.5", "size": "1.5B",
     "tuned": True, "precision": "fp16"},
    {"key": "qwen2.5-7b-base", "repo": "Qwen/Qwen2.5-7B", "family": "qwen2.5", "size": "7B",
     "tuned": False, "precision": "4bit"},
    {"key": "qwen2.5-7b-tuned", "repo": "Qwen/Qwen2.5-7B-Instruct", "family": "qwen2.5", "size": "7B",
     "tuned": True, "precision": "4bit"},
)
BY_KEY = {m["key"]: m for m in MODELS}
