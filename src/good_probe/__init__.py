"""Task ``good`` on pretrained open-weights models (docs/plans/2026-11-14-good-large-model.md).

No training. ``sample`` draws the test items, ``prompts`` renders them, ``score`` reads the answer from the
next-token probabilities, ``models`` lists the checkpoints. Only ``score`` and the scripts import torch.
"""
