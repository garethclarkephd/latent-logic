"""Training (Tier 1): one loop for every arm and task.

* ``config``: ``RunConfig`` (one YAML per run), ``run_id`` = config + split fingerprint + ``code_fingerprint()`` of
  ``models/``, ``train/`` and ``eval/``.
* ``data``: ``Vocab``, ``load_task`` with the gate's corpora (or a gate variant, ``corpus``) and splits, validation
  cut by the split's unit, batches.
* ``loop``: ``train()`` re-checks the run's split against the gate, trains with the decision-10 recipe, keeps
  ``best.pt`` by validation accuracy, scores test (and ``extra_tests``) and writes ``runs/<id>/``; ``load_run``.

Not built: MDL, Grokfast and the latent-step curriculum of design review section 4.4.
"""
