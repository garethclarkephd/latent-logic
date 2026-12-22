"""Model arms and their pieces (Tier 1 built arms 1 and 2).

* ``build``: ``budget_config``, ``match_params`` (MLP width to within +-2% of a budget, every parameter counted,
  positions included) and ``build_model``; ``BUDGETS``.
* ``fixed``: arm 1, L distinct pre-norm blocks (L = 1 at 3K-12K, 4 at >= 50K).
* ``looped``: arm 2, h_{t+1} = core(h_t + e) with 1 or 2 core blocks, T ~ LogNormal(log 6, 0.5) in training,
  backprop through the last 4 iterations.
* ``halting``: the convergence exit (``kl_exit``, ``tune_tau``); there is no halting head.
* ``block``: the pre-norm block; only ``head_variant: standard`` is built (``extra``, ``safer``, ``hrr``, ``tpr``,
  ``diff`` raise until Tier 2/3). ``config``: ``ModelConfig``. ``binding``: HRR/TPR pure functions (EXP-3).

Arms 3-5 (SAFER heads, SAFER as halting verifier, differential attention) are not built; see
``configs/arms.yaml`` and ``docs/experiments/README.md``.
"""
