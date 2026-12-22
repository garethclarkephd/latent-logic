"""Print the arm x budget x corpus parameter table (plan Tier 1 task 3).

    .venv\\Scripts\\python scripts/param_table.py
"""

from __future__ import annotations

from latent_logic.models.build import param_table


def main() -> None:
    print("| arm | budget | corpus | target | actual | % off | d | heads | layers/core blocks | mlp_hidden |")
    print("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in param_table():
        if "error" in r:
            print(f"| {r['arm']} | {r['budget']} | {r['corpus']} | {r['target']} | infeasible | | | | | |")
        else:
            print(f"| {r['arm']} | {r['budget']} | {r['corpus']} | {r['target']} | {r['actual']} | "
                  f"{r['pct_off']:+.2f} | {r['d']} | {r['heads']} | {r['blocks']} | {r['mlp_hidden']} |")


if __name__ == "__main__":
    main()
