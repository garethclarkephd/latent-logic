"""2-CNF entailment via the implication graph and strongly connected components.

No recursion (chains of thousands of atoms are fine); no third-party imports.
"""

from __future__ import annotations

from typing import Iterable, Sequence

from .formula import Atom, Formula, Implies, Not


def _node(lit: int) -> int:
    """Signed literal (variable v >= 1 as +v / -v) -> node index; negation is ``^ 1``."""
    return 2 * (lit - 1) if lit > 0 else 2 * (-lit - 1) + 1


def _sccs(n: int, adj: list[list[int]]) -> list[int]:
    """Component id per node (iterative Tarjan)."""
    index = [-1] * n
    low = [0] * n
    on_stack = [False] * n
    comp = [-1] * n
    stack: list[int] = []
    counter = 0
    ncomp = 0
    for root in range(n):
        if index[root] != -1:
            continue
        work = [(root, 0)]
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack[root] = True
        while work:
            v, i = work[-1]
            if i < len(adj[v]):
                work[-1] = (v, i + 1)
                w = adj[v][i]
                if index[w] == -1:
                    index[w] = low[w] = counter
                    counter += 1
                    stack.append(w)
                    on_stack[w] = True
                    work.append((w, 0))
                elif on_stack[w]:
                    low[v] = min(low[v], index[w])
            else:
                work.pop()
                if work:
                    u = work[-1][0]
                    low[u] = min(low[u], low[v])
                if low[v] == index[v]:
                    while True:
                        w = stack.pop()
                        on_stack[w] = False
                        comp[w] = ncomp
                        if w == v:
                            break
                    ncomp += 1
    return comp


def satisfiable_2cnf(clauses: Iterable[tuple[int, int]]) -> bool:
    """Satisfiability of a conjunction of 2-literal clauses.

    Literals are signed non-zero ints (DIMACS style: ``-3`` is not-x3). A unit
    clause is written ``(l, l)``.
    """
    clauses = list(clauses)
    if any(lit == 0 for c in clauses for lit in c):
        raise ValueError("literal 0 is not a variable; variables are numbered from 1")
    nvars = max((abs(lit) for c in clauses for lit in c), default=0)
    adj: list[list[int]] = [[] for _ in range(2 * nvars)]
    for a, b in clauses:
        adj[_node(a) ^ 1].append(_node(b))
        adj[_node(b) ^ 1].append(_node(a))
    comp = _sccs(2 * nvars, adj)
    return all(comp[2 * v] != comp[2 * v + 1] for v in range(nvars))


def _literal(f: Formula, var: dict[str, int]) -> int:
    if isinstance(f, Atom):
        return var.setdefault(f.name, len(var) + 1)
    if isinstance(f, Not) and isinstance(f.arg, Atom):
        return -var.setdefault(f.arg.name, len(var) + 1)
    raise ValueError(f"not a literal: {f!r}")


def entails_2cnf(premises: Sequence[Formula], conclusion: Formula) -> bool:
    """Decide ``premises |= conclusion`` for 2-CNF premises and a literal conclusion.

    Each premise must be a literal or ``Implies(literal, literal)``; otherwise
    ValueError. P |= l iff P + {not l} is unsatisfiable.
    """
    var: dict[str, int] = {}
    clauses: list[tuple[int, int]] = []
    for p in premises:
        if isinstance(p, Implies):
            a, b = _literal(p.left, var), _literal(p.right, var)
            clauses.append((-a, b))
        else:
            a = _literal(p, var)
            clauses.append((a, a))
    c = _literal(conclusion, var)
    clauses.append((-c, -c))
    return not satisfiable_2cnf(clauses)
