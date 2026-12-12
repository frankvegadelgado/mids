# Version: v0.1.0
# Created on 11/12/2026
# Author: Frank Vega

"""
Certified independent dominating set on almost-tree graphs (strategy c0 of Siriaisa).

The counterpart of Salvador's ``c0`` (certified almost-bipartite cover). Let ``X`` be a feedback
vertex set of ``G``: ``G - X`` is a forest. For vertex cover, a minimum cover ``D`` of ``G - X``
plus ``X`` is a cover of ``G`` with at most ``tau(G) + |X|`` vertices. For independent domination
that recipe fails: ``D`` may be far from independent from ``X``, and the minimum of ``G - X`` can
be arbitrarily larger than ``i(G)`` (a star whose centre lies in ``X``: ``i(G) = 1``, while
``G - X`` is a set of isolated leaves). The part of the solution that lies in ``X`` has to be
guessed.

For an independent set ``I`` of ``G[X]`` (the part of the solution inside ``X``):

* ``F_I = V - X - N(I)`` is the part of the forest that ``I`` does not dominate; ``G[F_I]`` is a
  forest and the exact tree DP gives a minimum independent dominating set ``D_I`` of ``G[F_I]``;
* ``X_I`` is the set of vertices of ``X - I - N(I)`` with no neighbour in ``D_I`` (not yet
  dominated); a maximal independent set ``M_I`` of ``G[X_I]`` completes the solution.

``S_I = I + D_I + M_I`` is an independent dominating set of ``G`` (``D_I`` avoids ``N(I)``, and
``X_I`` has no neighbour in ``I + D_I``). If ``D*`` is a minimum independent dominating set of
``G`` and ``I* = D* & X``, then ``D* - X`` is an independent dominating set of ``G[F_{I*}]``,
hence ``|D_{I*}| <= |D*| - |I*|`` and

    |S_{I*}| <= |D*| + |X - I*| <= i(G) + |X|.

Moreover ``L = min_I (|I| + |D_I|) <= i(G)`` is a certified lower bound. Enumerating every
independent ``I`` of ``G[X]`` costs ``2^|X|`` forest solves, each ``O(n + m)``: constant for a
fixed cap on ``|X|`` (``max_modulator``) and polynomial for ``|X| = O(log n)``. Above the cap the
candidate keeps only ``I = {}`` and a greedy independent set of ``G[X]``: still an independent
dominating set, no longer certified.

Guided choices (:func:`guided_ids`). Instead of all ``2^|X|`` subsets, ``I`` can be taken from the
other strategies of Siriaisa: ``I = C & X`` for every candidate ``C`` (an independent set, since
``C`` is), the vertices of ``X`` chosen by most candidates (made independent greedily, most votes
first), ``I = {}`` and a greedy independent set of ``G[X]``. For every such ``I`` two sets are
formed: ``S_I`` as above, and the forest ``G - X`` re-solved by the conditioned forest dynamic
program with ``X`` fixed from ``I`` (:func:`siriaisa.forest_dp.resolve_layer`, which also forces the
only possible dominators of the vertices of ``X``), completed; the smallest is kept. There is a
constant number of choices, each ``O(n + m)``, so this is linear. When ``I* = D* & X`` is among the
choices for a minimum independent dominating set ``D*`` (for instance when one candidate agrees with
an optimum on ``X``), the bound ``|S| <= i(G) + |X|`` holds as for the full enumeration.
"""

from __future__ import annotations

from .forest_dp import ALWAYS, NEVER, conditioned_forest_ids, feedback_core, resolve_layer
from .local_search import _bucket, complete_ids

#: Largest modulator whose independent subsets are all enumerated (at most ``2**8`` forest solves).
DEFAULT_MAX_MODULATOR: int = 8


def resolve_modulator(adj: list[list[int]], modulator=None) -> list[int]:
    """The modulator ``X`` as a list without repetitions: the supplied one (validated, ``ValueError``
    when it leaves a cycle) or the feedback core of :func:`siriaisa.forest_dp.feedback_core`.
    ``O(n + m)``."""
    seen = [False] * len(adj)
    X: list[int] = []
    for x in (feedback_core(adj) if modulator is None else modulator):
        if not seen[x]:
            seen[x] = True
            X.append(x)
    if modulator is not None and not is_forest_outside(adj, X):
        raise ValueError("modulator does not leave a forest")
    return X


def is_forest_outside(adj: list[list[int]], modulator) -> bool:
    """``True`` when ``G - modulator`` is acyclic: ``|E| = |V| - #components``. ``O(n + m)``."""
    n = len(adj)
    gone = [False] * n
    for x in modulator:
        gone[x] = True
    seen = [False] * n
    vertices = 0
    degree_sum = 0
    components = 0
    for root in range(n):
        if gone[root] or seen[root]:
            continue
        components += 1
        seen[root] = True
        stack = [root]
        while stack:
            v = stack.pop()
            vertices += 1
            for u in adj[v]:
                if gone[u]:
                    continue
                degree_sum += 1
                if not seen[u]:
                    seen[u] = True
                    stack.append(u)
    return degree_sum // 2 == vertices - components


def _independent_subsets(adj: list[list[int]], X: list[int]):
    """Every independent subset of ``G[X]`` (as a list), depth first, ``I = {}`` first."""
    pos = {x: i for i, x in enumerate(X)}
    later_conflicts: list[list[int]] = [[pos[y] for y in adj[x] if y in pos] for x in X]
    chosen = [False] * len(X)
    current: list[int] = []

    def extend(i: int):
        if i == len(X):
            yield list(current)
            return
        yield from extend(i + 1)
        if not any(chosen[j] for j in later_conflicts[i]):
            chosen[i] = True
            current.append(X[i])
            yield from extend(i + 1)
            current.pop()
            chosen[i] = False

    return extend(0)


def _solve_for(adj: list[list[int]], X: list[int], in_x: list[bool], I: list[int],
               inside: list[int], token: int) -> tuple[list[int], list[int]]:
    """``(D_I, M_I)`` for the independent set ``I`` of ``G[X]``: the exact forest solution on
    ``F_I = V - X - N(I)`` and the maximal independent set of the still undominated part of
    ``X``. ``O(n + m)``."""
    n = len(adj)
    near = [False] * n  # I and N(I)
    for x in I:
        near[x] = True
        for y in adj[x]:
            near[y] = True
    forest = [v for v in range(n) if not in_x[v] and not near[v]]
    for v in forest:
        inside[v] = token
    D = conditioned_forest_ids(adj, forest, inside, token, ALWAYS, NEVER, NEVER, len(forest) + 1.0)
    dominated = near
    for v in D:
        dominated[v] = True
        for y in adj[v]:
            dominated[y] = True
    pending = _bucket([x for x in X if not dominated[x]], lambda x: len(adj[x]))
    taken: set[int] = set()
    M: list[int] = []
    for x in pending:
        if not any(y in taken for y in adj[x]):
            taken.add(x)
            M.append(x)
    return D, M


def almost_tree_ids(adj: list[list[int]], modulator=None, max_modulator: int = DEFAULT_MAX_MODULATOR,
                    info: dict | None = None) -> list[bool]:
    """Strategy c0: independent dominating set of ``G`` from a feedback vertex set ``X``.

    ``modulator`` is a feedback vertex set (vertex indices); without one,
    :func:`siriaisa.forest_dp.feedback_core` computes one in ``O(n + m)``. Raises ``ValueError``
    when a supplied ``modulator`` leaves a cycle. The result is always an independent dominating
    set of ``G``.

    With ``|X| <= max_modulator`` every independent subset ``I`` of ``G[X]`` is tried and the
    smallest ``I + D_I + M_I`` is returned: at most ``i(G) + |X|`` vertices
    (``info["certified"]``), with the lower bound ``i(G) >= info["lower_bound"]``. Time
    ``O(2^|X| (n + m))``. Above the cap only ``I = {}`` and a greedy independent subset of
    ``G[X]`` are tried (``info["certified"]`` is ``False``).

    Running time. Computing ``X`` is ``O(n + m)`` (expected, hash tables of the residual multigraph
    of :func:`siriaisa.forest_dp.feedback_core`); each trial is ``O(n + m)`` (a pass over the
    vertices, the tree DP on ``F_I``, a bucket sort and a greedy scan of the pending vertices of
    ``X``, no comparison sort); there are at most ``2^max_modulator`` trials when ``|X| <=
    max_modulator`` and exactly two otherwise. So ``c0`` runs in ``O(2^max_modulator (n + m))``:
    ``O(n + m)`` for the default ``max_modulator = 8`` (at most 256 trials), whatever ``|X|``.

    ``info`` receives ``modulator_size``, ``trials``, ``certified``, ``lower_bound`` (``None``
    when not certified), ``size`` and ``best_inside`` (``|I|`` of the returned solution)."""
    n = len(adj)
    in_x = [False] * n
    X: list[int] = []
    for x in (feedback_core(adj) if modulator is None else modulator):
        if not in_x[x]:
            in_x[x] = True
            X.append(x)
    if modulator is not None and not is_forest_outside(adj, X):
        raise ValueError("modulator does not leave a forest")
    certified = len(X) <= max_modulator
    if certified:
        choices = _independent_subsets(adj, X)
    else:
        index = {x: i for i, x in enumerate(X)}
        sub = [[index[y] for y in adj[x] if y in index] for x in X]
        greedy = complete_ids(sub, ())
        choices = iter([[], [x for i, x in enumerate(X) if greedy[i]]])
    inside = [0] * n
    best = None
    lower = None
    trials = 0
    for token, I in enumerate(choices, start=1):
        trials += 1
        D, M = _solve_for(adj, X, in_x, I, inside, token)
        total = len(I) + len(D) + len(M)
        inner = len(I) + len(D)
        lower = inner if lower is None else min(lower, inner)
        if best is None or total < best[0]:
            best = (total, I, D, M)
    total, I, D, M = best
    result = [False] * n
    for v in (*I, *D, *M):
        result[v] = True
    if info is not None:
        info.update({"modulator_size": len(X), "trials": trials, "certified": certified,
                     "lower_bound": lower if certified else None, "size": total,
                     "best_inside": len(I)})
    return result


def guided_choices(adj: list[list[int]], modulator, seeds) -> list[list[int]]:
    """The distinct sets ``I`` of the guided choices, in this order: ``I = {}``, ``I = C & X`` for
    every seed ``C`` (a membership list of an independent set), the vertices of ``X`` chosen by most
    seeds made independent greedily (most votes first), and a greedy independent set of ``G[X]``.
    At most ``len(seeds) + 3`` sets, ``O(len(seeds) (n + m))`` time."""
    n = len(adj)
    X = list(modulator)
    choices: list[list[int]] = []
    seen: set[frozenset] = set()

    def add(I: list[int]) -> None:
        key = frozenset(I)
        if key not in seen:
            seen.add(key)
            choices.append(list(I))

    add([])
    votes = [0] * n
    for seed in seeds:
        I = [x for x in X if seed[x]]
        add(I)
        for x in I:
            votes[x] += 1
    top = max((votes[x] for x in X), default=0)
    taken = [False] * n
    majority: list[int] = []
    for x in _bucket([x for x in X if votes[x] > 0], lambda x: top - votes[x]):
        if not any(taken[y] for y in adj[x]):
            taken[x] = True
            majority.append(x)
    add(majority)
    if X:
        index = {x: i for i, x in enumerate(X)}
        sub = [[index[y] for y in adj[x] if y in index] for x in X]
        greedy = complete_ids(sub, ())
        add([x for i, x in enumerate(X) if greedy[i]])
    return choices


def guided_ids(adj: list[list[int]], modulator, seeds, info: dict | None = None) -> list[bool]:
    """Guided choices of ``c0``: the part ``I`` of the solution inside the feedback vertex set ``X``
    (``modulator``, a valid feedback vertex set as returned by :func:`resolve_modulator`) is taken
    from the membership lists ``seeds`` (the candidates of the other strategies) by
    :func:`guided_choices`. For every such ``I`` the plain choice ``S_I = I + D_I + M_I`` and the
    conditioned re-solve of the forest ``G - X`` with ``X`` fixed from ``I`` (completed) are formed;
    the smallest set is returned. Every seed must be an independent set. Constant number of choices,
    each ``O(n + m)``: linear time.

    ``info`` receives ``guided_choices`` (distinct ``I`` tried) and ``guided_size``."""
    n = len(adj)
    X = list(modulator)
    in_x = [False] * n
    for x in X:
        in_x[x] = True
    choices = guided_choices(adj, X, seeds)
    forest = [v for v in range(n) if not in_x[v]]
    inside = [0] * n
    best: list[bool] | None = None
    token = 0
    work = [0.0]
    for I in choices:
        token += 1
        D, M = _solve_for(adj, X, in_x, I, inside, token)
        plain = [False] * n
        for v in (*I, *D, *M):
            plain[v] = True
        token += 1
        fixed = [False] * n
        for x in I:
            fixed[x] = True
        conditioned = resolve_layer(adj, fixed, forest, inside, token, work)
        for cand in (plain, conditioned):
            if best is None or sum(cand) < sum(best):
                best = cand
    if info is not None:
        info.update({"guided_choices": len(choices), "guided_size": sum(best)})
    return best
