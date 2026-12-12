"""car/ almost-tree study: the certified candidate c0 of Siriaisa on graphs that are a forest plus a small modulator.

A graph is *almost a tree* when removing a small modulator X (a feedback vertex set) leaves a forest.
For vertex cover the recipe "solve G - X exactly, add X" gives tau(G) + |X|. For independent
domination it fails (a star whose centre lies in X has i(G) = 1 while the forest G - X is a set of
isolated leaves), so c0 guesses the part I of the solution inside X: for every independent subset I
of G[X] it solves the forest G - X - N(I) exactly with the tree DP and completes the still
undominated vertices of X by a maximal independent set (siriaisa/almost_tree.py). With |X| at most
``--max-modulator`` (default 8) every I is tried and

    i(G) >= L = min_I (|I| + |D_I|)           (certified lower bound)
    |c0|  <= i(G) + |X - I*| <= i(G) + |X|    (certified upper bound),  hence |c0| <= L + |X|.

This script measures both on graphs with a planted modulator, and what happens above the cap.

Families (every graph has a known modulator X with G - X a forest; labels are shuffled before
Siriaisa sees the graph):

* ``tree + k vertices``  a random tree plus k extra vertices, each joined to ``--hub-degree`` random
                         tree vertices and to the other extra vertices with probability 1/2;
* ``tree + q edges``     a random tree plus q random extra edges; X holds one endpoint of each;
* ``hubs k``             a random tree plus k hubs, each joined to a quarter of the tree vertices
                         (i(G) is small, the forest G - X alone is far from it);
* ``formula k``          the graph G_{phi,t} of the reduction from satisfiability of Siriaisa for a
                         random CNF formula phi with k variables and round(4.26 k) clauses of width
                         min(3, k), with t = max(k + 1, (n - 2k) // q) copies of every clause; X is the
                         set of the 2k literal vertices (G - X has no edge). With t > k, c0 with every
                         independent subset of X returns at most k vertices exactly when phi is
                         satisfiable (``satisfiable`` is computed by brute force over the 2^k
                         assignments and recorded with ``c0_le_k``).

Reference values (never given to the solver):

* ``opt`` = i(G) by an integer program (scipy ``milp`` / HiGHS) when the graph has at most
  ``--exact-max-n`` vertices; skipped when scipy is missing.
* ``lower`` = the certified lower bound L of c0 (when |X| <= ``--max-modulator``).
* ``c0`` = the enumeration of siriaisa/almost_tree.py alone; ``c0_guided`` = the candidate c0 of the
  ensemble, the smaller of it and the guided choices (I taken from c1..c13, linear time).
* ``naive`` = the size of the solution obtained with I = {} only (solve the forest G - X, then add
  the undominated vertices of X): the recipe of the almost-bipartite case.

Checks recorded per instance (all expected to be True): ``valid`` (c0 and c18 are independent
dominating sets), ``c0_le_lower_plus_x`` (|c0| <= L + |X|, only when certified), ``c0_le_opt_plus_x``
(|c0| <= i(G) + |X|, when opt is known and c0 is certified), ``lower_le_opt`` (L <= i(G)),
``c18_le_c0``, and for the formula family ``c0_le_k`` (|c0| <= k exactly when phi is satisfiable).

The planted modulator is passed to the ensemble; ``--without-modulator`` lets Siriaisa compute its
own feedback vertex set instead (the size of that set is recorded as ``x_used``).

Run from the repository root (the repository's own ``siriaisa`` package is used, installed or not):

    python car/car_almost_tree.py                # sizes 200, 1000, 5000
    python car/car_almost_tree.py --quick        # sizes 200 and 1000 only

Outputs (in car/results/): car_almost_tree.json, car_almost_tree.csv (one row
per instance) and car_almost_tree_summary.csv (one row per family and modulator size).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
import time
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from siriaisa import algorithm  # noqa: E402
from siriaisa import almost_tree  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
FAMILIES = ("tree + k vertices", "tree + q edges", "hubs k", "formula k")
MODULATOR_SIZES = (0, 1, 2, 4, 6, 8, 12, 16)


def _tree(n: int, rng: random.Random) -> nx.Graph:
    """Random labelled tree on 0..n-1 (random attachment to an earlier vertex)."""
    g = nx.Graph()
    g.add_node(0)
    for v in range(1, n):
        g.add_edge(v, rng.randrange(v))
    return g


def make_formula(n: int, k: int, rng: random.Random):
    """Return ``(graph, modulator, clauses, t)`` for a random CNF formula with k variables: literal
    vertex ("l", j, b), clause copy ("c", i, r); the modulator is the set of literal vertices."""
    q = max(1, round(4.26 * k))
    width = min(3, k)
    clauses = []
    for _ in range(q):
        variables = rng.sample(range(k), width)
        clauses.append([(j, rng.random() < 0.5) for j in variables])
    t = max(k + 1, (n - 2 * k) // q)
    g = nx.Graph()
    for j in range(k):
        g.add_edge(("l", j, True), ("l", j, False))
    for i, clause in enumerate(clauses):
        for r in range(t):
            g.add_node(("c", i, r))
            for (j, b) in clause:
                g.add_edge(("c", i, r), ("l", j, b))
    modulator = [("l", j, b) for j in range(k) for b in (True, False)]
    return g, modulator, clauses, t


def satisfiable(clauses, k: int) -> bool:
    """Brute force over the 2^k assignments."""
    for mask in range(1 << k):
        if all(any(((mask >> j) & 1 == 1) == b for (j, b) in clause) for clause in clauses):
            return True
    return False


def make_instance(family: str, n: int, k: int, hub_degree: int, rng: random.Random):
    """Return ``(graph, modulator)`` on n vertices with ``G - modulator`` a forest."""
    if family == "formula k":
        g, x, _, _ = make_formula(n, k, rng)
        return g, x
    if family == "tree + q edges":
        g = _tree(n, rng)
        x: set[int] = set()
        while len(x) < k:
            u, v = rng.sample(range(n), 2)
            if not g.has_edge(u, v):
                g.add_edge(u, v)
                x.add(u)
        return g, sorted(x)
    g = _tree(n - k, rng)
    x = list(range(n - k, n))
    base = n - k
    for i, h in enumerate(x):
        g.add_node(h)
        width = max(1, base // 4) if family == "hubs k" else min(hub_degree, base)
        for t in rng.sample(range(base), min(width, base)):
            g.add_edge(h, t)
        for h2 in x[:i]:
            if rng.random() < 0.5:
                g.add_edge(h, h2)
    return g, x


def exact_ids(g: nx.Graph, time_limit: float):
    """i(G) by an integer program, or ``None`` when scipy is missing or the solve is not optimal."""
    try:
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import lil_matrix
    except ImportError:
        return None
    nodes = list(g.nodes())
    idx = {v: i for i, v in enumerate(nodes)}
    n = len(nodes)
    dom = lil_matrix((n, n))
    for v in nodes:
        dom[idx[v], idx[v]] = 1
        for u in g[v]:
            dom[idx[v], idx[u]] = 1
    edges = list(g.edges())
    ind = lil_matrix((len(edges), n))
    for r, (u, v) in enumerate(edges):
        ind[r, idx[u]] = 1
        ind[r, idx[v]] = 1
    cons = [LinearConstraint(dom.tocsr(), lb=1, ub=np.inf)]
    if edges:
        cons.append(LinearConstraint(ind.tocsr(), lb=-np.inf, ub=1))
    res = milp(np.ones(n), constraints=cons, integrality=np.ones(n), bounds=Bounds(0, 1),
               options={"time_limit": time_limit})
    return int(round(res.fun)) if res.status == 0 else None


def naive_size(adj: list[list[int]], X: list[int]) -> int:
    """Size of the solution for I = {} only: forest G - X solved exactly, then the undominated
    vertices of X completed by a maximal independent set."""
    n = len(adj)
    in_x = [False] * n
    for x in X:
        in_x[x] = True
    D, M = almost_tree._solve_for(adj, sorted(X), in_x, [], [0] * n, 1)
    return len(D) + len(M)


def run_instance(family: str, n: int, k: int, seed: int, args) -> dict:
    rng = random.Random(f"{family}-{n}-{k}-{seed}")
    sat = None
    if family == "formula k":
        g, X, clauses, t_copies = make_formula(n, k, rng)
        sat = satisfiable(clauses, k)
    else:
        g, X = make_instance(family, n, k, args.hub_degree, rng)
    perm = list(g.nodes())
    rng.shuffle(perm)
    relabel = {v: i for i, v in enumerate(perm)}
    g = nx.relabel_nodes(g, relabel)
    X = [relabel[x] for x in X]
    nodes = list(g.nodes())
    index = {v: i for i, v in enumerate(nodes)}
    adj = [[index[u] for u in g.adj[v]] for v in nodes]

    # c0 alone (time and certificate), then the whole ensemble.
    t0 = time.perf_counter()
    info: dict = {}
    sol0 = almost_tree.almost_tree_ids(adj, [index[x] for x in X] if not args.without_modulator else None,
                                       args.max_modulator, info)
    c0_time = time.perf_counter() - t0
    c0 = sum(sol0)
    t0 = time.perf_counter()
    ens_info: dict = {}
    cands = algorithm.final_candidates(g, modulator=None if args.without_modulator else X,
                                       max_modulator=args.max_modulator, info=ens_info)
    ens_time = time.perf_counter() - t0
    c18 = len(cands[algorithm.FINAL_NAME])
    c0_ens = len(cands["c0"])  # c0 after the guided choices (taken from c1..c13)
    valid = all(algorithm.verify_independent_dominating_set(g, cands[name]) for name in ("c0", algorithm.FINAL_NAME))
    opt = exact_ids(g, args.exact_time) if g.number_of_nodes() <= args.exact_max_n else None
    lower = info["lower_bound"]
    xs = info["modulator_size"]
    certified = info["certified"]
    checks = {
        "valid": valid,
        "c0_le_lower_plus_x": (c0 <= lower + xs) if certified else None,
        "c0_le_opt_plus_x": (c0 <= opt + xs) if (certified and opt is not None) else None,
        "lower_le_opt": (lower <= opt) if (certified and opt is not None) else None,
        "c18_le_c0": c18 <= c0,
        "c0_le_k": ((c0 <= k) == sat) if (sat is not None and certified) else None,
    }
    return {
        "family": family, "n": g.number_of_nodes(), "m": g.number_of_edges(), "k": k, "seed": seed,
        "x_used": xs, "certified": certified, "trials": info["trials"], "lower": lower, "opt": opt,
        "naive": naive_size(adj, sorted(set(index[x] for x in X))), "c0": c0, "c0_guided": c0_ens,
        "guided_choices": ens_info.get("c0_guided_choices"), "c18": c18,
        "best_inside": info["best_inside"], "satisfiable": sat,
        "ratio_opt_c0": (c0 / opt) if opt else None, "ratio_opt_c18": (c18 / opt) if opt else None,
        "ratio_lower_c0": (c0 / lower) if lower else None,
        "c0_seconds": c0_time, "c0_us_per_nm": 1e6 * c0_time / max(1, g.number_of_nodes() + g.number_of_edges()),
        "ensemble_seconds": ens_time, **checks,
    }


def summarise(rows: list[dict]) -> list[dict]:
    out = []
    keys = sorted({(r["family"], r["k"]) for r in rows}, key=lambda t: (FAMILIES.index(t[0]), t[1]))
    for fam, k in keys:
        rs = [r for r in rows if r["family"] == fam and r["k"] == k]

        def mean(name):
            vals = [r[name] for r in rs if r[name] is not None]
            return statistics.fmean(vals) if vals else None

        def all_true(name):
            vals = [r[name] for r in rs if r[name] is not None]
            return all(vals) if vals else None

        out.append({
            "family": fam, "k": k, "instances": len(rs), "certified": all(r["certified"] for r in rs),
            "mean_trials": mean("trials"), "mean_lower": mean("lower"), "mean_opt": mean("opt"),
            "mean_naive": mean("naive"), "mean_c0": mean("c0"), "mean_c0_guided": mean("c0_guided"),
            "mean_c18": mean("c18"),
            "max_ratio_opt_c0": max((r["ratio_opt_c0"] for r in rs if r["ratio_opt_c0"]), default=None),
            "max_ratio_opt_c18": max((r["ratio_opt_c18"] for r in rs if r["ratio_opt_c18"]), default=None),
            "mean_c0_us_per_nm": mean("c0_us_per_nm"),
            "all_valid": all_true("valid"), "all_c0_le_lower_plus_x": all_true("c0_le_lower_plus_x"),
            "all_c0_le_opt_plus_x": all_true("c0_le_opt_plus_x"), "all_lower_le_opt": all_true("lower_le_opt"),
            "all_c18_le_c0": all_true("c18_le_c0"), "all_c0_le_k": all_true("c0_le_k"),
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="sizes 200 and 1000 only")
    ap.add_argument("--sizes", type=int, nargs="+", default=None, help="instance sizes (default 200 1000 5000)")
    ap.add_argument("--seeds", type=int, default=3, help="instances per configuration (default 3)")
    ap.add_argument("--max-modulator", type=int, default=almost_tree.DEFAULT_MAX_MODULATOR,
                    help="largest |X| whose independent subsets are all tried (default %(default)s)")
    ap.add_argument("--hub-degree", type=int, default=6, help="tree neighbours of each extra vertex (default 6)")
    ap.add_argument("--exact-max-n", type=int, default=1300, help="largest n solved exactly (default 1300)")
    ap.add_argument("--exact-time", type=float, default=60.0, help="integer program time limit in seconds (default 60)")
    ap.add_argument("--without-modulator", action="store_true",
                    help="do not supply the planted modulator; Siriaisa computes its own feedback vertex set")
    args = ap.parse_args()
    sizes = args.sizes or ([200, 1000] if args.quick else [200, 1000, 5000])

    rows: list[dict] = []
    for fam in FAMILIES:
        for n in sizes:
            for k in MODULATOR_SIZES:
                if k >= n // 4 or (k == 0 and fam != FAMILIES[0]):
                    continue
                for seed in range(args.seeds):
                    row = run_instance(fam, n, k, seed, args)
                    rows.append(row)
                    print(f"{fam:18s} n={row['n']:6d} k={k:3d} seed={seed} |X|={row['x_used']:3d} "
                          f"c0={row['c0']:6d} c18={row['c18']:6d} lower={row['lower']} opt={row['opt']} "
                          f"naive={row['naive']} certified={row['certified']}", flush=True)
    summary = summarise(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in (("car_almost_tree.csv", rows), ("car_almost_tree_summary.csv", summary)):
        with (OUT / name).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    (OUT / "car_almost_tree.json").write_text(
        json.dumps({"arguments": vars(args), "instances": rows, "summary": summary}, indent=1), encoding="utf-8")
    bad = [r for r in rows if not all(v for v in (r["valid"], r["c0_le_lower_plus_x"], r["c0_le_opt_plus_x"],
                                                  r["lower_le_opt"], r["c18_le_c0"], r["c0_le_k"]) if v is not None)]
    print(f"\n{len(rows)} instances; instances failing a check: {len(bad)}")
    print(f"results written to {OUT}")


if __name__ == "__main__":
    main()
