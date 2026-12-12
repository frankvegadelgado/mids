"""car/ sqrt(n) study: Siriaisa on graphs with a feedback vertex set of at most floor(sqrt n) vertices.

Let T be the class of the graphs G with n vertices and a feedback vertex set X of at most
s = floor(sqrt n) vertices (G - X is a forest). On T:

* unless P = NP, no polynomial-time algorithm returns at most c sqrt(n) i(G) vertices, for any
  constant c, even when X is given; the hard instances are the formula graphs G_{phi,t} with
  t = c^2 N^2 q + 2N copies of every clause (asia, Theorem "Hardness at sqrt n");
* Siriaisa with c0 enumerating every independent subset of X (max_modulator >= |X|) returns at most
  s i(G) vertices for n >= 4, in O(2^|X| (n + m)) time, and c0 certifies the lower bound
  L = min_I (|I| + |D_I|) <= i(G) with |c0| <= L + |X| (asia, Theorem "Siriaisa at floor(sqrt n)");
* the linear-time guided choices of c0 (I taken from c1..c13, siriaisa/almost_tree.py) give
  |c0| <= i(G) + |X|, hence the ratio s, whenever D* & X is among the choices for a minimum
  independent dominating set D* (asia, Theorem "Guided c0").

This script measures all three on graphs with a planted feedback vertex set of at most s vertices.

Families (labels are shuffled before Siriaisa sees the graph; X is supplied as the modulator):

* ``hubs``       a random tree on n - s vertices plus s hubs, each joined to a quarter of the tree
                 vertices and to the other hubs with probability 1/2; X = the hubs;
* ``tree edges`` a random tree on n vertices plus random extra edges until one endpoint of each
                 lies in X and |X| = s;
* ``formula``    the formula graph G_{phi,t} of a random CNF formula with N variables and q = 2N + 1
                 clauses of width min(3, N), with t = N^2 q + 2N (c = 1); X = the 2N literal
                 vertices, 2N <= s. Satisfiability is computed by brute force over the 2^N
                 assignments; every algorithm with ratio at most sqrt(n) returns fewer than t
                 vertices exactly when phi is satisfiable, and c0 with the enumeration returns at
                 most N vertices exactly when phi is satisfiable.

Two runs of Siriaisa per instance:

* ``full``   final_candidates(G, modulator=X, max_modulator=|X|): c0 enumerates every independent
             subset of X (with ``--max-enum`` as a safety cap on |X|, default 18);
* ``guided`` final_candidates(G, modulator=X, max_modulator=0): the linear-time configuration, in
             which c0 consists of I = {}, a greedy subset of X and the guided choices.

Reference values (never given to Siriaisa): ``opt`` = i(G) and an optimal set D* by an integer
program (scipy ``milp`` / HiGHS) when n <= ``--exact-max-n``; ``lower`` = the certified lower bound L
of the enumeration; ``hit`` = whether D* & X is among the guided choices (for the D* found by the
integer program; another optimum may also be hit).

Checks recorded per instance (all expected to be True; None when not applicable):

* ``valid``             c0 and c18 of both runs are independent dominating sets;
* ``enum_additive``     |c0 enumeration| <= L + |X|;
* ``lower_le_opt``      L <= i(G);
* ``full_sqrt``         |c18 full| <= s i(G)  (opt known);
* ``full_sqrt_cert``    |c18 full| <= s L, a certificate of the ratio s that needs no optimum
                        (it may fail although the ratio is at most s, since L <= i(G));
* ``guided_additive``   |c0 guided| <= i(G) + |X| when hit;
* ``guided_sqrt``       |c18 guided| <= s i(G) when hit;
* ``decides_full``, ``decides_guided``  formula graphs: |c18| < t exactly when phi is satisfiable;
* ``c0_decides``        formula graphs: |c0 enumeration| <= N exactly when phi is satisfiable.

Run from the repository root (the repository's own ``siriaisa`` package is used, installed or not):

    python car/car_sqrt_ratio.py               # n = 64, 144, 256; N = 2, 3, 4, 5
    python car/car_sqrt_ratio.py --quick       # n = 64, 144;      N = 2, 3

Outputs (in car/results/): car_sqrt_ratio.json, car_sqrt_ratio.csv (one row per instance) and
car_sqrt_ratio_summary.csv (one row per family and size).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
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
FAMILIES = ("hubs", "tree edges", "formula")


def _tree(n: int, rng: random.Random) -> nx.Graph:
    g = nx.Graph()
    g.add_node(0)
    for v in range(1, n):
        g.add_edge(v, rng.randrange(v))
    return g


def make_hubs(n: int, rng: random.Random):
    s = math.isqrt(n)
    base = n - s
    g = _tree(base, rng)
    hubs = list(range(base, n))
    for i, h in enumerate(hubs):
        g.add_node(h)
        for t in rng.sample(range(base), max(1, base // 4)):
            g.add_edge(h, t)
        for h2 in hubs[:i]:
            if rng.random() < 0.5:
                g.add_edge(h, h2)
    return g, hubs, None


def make_tree_edges(n: int, rng: random.Random):
    s = math.isqrt(n)
    g = _tree(n, rng)
    x: set[int] = set()
    while len(x) < s:
        u, v = rng.sample(range(n), 2)
        if not g.has_edge(u, v):
            g.add_edge(u, v)
            x.add(u)
    return g, sorted(x), None


def make_formula(N: int, rng: random.Random):
    q = 2 * N + 1
    width = min(3, N)
    clauses = [[(j, rng.random() < 0.5) for j in rng.sample(range(N), width)] for _ in range(q)]
    t = N * N * q + 2 * N
    g = nx.Graph()
    for j in range(N):
        g.add_edge(("l", j, True), ("l", j, False))
    for i, clause in enumerate(clauses):
        for r in range(t):
            g.add_node(("c", i, r))
            for (j, b) in clause:
                g.add_edge(("c", i, r), ("l", j, b))
    x = [("l", j, b) for j in range(N) for b in (True, False)]
    sat = any(all(any(((mask >> j) & 1 == 1) == b for (j, b) in clause) for clause in clauses)
              for mask in range(1 << N))
    return g, x, {"N": N, "q": q, "t": t, "satisfiable": sat}


def exact_ids(g: nx.Graph, time_limit: float):
    """``(i(G), optimal set)`` by an integer program, or ``(None, None)``."""
    try:
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import lil_matrix
    except ImportError:
        return None, None
    nodes = list(g.nodes())
    idx = {v: i for i, v in enumerate(nodes)}
    n = len(nodes)
    dom = lil_matrix((n, n))
    for v in nodes:
        dom[idx[v], idx[v]] = 1
        for u in g[v]:
            dom[idx[v], idx[u]] = 1
    edges = list(g.edges())
    cons = [LinearConstraint(dom.tocsr(), lb=1, ub=np.inf)]
    if edges:
        ind = lil_matrix((len(edges), n))
        for r, (u, v) in enumerate(edges):
            ind[r, idx[u]] = 1
            ind[r, idx[v]] = 1
        cons.append(LinearConstraint(ind.tocsr(), lb=-np.inf, ub=1))
    res = milp(np.ones(n), constraints=cons, integrality=np.ones(n), bounds=Bounds(0, 1),
               options={"time_limit": time_limit})
    if res.status != 0:
        return None, None
    sol = {nodes[i] for i in range(n) if res.x[i] > 0.5}
    if not algorithm.verify_independent_dominating_set(g, sol):
        return None, None
    return len(sol), sol


def run_instance(family: str, size: int, seed: int, args) -> dict:
    rng = random.Random(f"{family}-{size}-{seed}")
    if family == "hubs":
        g, X, extra = make_hubs(size, rng)
    elif family == "tree edges":
        g, X, extra = make_tree_edges(size, rng)
    else:
        g, X, extra = make_formula(size, rng)
    perm = list(g.nodes())
    rng.shuffle(perm)
    relabel = {v: i for i, v in enumerate(perm)}
    g = nx.relabel_nodes(g, relabel)
    X = [relabel[x] for x in X]
    n, m = g.number_of_nodes(), g.number_of_edges()
    s = math.isqrt(n)
    assert len(X) <= s, "the planted modulator must have at most floor(sqrt n) vertices"
    nodes = list(g.nodes())
    index = {v: i for i, v in enumerate(nodes)}
    adj = [[index[u] for u in g.adj[v]] for v in nodes]
    xi = [index[x] for x in X]

    # c0 enumeration alone: certified lower bound and |c0| <= L + |X|.
    enum = len(X) <= args.max_enum
    lower = c0_enum = None
    enum_seconds = None
    if enum:
        t0 = time.perf_counter()
        info: dict = {}
        sol = almost_tree.almost_tree_ids(adj, xi, len(X), info)
        enum_seconds = time.perf_counter() - t0
        c0_enum = sum(sol)
        lower = info["lower_bound"]

    # Full run (enumeration) and linear-time run (guided choices).
    full = None
    full_seconds = None
    if enum:
        t0 = time.perf_counter()
        full = algorithm.final_candidates(g, modulator=X, max_modulator=len(X))
        full_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    ginfo: dict = {}
    guided = algorithm.final_candidates(g, modulator=X, max_modulator=0, info=ginfo)
    guided_seconds = time.perf_counter() - t0
    final = algorithm.FINAL_NAME
    valid = all(algorithm.verify_independent_dominating_set(g, run[k])
                for run in (full, guided) if run is not None for k in ("c0", final))

    opt, dstar = exact_ids(g, args.exact_time) if n <= args.exact_max_n else (None, None)
    hit = None
    if dstar is not None:
        seeds = []
        for k in range(1, 14):
            member = [False] * n
            for v in guided[f"c{k}"]:
                member[index[v]] = True
            seeds.append(member)
        choices = {frozenset(c) for c in almost_tree.guided_choices(adj, xi, seeds)}
        hit = frozenset(index[v] for v in dstar if v in set(X)) in choices

    c18_full = len(full[final]) if full is not None else None
    c0_guided = len(guided["c0"])
    c18_guided = len(guided[final])
    row = {
        "family": family, "size": size, "seed": seed, "n": n, "m": m, "s": s, "x": len(X),
        "opt": opt, "lower": lower, "c0_enum": c0_enum, "c18_full": c18_full,
        "c0_guided": c0_guided, "c18_guided": c18_guided, "guided_choices": ginfo.get("c0_guided_choices"),
        "hit": hit,
        "ratio_full": (c18_full / opt) if (opt and c18_full is not None) else None,
        "ratio_guided": (c18_guided / opt) if opt else None,
        "certified_ratio_full": (c18_full / lower) if (lower and c18_full is not None) else None,
        "enum_seconds": enum_seconds, "full_seconds": full_seconds, "guided_seconds": guided_seconds,
        "valid": valid,
        "enum_additive": (c0_enum <= lower + len(X)) if enum else None,
        "lower_le_opt": (lower <= opt) if (enum and opt is not None) else None,
        "full_sqrt": (c18_full <= s * opt) if (c18_full is not None and opt is not None) else None,
        "full_sqrt_cert": (c18_full <= s * lower) if (c18_full is not None and lower) else None,
        "guided_additive": (c0_guided <= opt + len(X)) if hit else None,
        "guided_sqrt": (c18_guided <= s * opt) if hit else None,
        "satisfiable": None, "t": None, "decides_full": None, "decides_guided": None, "c0_decides": None,
    }
    if extra is not None:
        sat, t, N = extra["satisfiable"], extra["t"], extra["N"]
        row.update({
            "satisfiable": sat, "t": t,
            "decides_full": ((c18_full < t) == sat) if c18_full is not None else None,
            "decides_guided": (c18_guided < t) == sat,
            "c0_decides": ((c0_enum <= N) == sat) if c0_enum is not None else None,
        })
    return row


CHECKS = ("valid", "enum_additive", "lower_le_opt", "full_sqrt", "full_sqrt_cert", "guided_additive",
          "guided_sqrt", "decides_full", "decides_guided", "c0_decides")


def summarise(rows: list[dict]) -> list[dict]:
    out = []
    keys = sorted({(r["family"], r["size"]) for r in rows}, key=lambda k: (FAMILIES.index(k[0]), k[1]))
    for fam, size in keys:
        rs = [r for r in rows if r["family"] == fam and r["size"] == size]

        def mean(name):
            vals = [r[name] for r in rs if r[name] is not None]
            return statistics.fmean(vals) if vals else None

        def top(name):
            vals = [r[name] for r in rs if r[name] is not None]
            return max(vals) if vals else None

        def count(name):
            vals = [r[name] for r in rs if r[name] is not None]
            return f"{sum(1 for v in vals if v)}/{len(vals)}"

        row = {"family": fam, "size": size, "instances": len(rs), "mean_n": mean("n"), "s": top("s"),
               "mean_x": mean("x"), "mean_opt": mean("opt"), "mean_lower": mean("lower"),
               "mean_c18_full": mean("c18_full"), "mean_c18_guided": mean("c18_guided"),
               "max_ratio_full": top("ratio_full"), "max_ratio_guided": top("ratio_guided"),
               "max_certified_ratio_full": top("certified_ratio_full"), "hits": count("hit"),
               "mean_enum_seconds": mean("enum_seconds"), "mean_guided_seconds": mean("guided_seconds")}
        for c in CHECKS:
            row[c] = count(c)
        out.append(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="n = 64, 144 and N = 2, 3 only")
    ap.add_argument("--sizes", type=int, nargs="+", default=None, help="graph sizes n (default 64 144 256)")
    ap.add_argument("--variables", type=int, nargs="+", default=None,
                    help="numbers of variables N of the formula graphs (default 2 3 4 5)")
    ap.add_argument("--seeds", type=int, default=3, help="instances per configuration (default 3)")
    ap.add_argument("--max-enum", type=int, default=18,
                    help="largest |X| for which the full enumeration of c0 is run (default 18)")
    ap.add_argument("--exact-max-n", type=int, default=1500, help="largest n solved exactly (default 1500)")
    ap.add_argument("--exact-time", type=float, default=120.0, help="integer program time limit in seconds")
    args = ap.parse_args()
    sizes = args.sizes or ([64, 144] if args.quick else [64, 144, 256])
    variables = args.variables or ([2, 3] if args.quick else [2, 3, 4, 5])

    rows: list[dict] = []
    for fam in FAMILIES:
        for size in (variables if fam == "formula" else sizes):
            for seed in range(args.seeds):
                row = run_instance(fam, size, seed, args)
                rows.append(row)
                print(f"{fam:10s} size={size:4d} seed={seed} n={row['n']:5d} s={row['s']:3d} |X|={row['x']:3d} "
                      f"opt={row['opt']} L={row['lower']} c18_full={row['c18_full']} "
                      f"c18_guided={row['c18_guided']} hit={row['hit']} sat={row['satisfiable']}", flush=True)
    summary = summarise(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in (("car_sqrt_ratio.csv", rows), ("car_sqrt_ratio_summary.csv", summary)):
        with (OUT / name).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    (OUT / "car_sqrt_ratio.json").write_text(
        json.dumps({"arguments": vars(args), "instances": rows, "summary": summary}, indent=1), encoding="utf-8")
    bad = [r for r in rows if any(r[c] is False for c in CHECKS if c != "full_sqrt_cert")]
    print(f"\n{len(rows)} instances; instances failing a check (full_sqrt_cert excluded): {len(bad)}")
    print(f"results written to {OUT}")


if __name__ == "__main__":
    main()
