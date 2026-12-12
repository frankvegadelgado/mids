"""car/ adversarial sqrt(n) study: Siriaisa on the hard instances of the sqrt(n) hardness theorem.

The graphs G_{phi,t} of formulas phi with N variables and t = c^2 N^2 q + 2N copies of every one of
the q clauses (c = 1 by default) have a feedback vertex set X (the 2N literal vertices) with
2N <= floor(sqrt n) vertices (asia, Theorem "Hardness at sqrt n"). They are the instances on which a
polynomial-time ratio c sqrt(n) would decide satisfiability. Two families:

* ``unique-sat``  a planted assignment tau and 3-clauses satisfied by tau, added (each chosen among
                  20 candidates as the one falsified by the most remaining assignments) until tau is
                  the only satisfying assignment;
* ``unsat``       random 3-clauses added until no assignment satisfies them, then reduced to a
                  minimal unsatisfiable formula (a clause is removed when the rest stays
                  unsatisfiable).

Satisfiability and uniqueness are checked by brute force over the 2^N assignments. Proved facts that
fix the outcome on these graphs (asia: Theorems "Decoding", "Certificate on formula graphs",
"Dichotomy"):

* every independent dominating set S has either exactly N vertices, and then S is a satisfying
  assignment and a minimum independent dominating set, or at least t > sqrt(n) N vertices, that is,
  ratio larger than sqrt(n) (``dichotomy``);
* unique-sat: i(G) = N and the only minimum independent dominating set is D_tau, the literal
  vertices made true by the planted tau;
* unsat: every independent dominating set has at least t vertices;
* full configuration (c0 enumerating the 3^N independent subsets of X): the output has N vertices and
  equals D_tau on unique-sat graphs, and at least t vertices on unsat graphs, with
  L <= i(G) <= |S| <= L + 2N for the certified lower bound L;
* linear-time configuration (guided choices): at least t vertices on unsat graphs; on unique-sat
  graphs N vertices whenever D_tau is among the guided choices (``hit``), and otherwise either N
  vertices or more than sqrt(n) N.

Checks recorded per instance (all forced by these facts; None when not applicable): ``valid``,
``dichotomy_full``, ``dichotomy_guided``, ``full_decides`` (|S_full| <= N exactly when satisfiable),
``full_planted`` (unique-sat: S_full = D_tau), ``full_certificate`` (L <= |S_full| <= L + 2N, and
L <= N on unique-sat), ``guided_unsat`` (unsat: |S_guided| >= t), ``guided_hit`` (hit:
|S_guided| = N). The outcome of the linear-time configuration on unique-sat graphs without a hit,
N vertices or more than sqrt(n) N, is measured, not forced.

Run from the repository root (the repository's own ``siriaisa`` package is used, installed or not):

    python car/car_sqrt_adversarial.py            # N = 3, 4, 5, 6, five formulas per family and N
    python car/car_sqrt_adversarial.py --quick    # N = 3, 4, three formulas per family and N

The full configuration enumerates 3^N subsets on graphs with about N^2 q^2 vertices; it is skipped
above ``--full-max-vars`` (default 6). Outputs (in car/results/): car_sqrt_adversarial.json,
car_sqrt_adversarial.csv (one row per instance) and car_sqrt_adversarial_summary.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from siriaisa import algorithm  # noqa: E402
from siriaisa import almost_tree  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
FAMILIES = ("unique-sat", "unsat")


def satisfied(mask: int, clause) -> bool:
    return any(((mask >> j) & 1 == 1) == b for (j, b) in clause)


def models(clauses, N: int) -> list[int]:
    return [a for a in range(1 << N) if all(satisfied(a, c) for c in clauses)]


def targeted_clause(N: int, tau: list[bool], a: int, rng: random.Random):
    """A 3-clause satisfied by tau and falsified by the assignment a != tau."""
    diff = [j for j in range(N) if ((a >> j) & 1 == 1) != tau[j]]
    j0 = rng.choice(diff)
    others = rng.sample([j for j in range(N) if j != j0], 2)
    clause = [(j0, tau[j0])]  # true under tau, false under a
    clause += [(j, not ((a >> j) & 1 == 1)) for j in others]  # false under a
    return clause


def unique_sat(N: int, rng: random.Random):
    tau = [rng.random() < 0.5 for _ in range(N)]
    tau_mask = sum(1 << j for j in range(N) if tau[j])
    alive = set(range(1 << N)) - {tau_mask}
    clauses = []
    while alive:
        pool = list(alive)
        best, best_kill = None, -1
        for _ in range(20):
            clause = targeted_clause(N, tau, rng.choice(pool), rng)
            kill = sum(1 for a in alive if not satisfied(a, clause))
            if kill > best_kill:
                best, best_kill = clause, kill
        clauses.append(best)
        alive = {a for a in alive if satisfied(a, best)}
    assert models(clauses, N) == [tau_mask]
    return clauses, tau


def unsat(N: int, rng: random.Random):
    """Random 3-clauses until unsatisfiable, then reduced to a minimal unsatisfiable formula: every
    clause, in a random order, is removed when the rest is still unsatisfiable."""
    clauses = []
    while True:
        variables = rng.sample(range(N), 3)
        clauses.append([(j, rng.random() < 0.5) for j in variables])
        if len(clauses) >= N and not models(clauses, N):
            break
    order = list(range(len(clauses)))
    rng.shuffle(order)
    keep = [True] * len(clauses)
    for i in order:
        keep[i] = False
        if models([c for c, k in zip(clauses, keep) if k], N):
            keep[i] = True
    return [c for c, k in zip(clauses, keep) if k], None


def formula_graph(N: int, clauses, t: int):
    g = nx.Graph()
    for j in range(N):
        g.add_edge(("l", j, True), ("l", j, False))
    for i, clause in enumerate(clauses):
        for r in range(t):
            g.add_node(("c", i, r))
            for (j, b) in clause:
                g.add_edge(("c", i, r), ("l", j, b))
    return g, [("l", j, b) for j in range(N) for b in (True, False)]


def run_instance(family: str, N: int, seed: int, args) -> dict:
    rng = random.Random(f"{family}-{N}-{seed}")
    clauses, tau = unique_sat(N, rng) if family == "unique-sat" else unsat(N, rng)
    sat = tau is not None
    q = len(clauses)
    t = args.c * args.c * N * N * q + 2 * N
    g, X = formula_graph(N, clauses, t)
    perm = list(g.nodes())
    rng.shuffle(perm)
    relabel = {v: i for i, v in enumerate(perm)}
    planted = {relabel[("l", j, tau[j])] for j in range(N)} if sat else None
    g = nx.relabel_nodes(g, relabel)
    X = [relabel[x] for x in X]
    n, m = g.number_of_nodes(), g.number_of_edges()
    s = math.isqrt(n)
    assert 2 * N <= s, "the literal vertices must number at most floor(sqrt n)"
    final = algorithm.FINAL_NAME

    full = lower = full_seconds = None
    if N <= args.full_max_vars:
        t0 = time.perf_counter()
        finfo: dict = {}
        full = algorithm.final_candidates(g, modulator=X, max_modulator=len(X), info=finfo)
        full_seconds = time.perf_counter() - t0
        lower = finfo.get("c0_lower_bound")
    t0 = time.perf_counter()
    ginfo: dict = {}
    guided = algorithm.final_candidates(g, modulator=X, max_modulator=0, info=ginfo)
    guided_seconds = time.perf_counter() - t0

    nodes = list(g.nodes())
    index = {v: i for i, v in enumerate(nodes)}
    adj = [[index[u] for u in g.adj[v]] for v in nodes]
    hit = None
    if sat:
        seeds = []
        for k in range(1, 14):
            member = [False] * n
            for v in guided[f"c{k}"]:
                member[index[v]] = True
            seeds.append(member)
        choices = {frozenset(c) for c in almost_tree.guided_choices(adj, [index[x] for x in X], seeds)}
        hit = frozenset(index[v] for v in planted) in choices

    sf = len(full[final]) if full is not None else None
    sg = len(guided[final])
    valid = all(algorithm.verify_independent_dominating_set(g, run[k])
                for run in (full, guided) if run is not None for k in ("c0", final))
    dich = lambda size: size == N or size >= t  # noqa: E731
    row = {
        "family": family, "N": N, "seed": seed, "q": q, "t": t, "n": n, "m": m, "s": s, "x": len(X),
        "satisfiable": sat, "lower": lower, "full": sf, "guided": sg, "hit": hit,
        "guided_outcome": "N" if sg == N else (">= t" if sg >= t else "other"),
        "guided_ratio_if_sat": (sg / N) if sat else None, "sqrt_n": math.sqrt(n),
        "full_seconds": full_seconds, "guided_seconds": guided_seconds,
        "valid": valid,
        "dichotomy_full": dich(sf) if sf is not None else None,
        "dichotomy_guided": dich(sg),
        "full_decides": ((sf <= N) == sat) if sf is not None else None,
        "full_planted": (set(full[final]) == planted) if (sf is not None and sat) else None,
        "full_certificate": ((lower <= sf <= lower + 2 * N) and (not sat or lower <= N))
        if (sf is not None and lower is not None) else None,
        "guided_unsat": (sg >= t) if not sat else None,
        "guided_hit": (sg == N) if hit else None,
    }
    return row


CHECKS = ("valid", "dichotomy_full", "dichotomy_guided", "full_decides", "full_planted",
          "full_certificate", "guided_unsat", "guided_hit")


def summarise(rows: list[dict]) -> list[dict]:
    out = []
    for fam in FAMILIES:
        for N in sorted({r["N"] for r in rows if r["family"] == fam}):
            rs = [r for r in rows if r["family"] == fam and r["N"] == N]

            def count(name):
                vals = [r[name] for r in rs if r[name] is not None]
                return f"{sum(1 for v in vals if v)}/{len(vals)}"

            row = {"family": fam, "N": N, "instances": len(rs),
                   "mean_q": sum(r["q"] for r in rs) / len(rs), "max_n": max(r["n"] for r in rs),
                   "guided_N": sum(1 for r in rs if r["guided_outcome"] == "N"),
                   "guided_ge_t": sum(1 for r in rs if r["guided_outcome"] == ">= t"),
                   "guided_other": sum(1 for r in rs if r["guided_outcome"] == "other"),
                   "hits": count("hit")}
            for c in CHECKS:
                row[c] = count(c)
            out.append(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="N = 3, 4 and three formulas per family and N")
    ap.add_argument("--variables", type=int, nargs="+", default=None, help="values of N (default 3 4 5 6)")
    ap.add_argument("--seeds", type=int, default=None, help="formulas per family and N (default 5)")
    ap.add_argument("--c", type=int, default=1, help="the constant c of t = c^2 N^2 q + 2N (default 1)")
    ap.add_argument("--full-max-vars", type=int, default=6,
                    help="largest N for which the full configuration (3^N subsets) is run (default 6)")
    args = ap.parse_args()
    variables = args.variables or ([3, 4] if args.quick else [3, 4, 5, 6])
    seeds = args.seeds or (3 if args.quick else 5)

    rows: list[dict] = []
    for fam in FAMILIES:
        for N in variables:
            for seed in range(seeds):
                row = run_instance(fam, N, seed, args)
                rows.append(row)
                print(f"{fam:10s} N={N:2d} seed={seed} q={row['q']:3d} t={row['t']:6d} n={row['n']:7d} "
                      f"s={row['s']:4d} |X|={row['x']:3d} L={row['lower']} full={row['full']} "
                      f"guided={row['guided']} hit={row['hit']} outcome={row['guided_outcome']}", flush=True)
    summary = summarise(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in (("car_sqrt_adversarial.csv", rows), ("car_sqrt_adversarial_summary.csv", summary)):
        with (OUT / name).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    (OUT / "car_sqrt_adversarial.json").write_text(
        json.dumps({"arguments": vars(args), "instances": rows, "summary": summary}, indent=1), encoding="utf-8")
    bad = [r for r in rows if any(r[c] is False for c in CHECKS)]
    print(f"\n{len(rows)} instances; instances failing a check: {len(bad)}")
    print(f"results written to {OUT}")


if __name__ == "__main__":
    main()
