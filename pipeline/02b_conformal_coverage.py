"""Empirical check of the split-conformal guarantees on Ghent (1.0 km, 5 m/s).

A pool of 4000 i.i.d. queries (goal uniform over the test and never-used goals, with replacement;
start uniform over the nodes that reach it). 200 random calibration/test partitions per setting:
  iid            n_cal queries drawn from the pool; the other queries are the test set
  goal-disjoint  the goals are split in two halves; n_cal queries drawn from those of the first
                 half calibrate, every query of the second half is tested (new goals at test time)
n_cal in {100, 200, 500, 1000}; eps in {0.01, 0.05, 0.10}.

Rules (arms.py): query (alpha_q on S_q), node (pooled k*/k_pred of the calibration goals), goal
(S_g of the calibration goals), nolearn (k_pred = 1), gauss_conf (z of the Gaussian head, query level)
and gauss_node (z of the Gaussian head over the pooled nodes of the calibration goals).
Per partition and rule:
  guaranteed   share of test queries whose score meets the calibrated constant (sufficient condition)
  realized     share of test queries that A* with reopening solves optimally
  node_cov     share of the test goals' nodes that are admissible (node rules)
For n_cal = 500 and the first 20 partitions, the share of inadmissible nodes among the nodes A*
actually expands, against the share among the calibration nodes (node and query rules, both heads).
Writes conformal_coverage.csv (summary) and conformal_coverage_reps.csv (one row per partition).
"""
import argparse
import json
import math
import random
import time

import numpy as np
import pandas as pd
import torch

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import common as C
import arms as A

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="")
ap.add_argument("--pool", type=int, default=4000)
ap.add_argument("--reps", type=int, default=200)
ap.add_argument("--reps-expanded", type=int, default=20)
ap.add_argument("--ncal", default="100,200,500,1000")
args = ap.parse_args()
sfx = f"_{args.tag}" if args.tag else ""
NCAL = [int(x) for x in args.ncal.split(",")]
POOL_SEED = C.SEED + 600

G = C.build_graph("ghent", C.MAX_EDGE_TRAIN_M)
meta = json.load(open(C.OUT / f"train_meta{sfx}.json"))
split = meta["split"]
NH, _ = C.load_trained(G, C.OUT / f"gat_heuristic{sfx}.pt", C.OUT / f"train_meta{sfx}.json")
GH = C.make_model(out_dim=2)
GH.load_state_dict(torch.load(C.OUT / f"gat_gauss{sfx}.pt", map_location="cpu", weights_only=True))
GH.eval()
ctx = A.Ctx(G, NH, GH)
nodes = ctx.nodes

goal_pool = sorted(set(split["test"]) | set(split["never"]))
assert not set(goal_pool) & (set(split["train"]) | set(split["val"]) | set(split["cal"]))
Q = A.iid_queries(G, goal_pool, args.pool, random.Random(POOL_SEED))
t0 = time.perf_counter()
qs = np.array([s for s, _ in Q]); qg = np.array([g for _, g in Q])
score = {"query": np.array([ctx.goal(g)["S"][s] for s, g in Q]),
         "nolearn": np.array([ctx.goal(g)["S1"][s] for s, g in Q]),
         "gauss_conf": np.array([ctx.goal(g)["SnegT"][s] for s, g in Q])}
score["node"] = score["goal"] = score["query"]
score["gauss_node"] = score["gauss_conf"]
goals = sorted(set(qg.tolist()))
ratios = {g: np.sort([v for v in ctx.goal(g)["r"].values() if math.isfinite(v)]) for g in goals}
Sg = {g: float(min(ctx.goal(g)["r"].values())) for g in goals}
negTs = {g: np.sort([v for v in ctx.goal(g)["negT"].values() if math.isfinite(v)]) for g in goals}
print(f"pool: {len(Q)} queries, {len(goals)} goals, scores in {time.perf_counter() - t0:.1f}s", flush=True)
FAMILY = {"query": "nn", "node": "nn", "goal": "nn", "nolearn": "nolearn", "gauss_conf": "gauss", "gauss_node": "gauss"}
NODE_UNITS = {"node": ratios, "gauss_node": negTs}
RULES = list(FAMILY)


def calibrate(cal_idx, eps):
    """Calibrated constant per rule, on the scale of the rule's score (guaranteed iff a <= score)."""
    out = {}
    cg = sorted(set(qg[cal_idx].tolist()))
    for rule in ("query", "nolearn", "gauss_conf"):
        out[rule] = C.conformal_lower(score[rule][cal_idx], eps)
    out["node"] = C.conformal_lower(np.concatenate([ratios[g] for g in cg]), eps)
    out["goal"] = C.conformal_lower([Sg[g] for g in cg], eps)
    out["gauss_node"] = C.conformal_lower(np.concatenate([negTs[g] for g in cg]), eps)
    for rule in ("query", "node", "goal"):                  # neural rules: alpha capped at 1, as in 01
        a, k, n = out[rule]
        out[rule] = ((min(a, 1.0) if a is not None else None), k, n)
    return out, cg


cache = {}


def solve(fam, q, a, want_expanded=False):
    """A* with reopening on query q with the rule family's heuristic at constant a.
    Returns (optimal, expanded, expanded inadmissible) and caches the result."""
    key = (fam, q, a)
    if key in cache and (not want_expanded or cache[key][1] is not None):
        return cache[key]
    s, g = Q[q]
    d = ctx.goal(g)
    hl = d["hl"]
    if fam == "nn":
        h = A.hdict(nodes, hl, a * d["kp"])
    elif fam == "nolearn":
        h = A.hdict(nodes, hl, a)
    else:
        h = A.hdict(nodes, hl, np.exp(d["mu"] + a * d["sig"]))       # a = -z
    ex = [] if want_expanded else None
    c, _, _, _ = C.astar(G, s, g, h, expanded=ex)
    opt = C.exact(c / d["hs"][s])
    if want_expanded:
        inad = sum(1 for n in ex if h[n] > d["hs"][n] * (1 + 1e-9) + 1e-12)
        res = (opt, len(ex), inad)
    else:
        res = (opt, None, None)
    cache[key] = res
    return res


rows, exp_rows = [], []
for scheme in ("iid", "goal-disjoint"):
    for ncal in NCAL:
        t1 = time.perf_counter()
        for rep in range(args.reps):
            rng = np.random.default_rng([C.SEED, 0 if scheme == "iid" else 1, ncal, rep])
            if scheme == "iid":
                perm = rng.permutation(len(Q))
                cal_idx, test_idx = perm[:ncal], perm[ncal:]
            else:
                gperm = rng.permutation(goals)
                cal_goals = set(gperm[: len(goals) // 2].tolist())
                in_cal = np.array([g in cal_goals for g in qg])
                cand = np.where(in_cal)[0]
                if len(cand) < ncal:
                    raise SystemExit(f"goal-disjoint: only {len(cand)} calibration-goal queries for n_cal = {ncal}")
                cal_idx = rng.choice(cand, ncal, replace=False)
                test_idx = np.where(~in_cal)[0]
            assert scheme == "iid" or not set(qg[cal_idx].tolist()) & set(qg[test_idx].tolist())
            for eps in A.EPS_LIST:
                cons, cg = calibrate(cal_idx, eps)
                for rule in RULES:
                    a, k, n = cons[rule]
                    rec = {"scheme": scheme, "n_cal": ncal, "eps": eps, "rule": rule, "rep": rep, "k": k, "n_units": n,
                           "n_test": len(test_idx), "n_cal_goals": len(cg)}
                    if a is None:
                        rows.append({**rec, "defined": False})
                        continue
                    sc = score[rule][test_idx]
                    guar = a <= sc
                    fam = FAMILY[rule]
                    want = (ncal == 500 and rep < args.reps_expanded and rule in ("node", "query", "gauss_node", "gauss_conf"))
                    real = np.ones(len(test_idx), dtype=bool)
                    ne = ni = 0
                    for j, q in enumerate(test_idx):
                        if want:
                            o, e_, i_ = solve(fam, int(q), a, True)
                            ne += e_; ni += i_
                            real[j] = o
                        elif not guar[j]:
                            real[j] = solve(fam, int(q), a)[0]
                    assert real[guar].all(), f"guarantee violated: {scheme} {ncal} {eps} {rule}"
                    rec.update(defined=True, constant=(-a if FAMILY[rule] == "gauss" else a),
                               guaranteed=float(guar.mean()), realized=float(real.mean()))
                    if rule in NODE_UNITS:
                        U, tg = NODE_UNITS[rule], qg[test_idx]
                        rec["node_cov"] = float(np.mean([1 - np.searchsorted(U[g], a, side="left") / len(U[g]) for g in tg]))
                    if want:
                        pooled = np.concatenate([(negTs if FAMILY[rule] == "gauss" else ratios)[g] for g in cg])
                        exp_rows.append({"scheme": scheme, "eps": eps, "rule": rule, "rep": rep, "alpha": a,
                                         "expanded_inad_pct": 100 * ni / ne, "cal_node_inad_pct": 100 * float(np.mean(pooled < a)),
                                         "n_expanded": ne})
                    rows.append(rec)
            if len(cache) > 3_000_000:
                cache.clear()
        print(f"{scheme} n_cal={ncal}: {time.perf_counter() - t1:.0f}s, cache {len(cache)}", flush=True)
    cache.clear()

R = pd.DataFrame(rows)
R.to_csv(C.OUT / f"conformal_coverage_reps{sfx}.csv", index=False)
D = R[R["defined"]]
summ = []
for key, d in D.groupby(["scheme", "n_cal", "eps", "rule"], sort=False):
    rec = dict(zip(["scheme", "n_cal", "eps", "rule"], key))
    rec.update(reps=len(d), undefined_reps=int((~R[(R.scheme == key[0]) & (R.n_cal == key[1]) & (R.eps == key[2]) & (R.rule == key[3])]["defined"]).sum()),
               constant_mean=d["constant"].mean(), constant_p5=d["constant"].quantile(0.05), constant_p95=d["constant"].quantile(0.95),
               target=1 - key[2])
    for m in ("guaranteed", "realized"):
        rec.update({f"{m}_mean": d[m].mean(), f"{m}_p5": d[m].quantile(0.05), f"{m}_p95": d[m].quantile(0.95),
                    f"{m}_below_target_pct": 100 * float((d[m] < 1 - key[2]).mean())})
    if key[3] in ("node", "gauss_node"):
        rec["node_cov_mean"] = d["node_cov"].mean()
    summ.append(rec)
S = pd.DataFrame(summ)
if exp_rows:
    E = pd.DataFrame(exp_rows).groupby(["scheme", "eps", "rule"]).agg(
        expanded_inad_pct=("expanded_inad_pct", "mean"), cal_node_inad_pct=("cal_node_inad_pct", "mean")).reset_index()
    E["n_cal"] = 500
    S = S.merge(E, on=["scheme", "n_cal", "eps", "rule"], how="left")
S.to_csv(C.OUT / f"conformal_coverage{sfx}.csv", index=False)
pd.set_option("display.width", 250)
print(S[["scheme", "n_cal", "eps", "rule", "constant_mean", "guaranteed_mean", "guaranteed_p5", "realized_mean", "realized_p5",
         "realized_below_target_pct"]].to_string(), flush=True)
